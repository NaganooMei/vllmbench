"""Single-node DeepSeek-V4.1-Flash prefill and decode sweeps on eight 950DTs.

The parent only needs Python. Import vLLM in spawned ranks after configuring
offline DP. Each sweep point runs in a fresh set of processes.
"""

import argparse
import csv
import gc
import itertools
import json
import math
import multiprocessing as mp
import os
import random
import socket
import time
import warnings
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

DP = 8
CONTEXT = 131072
SUFFIX = 4096
PREFIX = CONTEXT - SUFFIX
SWA_REPLAY_TOKENS = 128
POINTS = (2048, 4096, 8192, 16384, 32768)
WARMUP, MEASURE, PROFILE = 5, 10, 2
METRIC = "prefill_tokens_per_s_per_gpu"
DECODE_BATCHES = (8, 16, 32, 64, 128, 256)
DECODE_WARMUP = 50 + 60  # Two untimed loops in DeepInfer benchmark.py:511-519.
DECODE_MEASURE = 60
DECODE_METRIC = "decode_actual_tokens_per_s_per_npu"


def resolve_engine_settings(args):
    """Resolve effective profile and explicit ablation overrides."""
    profile = getattr(args, "profile", "colocated")
    prefill_profile = profile in ("prefill", "prefill-max")
    prefill_max = profile == "prefill-max"
    swa_replay = getattr(args, "swa_bounded_replay", None)
    if swa_replay is None:
        swa_replay = prefill_profile
    enforce_eager = getattr(args, "enforce_eager", None)
    if enforce_eager is None:
        enforce_eager = prefill_profile
    fused_mc2 = getattr(args, "enable_fused_mc2", None)
    if fused_mc2 is None and prefill_profile:
        fused_mc2 = 3
    force_eplb = getattr(args, "force_eplb", None)
    if force_eplb is None:
        force_eplb = prefill_max
    topk_backend = getattr(args, "sparse_indexer_topk_backend", None)
    if topk_backend is None and prefill_max:
        topk_backend = "deep_select"
    if topk_backend == "auto":
        topk_backend = None
    moe_backend = getattr(args, "moe_backend", None)
    if moe_backend == "auto":
        moe_backend = None
    attention_backend = getattr(args, "attention_backend", None)
    if attention_backend and attention_backend.lower() == "auto":
        attention_backend = None
    return {
        "profile": profile,
        "swa_bounded_replay": bool(swa_replay),
        "enforce_eager": bool(enforce_eager),
        "enable_fused_mc2": fused_mc2,
        "force_eplb": bool(force_eplb),
        "sparse_indexer_topk_backend": topk_backend,
        "moe_backend": moe_backend,
        "attention_backend": attention_backend,
        "engram_storage": getattr(args, "engram_storage", "cpu"),
        "async_scheduling": getattr(args, "async_scheduling", None),
        "prefill_nextn": getattr(args, "prefill_nextn", 5),
    }


def plan(budget, replay_tokens=0):
    # DeepInfer examples/benchmark.py at 5393484, PROFILE=0. Profile slots
    # still contribute to the request count, even in a non-profile sweep.
    supply = WARMUP + 2 * (MEASURE + 1) + 2 * PROFILE
    prefill = min(512, math.ceil(supply * budget / SUFFIX))
    requests = max(64, prefill)  # DeepInfer --decode_num_requests 64
    per_req_scheduled = SUFFIX + replay_tokens
    total_scheduled = requests * per_req_scheduled
    return {
        "prefill_batch_size": budget,
        "prefill_num_requests": prefill,
        "batch_num_requests": requests,
        "prefix_replay_tokens": replay_tokens,
        "scheduled_tokens_per_request": per_req_scheduled,
        "full_steps": total_scheduled // budget,
        "tail_tokens": total_scheduled % budget,
    }


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def summarize(point, steps, hits):
    """Validate the whole workload before using its final 11 full-step timestamps."""
    budget = point["prefill_batch_size"]
    count = point["batch_num_requests"]
    replay = point.get("prefix_replay_tokens", 0)
    per_req = point.get("scheduled_tokens_per_request", SUFFIX + replay)
    full_count = point["full_steps"]
    tail = point.get("tail_tokens", 0)
    expected_steps = full_count + int(tail > 0)
    require(hits == {PREFIX: count}, f"Expected {count} hits of {PREFIX}, got {hits}")
    require(len(steps) == expected_steps, f"Unexpected step count {len(steps)}")
    full = steps[:full_count]
    require(all(n == budget for n, _ in full), "Underfilled or oversized prefill step")
    if tail:
        require(steps[-1][0] == tail, f"Unexpected tail step {steps[-1][0]}, expected {tail}")
    require(sum(n for n, _ in steps) == count * per_req, "Scheduled token mismatch")
    window = full[WARMUP:][-(MEASURE + 1) :]
    require(len(window) == MEASURE + 1, "Insufficient steady-state samples")
    intervals = [b[1] - a[1] for a, b in itertools.pairwise(window)]
    require(all(dt > 0 for dt in intervals), "Non-monotonic step timestamps")
    seconds = sum(intervals)
    scheduled_tokens = sum(n for n, _ in window[1:])
    # Under SWA bounded replay, each request schedules 4,096 + 128 = 4,224 tokens;
    # scale back by 4096 / 4224 to report net new input tokens/s/NPU (matching PR #26090).
    net_new_tokens = scheduled_tokens if replay == 0 else scheduled_tokens * SUFFIX / per_req
    return {
        "prefill_window_steps": len(intervals),
        "prefill_window_seconds": seconds,
        "prefill_window_tokens": scheduled_tokens,
        "prefill_window_net_new_tokens": net_new_tokens,
        "prefill_step_ms": 1000 * seconds / len(intervals),
        "prefill_scheduled_tokens_per_s_per_gpu": scheduled_tokens / seconds,
        METRIC: net_new_tokens / seconds,  # CP=TP=1, one NPU per rank
    }


def make_inputs(llm, seed, count):
    """Random non-special IDs, one prefix per rank, distinct first suffix IDs."""
    tok = llm.get_tokenizer()
    excluded = set(tok.get_added_vocab().values()) | set(tok.all_special_ids)
    vocab_size = llm.llm_engine.model_config.get_vocab_size()
    vocab = [i for i in range(vocab_size) if i not in excluded]
    rng = random.Random(seed)
    prefix = rng.choices(vocab, k=PREFIX)
    first = rng.sample(vocab, count)
    # Reserve one ordinary ID for priming without changing the seeded workload.
    used = set(first)
    guard = next(token for token in vocab if token not in used)
    return prefix, ([token] + rng.choices(vocab, k=SUFFIX - 1) for token in first), guard


def prepare_batch(engine, point, prime_params, params, prefix, suffixes, guard):
    # vLLM 0.34 sparse SWA retention saves the aligned tail at prompt_len - 1.
    # Only the untimed prime gets a guard. The measured suffix still starts at PREFIX.
    prime = {"type": "token", "prompt_token_ids": prefix + [guard]}
    engine.add_request("prime", prime, prime_params)
    primed = 0
    while engine.has_unfinished_requests():
        primed += sum(out.finished for out in engine.step())
    require(primed == 1, "Prefix warm-up did not complete")
    print(f"[{mp.current_process().name}] Prime completed, queuing requests", flush=True)

    pending = set()
    for i, suffix in enumerate(suffixes):
        require(suffix[0] != guard, "Prime guard overlaps a measured suffix")
        name = str(i)
        engine.add_request(name, {"type": "token", "prompt_token_ids": prefix + suffix}, params)
        pending.add(name)
    require(len(pending) == point["batch_num_requests"], "Wrong number of requests")
    gc.collect()
    return pending


def check_start(scheduler, req, first, expected_replay=0):
    """Report the raw hit separately from the post-replay scheduler offset."""
    expected_start = PREFIX - expected_replay
    start = req.num_computed_tokens
    live = getattr(scheduler, "requests", {}).get(req.req_id)
    stats = getattr(live, "prefill_stats", None)
    local_hit = getattr(stats, "num_local_cached_tokens", None)
    hit_ok = local_hit is None or local_hit == PREFIX
    if not first and start == expected_start and hit_ok:
        return
    coord = getattr(getattr(scheduler, "kv_cache_manager", None), "coordinator", None)
    detail = (
        f"[{mp.current_process().name}] {req.req_id} starts at {start}, expected {expected_start}. "
        f"local_hit={local_hit} "
        f"external_hit={getattr(stats, 'num_external_cached_tokens', None)} "
        f"prefix_replay_tokens={getattr(scheduler, 'prefix_replay_tokens', None)} "
        f"replay_start={getattr(req, 'replay_start', None)} "
        f"retention_interval={getattr(coord, 'retention_interval', None)} "
        f"scheduler_block_size={getattr(coord, 'scheduler_block_size', None)} "
        f"eagle_drop={getattr(scheduler, 'use_eagle_block_drop', None)}"
    )
    require(start == expected_start and hit_ok, detail)
    print(detail, flush=True)


def run_batch(engine, point, params, prefix, suffixes, guard):
    """No HTTP, background queue or timed tokenization. Observe actual scheduling."""
    scheduler = engine.engine_core.engine_core.scheduler
    pending = prepare_batch(engine, point, params, params, prefix, suffixes, guard)
    # RequestOutput alone cannot distinguish the two 2K steps of a 4K suffix.
    # Observe the unmodified scheduler result on this instance only. Async
    # outputs may arrive later, so keep completion and submission separate.
    original = scheduler.schedule
    replay = point.get("prefix_replay_tokens", 0)
    per_req = point.get("scheduled_tokens_per_request", SUFFIX + replay)
    full_count = point["full_steps"]
    tail = point.get("tail_tokens", 0)
    expected_steps = full_count + int(tail > 0)
    scheduled = 0
    started = set()
    totals = Counter()
    hits = Counter()
    steps = []

    def observe(*args, **kwargs):
        nonlocal scheduled
        batch = original(*args, **kwargs)
        require(not batch.preempted_req_ids, "Preemption makes this point invalid")
        for req in batch.scheduled_new_reqs:
            check_start(scheduler, req, not started, expected_replay=replay)
            require(req.req_id not in started, "Request was re-admitted")
            started.add(req.req_id)
        scheduled += batch.total_num_scheduled_tokens
        totals.update(batch.num_scheduled_tokens)
        return batch

    scheduler.schedule = observe
    try:
        while engine.has_unfinished_requests():
            scheduled = 0
            outputs = engine.step()
            stamp = time.perf_counter()
            if scheduled:
                idx = len(steps)
                if idx < full_count:
                    expected = point["prefill_batch_size"]
                elif tail and idx == full_count:
                    expected = tail
                else:
                    raise RuntimeError(
                        f"Unexpected extra step {idx + 1} scheduling {scheduled} tokens"
                    )
                require(
                    scheduled == expected,
                    f"Step {idx + 1} scheduled {scheduled} tokens, expected "
                    f"{expected}. Check KV capacity and scheduler limits.",
                )
                steps.append((scheduled, stamp))
            elif steps and len(steps) < expected_steps:
                raise RuntimeError("Empty step inside prefill workload")
            for out in outputs:
                if not out.finished:
                    continue
                pending.remove(out.request_id)
                require(len(out.prompt_token_ids) == CONTEXT, "Prompt length changed")
                require(
                    len(out.outputs) == 1 and len(out.outputs[0].token_ids) == 1,
                    "Expected exactly one sampled token",
                )
                hits[out.num_cached_tokens] += 1
                require(
                    out.num_cached_tokens == PREFIX,
                    f"Request {out.request_id} hit {out.num_cached_tokens}, expected {PREFIX}",
                )
    finally:
        scheduler.schedule = original
    require(not pending, f"{len(pending)} requests unfinished")
    require(
        len(started) == point["batch_num_requests"]
        and started == totals.keys()
        and all(n == per_req for n in totals.values()),
        "Per-request token mismatch",
    )
    return {
        **summarize(point, steps, dict(hits)),
        "cache_hit_histogram": dict(hits),
        "step_tokens": [n for n, _ in steps],
        "step_end_seconds": [t - steps[0][1] for _, t in steps],
    }


def decode_plan(batch, budget, nextn, acceptance):
    # When the scheduler mixes new prompts with running decodes, early
    # requests can emit tokens before the last request finishes prefill.
    width = nextn + 1
    available = budget - batch * width
    require(available > 0, "Increase MNBT to fit the decode batch")
    startup = math.ceil(batch * SUFFIX / available) + 16
    return {
        "prefill_batch_size": budget,
        "batch_num_requests": batch,
        "decode_num_requests": batch,
        "nextn": nextn,
        "assumed_acceptance": acceptance,
        "max_tokens": (startup + DECODE_WARMUP + DECODE_MEASURE + 8) * width,
    }


def summarize_decode(point, samples):
    """Keep actual emitted tokens separate from DeepInfer's fixed-acceptance plot."""
    require(len(samples) == DECODE_MEASURE + 1, "Incomplete decode window")
    batch = point["decode_num_requests"]
    tau = 1 + point["nextn"] * point["assumed_acceptance"]
    intervals = [b[0] - a[0] for a, b in itertools.pairwise(samples)]
    require(all(dt > 0 for dt in intervals), "Non-monotonic decode timestamps")
    seconds = sum(intervals)
    tokens = sum(n for _, n in samples[1:])
    sps = len(intervals) / seconds
    return {
        "decode_window_steps": len(intervals),
        "decode_window_seconds": seconds,
        "decode_window_tokens": tokens,
        "decode_step_ms": 1000 / sps,
        "decode_max_step_ms": max(intervals) * 1000,
        "decode_avg_sps": sps,
        "decode_actual_tokens_per_request_step": tokens / batch / len(intervals),
        "decode_actual_tokens_per_s_per_user": tokens / seconds / batch,
        DECODE_METRIC: tokens / seconds,
        "decode_assumed_tokens_per_s_per_user": sps * tau,
        "decode_assumed_tokens_per_s_per_npu": sps * tau * batch,
    }


def run_decode(engine, point, prime_params, params, prefix, suffixes, guard):
    ids = prepare_batch(engine, point, prime_params, params, prefix, suffixes, guard)
    pending = ids.copy()
    scheduler = engine.engine_core.engine_core.scheduler
    original = scheduler.schedule
    started = set()
    width = point["nextn"] + 1
    full_decode = False
    steady = False

    def observe(*args, **kwargs):
        nonlocal full_decode
        batch = original(*args, **kwargs)
        require(not batch.preempted_req_ids, "Preempted decode request, check KV capacity")
        for req in batch.scheduled_new_reqs:
            check_start(scheduler, req, not started)
            require(req.req_id not in started, "Re-admission during decode")
            started.add(req.req_id)
        if steady:
            counts = batch.num_scheduled_tokens
            full_decode = (
                not batch.scheduled_new_reqs
                and counts.keys() == started
                and all(n == width for n in counts.values())
                and all(
                    len(batch.scheduled_spec_decode_tokens.get(k, ())) == width - 1 for k in counts
                )
            )
        return batch

    scheduler.schedule = observe
    samples = []
    startup = 0
    try:
        # An early request may already be decoding. Wait for the last first
        # token on every DP rank. Never add an extra barrier in the timed loop.
        pc = engine.vllm_config.parallel_config
        while pc.has_unfinished_dp(engine.dp_group, bool(pending)):
            startup += 1
            for out in engine.step():
                require(not out.finished, "Decode request ended during admission")
                if out.request_id in pending:
                    require(
                        out.num_cached_tokens == PREFIX and len(out.prompt_token_ids) == CONTEXT,
                        f"Request {out.request_id} cache or prompt length mismatch",
                    )
                    require(len(out.outputs[0].token_ids) == 1, "Missing first token")
                    pending.remove(out.request_id)
            require(
                startup < point["max_tokens"] // width - DECODE_WARMUP - DECODE_MEASURE,
                "Admission too slow for a full decode window, check KV capacity",
            )
        require(len(started) == len(ids), "Incomplete decode batch")
        steady = True
        for i in range(DECODE_WARMUP + DECODE_MEASURE + 1):
            full_decode = False
            outputs = engine.step()
            stamp = time.perf_counter()
            require(
                full_decode, f"Decode step {i}: expected {len(ids)} requests x {width} positions"
            )
            require(
                len(outputs) == len(ids) and {out.request_id for out in outputs} == ids,
                f"Decode step {i}: incomplete output batch",
            )
            lengths = [len(out.outputs[0].token_ids) for out in outputs]
            require(
                not any(out.finished for out in outputs)
                and min(lengths) > 0
                and max(lengths) <= width,
                "Expected one unfinished DELTA output per request",
            )
            if i >= DECODE_WARMUP:
                samples.append((stamp, sum(lengths)))
    finally:
        scheduler.schedule = original
    engine.abort_request(sorted(ids))
    return {
        **summarize_decode(point, samples),
        "cache_hit_histogram": {PREFIX: len(started)},
        "startup_steps": startup,
        "step_tokens": [n for _, n in samples[1:]],
        "step_end_seconds": [t - samples[0][0] for t, _ in samples[1:]],
    }


def engine_options(args, point):
    settings = resolve_engine_settings(args)
    decode = "decode_num_requests" in point
    if settings["profile"] in ("prefill", "prefill-max"):
        additional_config = {
            "multistream_engram_overlap": False,
            "multistream_overlap_shared_expert": False,
            "enable_cpu_binding": True,
        }
    else:
        additional_config = {
            "multistream_overlap_shared_expert": True,
            "combine_quant_mode": 4,
        }
    if settings["enable_fused_mc2"] is not None:
        additional_config["enable_fused_mc2"] = settings["enable_fused_mc2"]
        if settings["enable_fused_mc2"] > 0:
            additional_config["multistream_overlap_shared_expert"] = False
    if settings["force_eplb"]:
        additional_config["enable_force_eplb"] = True

    engram_config = (
        {"cpu_offload": False, "dp_shared_memory": False, "embedding_across_dp": True}
        if settings["engram_storage"] == "hbm"
        else {"cpu_offload": True, "dp_shared_memory": True}
    )

    opts = {
        "model": args.model,
        "tokenizer_mode": "deepseek_v41",
        "trust_remote_code": True,
        "tensor_parallel_size": 1,
        "enable_expert_parallel": True,
        "max_model_len": args.max_model_len,
        "max_num_seqs": max(args.max_num_seqs, point.get("decode_num_requests", 0)),
        "max_num_batched_tokens": point["prefill_batch_size"],
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "block_size": 128,
        "swa_bounded_replay": False if decode else settings["swa_bounded_replay"],
        "quantization": "deepseek_v4_fp8",
        "engram_config": engram_config,
        "additional_config": additional_config,
        "disable_log_stats": True,
    }
    if not decode and settings["enforce_eager"]:
        opts["enforce_eager"] = True
    else:
        comp_cfg = {"cudagraph_mode": "FULL_DECODE_ONLY"}
        if decode:
            decode_tokens = point["decode_num_requests"] * (point["nextn"] + 1)
            if decode_tokens > 512:
                comp_cfg["max_cudagraph_capture_size"] = decode_tokens
        opts["compilation_config"] = comp_cfg
    if settings["async_scheduling"] is not None:
        opts["async_scheduling"] = settings["async_scheduling"]
    if settings["sparse_indexer_topk_backend"]:
        opts["sparse_indexer_topk_backend"] = settings["sparse_indexer_topk_backend"]
    if settings["moe_backend"]:
        opts["moe_backend"] = settings["moe_backend"]
    if settings["attention_backend"]:
        opts["attention_config"] = {"backend": settings["attention_backend"]}

    nextn = point["nextn"] if decode else settings["prefill_nextn"]
    if nextn:
        spec = {"method": "dspark", "num_speculative_tokens": nextn}
        if not decode and settings["enforce_eager"]:
            spec["enforce_eager"] = True
        opts["speculative_config"] = spec
    return opts


def inspect_worker_runtime(worker_obj):
    """Query device index and whether DSV4.1 decoder bounded replay is active."""
    device = worker_obj.device.index
    runner = getattr(worker_obj, "model_runner", None)
    root = getattr(runner, "model", None)
    inner = getattr(root, "model", root)
    replay_layers = getattr(root, "decoder_replay_layers", None)
    if replay_layers is None:
        replay_layers = getattr(inner, "decoder_replay_layers", None)
    replay_start = getattr(inner, "decoder_replay_start", None)
    if replay_layers is None and replay_start is None:
        return {"device": device, "decoder_replay_enabled": None, "decoder_replay_start": None}
    return {
        "device": device,
        "decoder_replay_enabled": replay_layers is not None,
        "decoder_replay_start": replay_start if replay_layers is not None else None,
    }


def collect_installed_packages():
    """Record installed versions of core and optional Ascend acceleration packages."""
    from importlib.metadata import PackageNotFoundError

    pkgs = {}
    for pkg in (
        "vllm",
        "vllm-ascend",
        "torch",
        "torch-npu",
        "triton-ascend",
        "deep-select-ascend",
        "deep-gemm-ascend",
    ):
        try:
            pkgs[pkg] = version(pkg)
        except PackageNotFoundError:
            continue
    return pkgs


def worker(rank, port, directory, args, point):
    os.environ.update(
        VLLM_DP_RANK=str(rank),
        VLLM_DP_RANK_LOCAL=str(rank),
        VLLM_DP_SIZE=str(DP),
        VLLM_DP_MASTER_IP="127.0.0.1",
        VLLM_DP_MASTER_PORT=str(port),
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_USE_V2_MODEL_RUNNER="1",
        OMP_NUM_THREADS=str(args.omp_num_threads),
    )
    for key, value in {
        "VLLM_USE_FASTOKENS": "1",
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
        "HCCL_BUFFSIZE": "1600",
        "HCCL_CONNECT_TIMEOUT": "1200",
        "HCCL_EXEC_TIMEOUT": "3600",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
        "OMP_PROC_BIND": "false",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    }.items():
        os.environ.setdefault(key, value)

    from vllm import LLM, SamplingParams

    llm = LLM(**engine_options(args, point))
    engine = llm.llm_engine
    try:
        cfg = engine.vllm_config
        pc = cfg.parallel_config
        require(
            (
                pc.data_parallel_size,
                pc.data_parallel_rank,
                pc.tensor_parallel_size,
                pc.enable_expert_parallel,
            )
            == (DP, rank, 1, True),
            "Expected DP8 TP1 EP8",
        )
        settings = resolve_engine_settings(args)
        decode = "decode_num_requests" in point
        expected_swa_replay = False if decode else settings["swa_bounded_replay"]
        require(
            cfg.cache_config.enable_prefix_caching
            and cfg.cache_config.swa_bounded_replay == expected_swa_replay,
            f"Expected prefix caching and swa_bounded_replay={expected_swa_replay}",
        )
        require(
            cfg.scheduler_config.max_num_batched_tokens == point["prefill_batch_size"],
            "Runtime changed the token budget",
        )
        require(hasattr(engine.engine_core, "engine_core"), "Need v0.34+ InprocClient")
        if not decode:
            actual_replay = getattr(
                engine.engine_core.engine_core.scheduler, "prefix_replay_tokens", 0
            )
            require(
                actual_replay == point["prefix_replay_tokens"],
                f"Expected prefix_replay_tokens={point['prefix_replay_tokens']}, got {actual_replay}",
            )
        # TP1 can still use an MP executor under DP8. Query the worker, since
        # the scheduler process may have no NPU context of its own.
        (runtime_info,) = engine.collective_rpc(inspect_worker_runtime)
        device = runtime_info["device"]
        kernel_cfg = getattr(cfg, "kernel_config", None)
        attn_cfg = getattr(cfg, "attention_config", None)
        effective_moe_backend = getattr(kernel_cfg, "moe_backend", None)
        effective_topk_backend = getattr(kernel_cfg, "sparse_indexer_topk_backend", None)
        raw_attn_backend = getattr(attn_cfg, "backend", None)
        effective_attn_backend = getattr(raw_attn_backend, "name", raw_attn_backend)
        if rank == 0:
            print(
                f"[DP0] runtime: device={device} "
                f"async_scheduling={cfg.scheduler_config.async_scheduling} "
                f"decoder_replay_enabled={runtime_info['decoder_replay_enabled']} "
                f"decoder_replay_start={runtime_info['decoder_replay_start']} "
                f"moe_backend={effective_moe_backend} "
                f"attention_backend={effective_attn_backend} "
                f"topk_backend={effective_topk_backend}",
                flush=True,
            )
        params = SamplingParams(
            temperature=0.3,
            top_p=0.95,
            top_k=1024,
            logprobs=5,
            ignore_eos=True,
            max_tokens=1,
            detokenize=False,
        )
        inputs = make_inputs(llm, args.seed + rank, point["batch_num_requests"])
        print(
            f"[DP{rank}] Priming {PREFIX + 1} tokens, then {point['batch_num_requests']} requests",
            flush=True,
        )
        if "decode_num_requests" in point:
            from vllm.sampling_params import RequestOutputKind

            spec = cfg.speculative_config
            require(
                (spec.num_speculative_tokens if spec else 0) == point["nextn"],
                "Runtime changed the requested DSpark width",
            )
            decode_params = SamplingParams(
                temperature=0.3,
                top_p=0.95,
                top_k=1024,
                logprobs=5,
                ignore_eos=True,
                max_tokens=point["max_tokens"],
                detokenize=False,
                output_kind=RequestOutputKind.DELTA,
                stream_interval=1,
            )
            result = run_decode(engine, point, params, decode_params, *inputs)
            metric = DECODE_METRIC
        else:
            result = run_batch(engine, point, params, *inputs)
            metric = METRIC
        result.update(
            rank=rank,
            async_scheduling=cfg.scheduler_config.async_scheduling,
            device=device,
            decoder_replay_enabled=runtime_info["decoder_replay_enabled"],
            decoder_replay_start=runtime_info["decoder_replay_start"],
            effective_moe_backend=effective_moe_backend,
            effective_attention_backend=effective_attn_backend,
            effective_topk_backend=effective_topk_backend,
            block_size=cfg.cache_config.block_size,
        )
        (directory / f"rank{rank}.json").write_text(json.dumps(result, indent=2))
        print(f"[DP{rank}] {result[metric]:.1f} tokens/s/NPU", flush=True)
    finally:
        engine.engine_core.shutdown()


def run_point(args, point, directory):
    directory.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctx = mp.get_context("spawn")
    processes = []
    deadline = time.monotonic() + args.timeout
    try:
        for rank in range(DP):
            proc = ctx.Process(
                target=worker, name=f"DP{rank}", args=(rank, port, directory, args, point)
            )
            proc.start()
            processes.append(proc)
        while True:
            for proc in processes:
                if proc.exitcode not in (None, 0):
                    raise RuntimeError(
                        f"{proc.name} exited with code {proc.exitcode}. "
                        "See the first worker traceback above."
                    )
            if all(proc.exitcode == 0 for proc in processes):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"Point timed out after {args.timeout} seconds")
            time.sleep(0.25)
    finally:
        # Limit cleanup to the ranks started by this benchmark.
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
        for proc in processes:
            proc.join(5)
            if proc.is_alive():
                proc.kill()
                proc.join()

    ranks = [json.loads((directory / f"rank{i}.json").read_text()) for i in range(DP)]
    return combine(args, point, ranks)


def combine(args, point, ranks):
    require([r["rank"] for r in ranks] == list(range(DP)), "Missing or duplicate DP ranks")
    require(len({r["device"] for r in ranks}) == DP, "Ranks did not bind eight distinct NPUs")
    decode = "decode_num_requests" in point
    mode = "decode" if decode else "prefill"
    if not decode:
        require(
            all(r["step_tokens"] == ranks[0]["step_tokens"] for r in ranks),
            "Ranks scheduled different token counts",
        )
    # DeepInfer emits rank 0; save all ranks as diagnostics, not as extra tokens.
    win = {k: v for k, v in ranks[0].items() if k.startswith(mode + "_")}
    settings = resolve_engine_settings(args)
    return {
        "engine": "vllm-ascend",
        "mode": mode,
        "profile": settings["profile"],
        "model_name": args.model,
        "context_length": CONTEXT,
        "prime_prompt_tokens": PREFIX + 1,
        "cached_tokens": PREFIX,
        "non_cached_tokens": SUFFIX,
        "dp_size": DP,
        "ep_size": DP,
        "tp_size": 1,
        "cp_size": 1,
        "profile_trace": False,
        "yoco_clip": 0 if decode or not settings["swa_bounded_replay"] else SWA_REPLAY_TOKENS,
        "swa_bounded_replay": False if decode else settings["swa_bounded_replay"],
        "enforce_eager": False if decode else settings["enforce_eager"],
        "enable_fused_mc2": settings["enable_fused_mc2"],
        "force_eplb": settings["force_eplb"],
        "sparse_indexer_topk_backend": settings["sparse_indexer_topk_backend"],
        "moe_backend": settings["moe_backend"],
        "attention_backend": settings["attention_backend"],
        "engram_storage": settings["engram_storage"],
        "decoder_replay_enabled": ranks[0].get("decoder_replay_enabled"),
        "decoder_replay_start": ranks[0].get("decoder_replay_start"),
        "effective_moe_backend": ranks[0].get("effective_moe_backend"),
        "effective_attention_backend": ranks[0].get("effective_attention_backend"),
        "effective_topk_backend": ranks[0].get("effective_topk_backend"),
        "prefix_pattern": "shared_per_dp_distinct_suffix",
        "seed": args.seed,
        "tokens_per_s_by_rank": [r[DECODE_METRIC if decode else METRIC] for r in ranks],
        "async_scheduling": ranks[0]["async_scheduling"],
        **point,
        **win,
    }


def read_rows(paths):
    for path in paths:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                yield json.loads(line)


def load_references(paths, mode, points):
    """Read multiple single-point or sweep JSONLs. Keep the last successful row."""
    refs = {}
    decode = mode == "decode"
    key = "decode_num_requests" if decode else "prefill_batch_size"
    metric = "decode_avg_sps" if decode else METRIC
    for data in read_rows(paths):
        if metric not in data or data.get(key) not in points:
            continue
        n = data[key]
        point = points[n]
        # Upstream serializes argparse's --cp via vars(args). Some downstream
        # runs additionally or exclusively expose cp_size.
        require(
            data.get("cp", data.get("cp_size")) == 1 and data.get("cp_size", 1) == 1,
            f"DeepInfer {key}={n}: expected cp or cp_size equal to 1",
        )
        required = {
            "context_length": CONTEXT,
            "non_cached_tokens": SUFFIX,
            "ep_size": DP,
            "dp_size": DP,
            "prefill_batch_size": point["prefill_batch_size"],
        }
        if decode:
            required.update(nextn=point["nextn"], mtp_varlen=False, yoco_clip=0)
        else:
            required["batch_num_requests"] = point["batch_num_requests"]
        for field, expected in required.items():
            require(
                data.get(field) == expected,
                f"DeepInfer {key}={n}: {field}={data.get(field)}, expected {expected}",
            )
        require(
            data.get("cached_tokens", PREFIX) == PREFIX
            and not data.get("profile")
            and data.get("prompt_mode", "text") == "text"
            and data.get("engine") != "vllm-ascend",
            f"Check DeepInfer input, cache and PROFILE=0 for {n}",
        )
        require(data[metric] > 0 and math.isfinite(data[metric]), "Invalid reference metric")
        if not decode and "prefill_window_steps" in data:
            require(
                0 < data["prefill_window_steps"] <= MEASURE
                and data["prefill_window_tokens"] == n * data["prefill_window_steps"],
                f"DeepInfer MNBT={n}: inconsistent measurement window",
            )
        refs[n] = data
    if paths:
        require(refs, f"No matching DeepInfer {mode} results")
    return refs


def summary_row(result, ref):
    """Only compare like-for-like rates. Never divide projected by delivered tokens."""
    decode = "decode_avg_sps" in result
    mode = "decode" if decode else "prefill"
    steps = mode + "_window_steps"
    row = {
        "mnbt": result["prefill_batch_size"],
        "requests_per_dp": result["batch_num_requests"],
        "vllm_steps": result[steps],
        "deepinfer_steps": ref.get(steps),
        "step_ms": result[mode + "_step_ms"],
    }
    if decode:
        sps = result["decode_avg_sps"]
        tau = 1 + result["nextn"] * result["assumed_acceptance"]
        di = ref.get("decode_avg_sps")
        count = result["decode_num_requests"]
        row.update(
            nextn=result["nextn"],
            assumed_acceptance=result["assumed_acceptance"],
            vllm_sps=sps,
            deepinfer_sps=di,
            deepinfer_step_ms=1000 / di if di else None,
            vllm_actual_tps_user=result["decode_actual_tokens_per_s_per_user"],
            vllm_actual_tps_npu=result[DECODE_METRIC],
            vllm_assumed_tps_user=sps * tau,
            deepinfer_assumed_tps_user=di * tau if di else None,
            vllm_assumed_tps_npu=sps * tau * count,
            deepinfer_assumed_tps_npu=di * tau * count if di else None,
            deepinfer_over_vllm_sps=di / sps if di else None,
        )
    else:
        rate = result[METRIC]
        di = ref.get(METRIC)
        row.update(
            vllm_tokens_per_s_per_npu=rate,
            deepinfer_tokens_per_s_per_npu=di,
            deepinfer_step_ms=1000 * ref["prefill_window_seconds"] / ref[steps]
            if ref.get("prefill_window_seconds")
            else None,
            deepinfer_over_vllm=di / rate if di else None,
        )
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=["prefill", "decode"], default="prefill")
    cli.add_argument(
        "--profile",
        choices=["colocated", "prefill", "prefill-max"],
        default="colocated",
        help=(
            "Engine preset: colocated (tutorial 5.1), prefill (tutorial 5.2: SWA replay + eager + "
            "fused_mc2=3), or prefill-max (prefill + force_eplb + deep_select for main/PR #25663)"
        ),
    )
    cli.add_argument(
        "--swa-bounded-replay",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override profile default for --swa-bounded-replay (prefill only)",
    )
    cli.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override profile default for --enforce-eager (prefill only)",
    )
    cli.add_argument(
        "--enable-fused-mc2",
        type=int,
        choices=(0, 1, 2, 3),
        default=None,
        help="Override additional_config.enable_fused_mc2 (prefill presets use 3)",
    )
    cli.add_argument(
        "--force-eplb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override additional_config.enable_force_eplb (prefill-max enables it)",
    )
    cli.add_argument(
        "--sparse-indexer-topk-backend",
        default=None,
        help="Optional indexer backend on main (e.g. deep_select or auto; prefill-max uses deep_select)",
    )
    cli.add_argument(
        "--moe-backend",
        default=None,
        help="Optional MoE backend on main (e.g. deep_gemm_mega_moe, deep_gemm_mega_moe_opt, or auto)",
    )
    cli.add_argument(
        "--attention-backend",
        default=None,
        help="Optional attention backend on main (e.g. FLASHMLA_MEGA_ATTN_DSV41 or auto)",
    )
    cli.add_argument(
        "--engram-storage",
        choices=["cpu", "hbm"],
        default="cpu",
        help="Engram table placement: cpu (default offload) or hbm (matches DeepInfer NPU / PR #24606)",
    )
    cli.add_argument(
        "--async-scheduling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly override vLLM async_scheduling",
    )
    cli.add_argument(
        "--prefill-nextn",
        type=int,
        choices=(0, 1, 3, 5),
        default=5,
        help="Prefill DSpark width (default 5; pass 0 to disable speculation in prefill)",
    )
    cli.add_argument("--model", default="/home/models/DeepSeek-V4.1-Flash")
    cli.add_argument("--mnbt", type=int, nargs="+", choices=POINTS)
    cli.add_argument("--decode-batches", type=int, nargs="+", choices=DECODE_BATCHES)
    cli.add_argument("--nextn", type=int, choices=(0, 3, 5), help="Decode DSpark width, default 3")
    cli.add_argument("--draft-acceptance", type=float, default=0.75, help="Projection only")
    cli.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    cli.add_argument("--max-model-len", type=int, default=1048576)
    cli.add_argument("--max-num-seqs", type=int, default=64)
    cli.add_argument("--omp-num-threads", type=int, default=10)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--timeout", type=int, default=5400, help="Seconds per sweep point")
    cli.add_argument("--out", type=Path, help="New output directory")
    cli.add_argument(
        "--deepinfer-results", type=Path, nargs="+", default=[], help="DeepInfer sweep JSONLs"
    )
    cli.add_argument(
        "--vllm-results", type=Path, nargs="+", help="Report from saved results, no engine"
    )
    cli.add_argument("--dry-run", action="store_true", help="Validate plan without loading vLLM")
    args = cli.parse_args()
    decode = args.mode == "decode"
    settings = resolve_engine_settings(args)
    if decode:
        if args.profile in ("prefill", "prefill-max") or args.swa_bounded_replay or args.enforce_eager:
            cli.error("Decode mode requires --profile colocated without prefill-only overrides")
        budgets = args.mnbt or [32768]
        if len(budgets) != 1 or not 0 <= args.draft_acceptance <= 1:
            cli.error("Decode needs one fixed MNBT and acceptance in [0,1]")
        nextn = 3 if args.nextn is None else args.nextn
        values = args.decode_batches or DECODE_BATCHES
        points = {n: decode_plan(n, budgets[0], nextn, args.draft_acceptance) for n in values}
    else:
        if args.decode_batches or args.nextn is not None:
            cli.error("Pass --mode decode to set decode batches or nextn")
        values = args.mnbt or POINTS
        replay_tokens = SWA_REPLAY_TOKENS if settings["swa_bounded_replay"] else 0
        points = {n: plan(n, replay_tokens=replay_tokens) for n in values}
    min_prefill_seqs = 0
    if not decode:
        per_req = SUFFIX + (SWA_REPLAY_TOKENS if settings["swa_bounded_replay"] else 0)
        min_prefill_seqs = math.ceil(max(values) / per_req) + int(settings["swa_bounded_replay"])
    if (
        not 0 < args.gpu_memory_utilization <= 1
        or args.max_model_len < CONTEXT + max(p.get("max_tokens", 1) for p in points.values())
        or args.max_num_seqs < 1
        or (not decode and args.max_num_seqs < min_prefill_seqs)
        or args.timeout <= 0
        or args.omp_num_threads <= 0
        or len(set(values)) != len(values)
    ):
        cli.error("Check memory, model length, max sequences, timeout and duplicate sweep points")
    refs = load_references(args.deepinfer_results, args.mode, points)
    print(
        f"DP{DP} TP1 EP{DP} | profile={settings['profile']} "
        f"swa_replay={False if decode else settings['swa_bounded_replay']} "
        f"eager={False if decode else settings['enforce_eager']} "
        f"fused_mc2={settings['enable_fused_mc2']} force_eplb={settings['force_eplb']} "
        f"topk={settings['sparse_indexer_topk_backend'] or 'auto'} "
        f"moe={settings['moe_backend'] or 'auto'} "
        f"attn={settings['attention_backend'] or 'auto'} "
        f"engram={settings['engram_storage']} "
        f"| context={CONTEXT} hit={PREFIX} new={SUFFIX}"
    )
    if decode:
        print(
            f"Decode nextn={nextn}, assumed acceptance={args.draft_acceptance:.2%}, "
            f"warmup={DECODE_WARMUP}, measured intervals={DECODE_MEASURE}"
        )
        print("MNBT   requests/DP   max_seqs   output limit")
        for n, p in points.items():
            print(
                f"{p['prefill_batch_size']:5} {n:13} {max(n, args.max_num_seqs):10} {p['max_tokens']:14}"
            )
    else:
        print("MNBT   requests/DP   sched/req   full steps   tail   window steps   net new tokens/DP")
        for n, p in points.items():
            net_window = n * MEASURE * SUFFIX / p["scheduled_tokens_per_request"]
            print(
                f"{n:5} {p['batch_num_requests']:13} {p['scheduled_tokens_per_request']:11} "
                f"{p['full_steps']:12} {p['tail_tokens']:6} {MEASURE:14} {net_window:19.1f}"
            )
    if refs and points.keys() - refs.keys():
        warnings.warn(f"Missing DeepInfer points: {sorted(points.keys() - refs.keys())}")
    if args.dry_run:
        return
    saved = {}
    packages = {}
    if args.vllm_results:
        key = "decode_num_requests" if decode else "prefill_batch_size"
        for row in read_rows(args.vllm_results):
            require(
                row.get("engine") == "vllm-ascend" and row.get("mode", "prefill") == args.mode,
                "Wrong saved engine or mode",
            )
            n = row[key]
            if n in points:
                require(
                    row["prefill_batch_size"] == points[n]["prefill_batch_size"]
                    and row["batch_num_requests"] == points[n]["batch_num_requests"]
                    and all(
                        row[k] == v
                        for k, v in {
                            "context_length": CONTEXT,
                            "cached_tokens": PREFIX,
                            "non_cached_tokens": SUFFIX,
                            "dp_size": DP,
                            "ep_size": DP,
                            "cp_size": 1,
                        }.items()
                    ),
                    f"Wrong saved workload for {n}",
                )
                if decode:
                    require(
                        row["nextn"] == nextn
                        and row["assumed_acceptance"] == args.draft_acceptance,
                        "Wrong nextn or assumed acceptance in saved run",
                    )
                saved[n] = row
        require(saved, "No matching vLLM results")
    else:
        if not Path(args.model).is_dir():
            cli.error(f"Local model directory not found: {args.model}")
        packages = collect_installed_packages()
    root = args.out or Path("results") / datetime.now().strftime(f"{args.mode}-%Y%m%d-%H%M%S")
    root.mkdir(parents=True, exist_ok=False)
    config = {
        "args": vars(args),
        "packages": packages,
        "engine_options": [] if saved else [engine_options(args, p) for p in points.values()],
    }
    (root / "config.json").write_text(json.dumps(config, indent=2, default=str))
    print(f"Output: {root.resolve()}", flush=True)
    with (
        (root / "results.jsonl").open("w") as raw,
        (root / "summary.csv").open("w", newline="") as table,
    ):
        writer = None
        for n, point in points.items():
            if saved and n not in saved:
                warnings.warn(f"No saved vLLM point for {n}")
                continue
            print(f"{args.mode} point {n}", flush=True)
            result = saved[n] if saved else run_point(args, point, root / str(n))
            print(json.dumps(result), file=raw, flush=True)
            row = summary_row(result, refs.get(n, {}))
            if writer is None:
                writer = csv.DictWriter(table, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            table.flush()
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
