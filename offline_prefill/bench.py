"""Single-node DeepSeek-V4.1-Flash prefill sweep on eight 950DTs.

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
POINTS = (2048, 4096, 8192, 16384, 32768)
WARMUP, MEASURE, PROFILE = 5, 10, 2
METRIC = "prefill_tokens_per_s_per_gpu"


def plan(budget):
    # DeepInfer examples/benchmark.py at 5393484, PROFILE=0. Profile slots
    # still contribute to the request count, even in a non-profile sweep.
    supply = WARMUP + 2 * (MEASURE + 1) + 2 * PROFILE
    prefill = min(512, math.ceil(supply * budget / SUFFIX))
    requests = max(64, prefill)  # DeepInfer --decode_num_requests 64
    return {
        "prefill_batch_size": budget,
        "prefill_num_requests": prefill,
        "batch_num_requests": requests,
        "full_steps": requests * SUFFIX // budget,
    }


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def summarize(point, steps, hits):
    """Validate the whole workload before using its final 11 step timestamps."""
    budget = point["prefill_batch_size"]
    count = point["batch_num_requests"]
    require(hits == {PREFIX: count}, f"Expected {count} hits of {PREFIX}, got {hits}")
    require(len(steps) == point["full_steps"], f"Unexpected step count {len(steps)}")
    require(all(n == budget for n, _ in steps), "Underfilled or oversized prefill step")
    require(sum(n for n, _ in steps) == count * SUFFIX, "Scheduled token mismatch")
    window = steps[WARMUP:][-(MEASURE + 1) :]
    require(len(window) == MEASURE + 1, "Insufficient steady-state samples")
    intervals = [b[1] - a[1] for a, b in itertools.pairwise(window)]
    require(all(dt > 0 for dt in intervals), "Non-monotonic step timestamps")
    seconds = sum(intervals)
    tokens = sum(n for n, _ in window[1:])
    return {
        "prefill_window_steps": len(intervals),
        "prefill_window_seconds": seconds,
        "prefill_window_tokens": tokens,
        "prefill_step_ms": 1000 * seconds / len(intervals),
        METRIC: tokens / seconds,  # CP=TP=1, one NPU per rank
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
    return prefix, ([token] + rng.choices(vocab, k=SUFFIX - 1) for token in first)


def run_batch(engine, point, params, prefix, suffixes):
    """No HTTP, background queue or timed tokenization. Observe actual scheduling."""
    scheduler = engine.engine_core.engine_core.scheduler
    engine.add_request("prime", {"type": "token", "prompt_token_ids": prefix}, params)
    primed = 0
    while engine.has_unfinished_requests():
        primed += sum(out.finished for out in engine.step())
    require(primed == 1, "Prefix warm-up did not complete")

    pending = set()
    for i, suffix in enumerate(suffixes):
        name = str(i)
        engine.add_request(name, {"type": "token", "prompt_token_ids": prefix + suffix}, params)
        pending.add(name)
    require(len(pending) == point["batch_num_requests"], "Wrong number of requests")
    gc.collect()
    # RequestOutput alone cannot distinguish the two 2K steps of a 4K suffix.
    # Observe the unmodified scheduler result on this instance only. Async
    # outputs may arrive later, so keep completion and submission separate.
    original = scheduler.schedule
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
            require(
                req.num_computed_tokens == PREFIX,
                f"{req.req_id} starts at {req.num_computed_tokens}, expected {PREFIX}. "
                "Check local prefix caching, SWA replay and KV capacity.",
            )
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
                require(
                    scheduled == point["prefill_batch_size"],
                    f"Step {len(steps) + 1} scheduled {scheduled} tokens, expected "
                    f"{point['prefill_batch_size']}. Check KV capacity and scheduler limits.",
                )
                steps.append((scheduled, stamp))
            elif steps and len(steps) < point["full_steps"]:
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
        and all(n == SUFFIX for n in totals.values()),
        "Per-request token mismatch",
    )
    return {
        **summarize(point, steps, dict(hits)),
        "cache_hit_histogram": dict(hits),
        "step_tokens": [n for n, _ in steps],
        "step_end_seconds": [t - steps[0][1] for _, t in steps],
    }


def engine_options(args, point):
    return {
        "model": args.model,
        "tokenizer_mode": "deepseek_v41",
        "trust_remote_code": True,
        "tensor_parallel_size": 1,
        "enable_expert_parallel": True,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": point["prefill_batch_size"],
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "block_size": 128,
        "swa_bounded_replay": False,
        "quantization": "deepseek_v4_fp8",
        "engram_config": {"cpu_offload": True, "dp_shared_memory": True},
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
        "speculative_config": {"method": "dspark", "num_speculative_tokens": 5},
        "additional_config": {"multistream_overlap_shared_expert": True, "combine_quant_mode": 4},
        "disable_log_stats": True,
    }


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
        require(
            cfg.cache_config.enable_prefix_caching and not cfg.cache_config.swa_bounded_replay,
            "Expected prefix caching and no SWA bounded replay",
        )
        require(
            cfg.scheduler_config.max_num_batched_tokens == point["prefill_batch_size"],
            "Runtime changed the token budget",
        )
        require(hasattr(engine.engine_core, "engine_core"), "Need v0.34.0 InprocClient")
        # TP1 can still use an MP executor under DP8. Query the worker, since
        # the scheduler process may have no NPU context of its own.
        (device,) = engine.collective_rpc(lambda worker: worker.device.index)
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
            f"[DP{rank}] Priming {PREFIX} tokens, then {point['batch_num_requests']} requests",
            flush=True,
        )
        result = run_batch(engine, point, params, *inputs)
        result.update(
            rank=rank,
            async_scheduling=cfg.scheduler_config.async_scheduling,
            device=device,
            block_size=cfg.cache_config.block_size,
        )
        (directory / f"rank{rank}.json").write_text(json.dumps(result, indent=2))
        print(f"[DP{rank}] {result[METRIC]:.1f} tokens/s/NPU", flush=True)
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
    require(
        all(r["step_tokens"] == ranks[0]["step_tokens"] for r in ranks),
        "Ranks scheduled different token counts",
    )
    # DeepInfer emits rank 0; save all ranks as diagnostics, not as extra tokens.
    win = {k: v for k, v in ranks[0].items() if k.startswith("prefill_")}
    return {
        "engine": "vllm-ascend",
        "model_name": args.model,
        "context_length": CONTEXT,
        "cached_tokens": PREFIX,
        "non_cached_tokens": SUFFIX,
        "dp_size": DP,
        "ep_size": DP,
        "tp_size": 1,
        "cp_size": 1,
        "profile": False,
        "yoco_clip": 0,
        "swa_bounded_replay": False,
        "prefix_pattern": "shared_per_dp_distinct_suffix",
        "seed": args.seed,
        "tokens_per_s_by_rank": [r[METRIC] for r in ranks],
        "async_scheduling": ranks[0]["async_scheduling"],
        **point,
        **win,
    }


def load_reference(path):
    if not path:
        return {}
    refs = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        if METRIC not in data:
            continue
        budget = data["prefill_batch_size"]
        if budget not in POINTS:
            continue
        required = {
            "context_length": CONTEXT,
            "non_cached_tokens": SUFFIX,
            "ep_size": DP,
            "dp_size": DP,
            "cp_size": 1,
            "batch_num_requests": plan(budget)["batch_num_requests"],
        }
        for key, value in required.items():
            require(
                data.get(key) == value,
                f"DeepInfer MNBT={budget}: {key}={data.get(key)}, expected {value}",
            )
        require(
            data.get("cached_tokens", PREFIX) == PREFIX and not data.get("profile"),
            f"DeepInfer MNBT={budget}: check cached_tokens and PROFILE=0",
        )
        require(data[METRIC] > 0 and math.isfinite(data[METRIC]), "Invalid reference throughput")
        refs[budget] = data[METRIC]  # latest successful point, as in plot_pareto.py
    require(refs, "No DeepInfer prefill results found")
    return refs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", default="/home/models/DeepSeek-V4.1-Flash")
    cli.add_argument("--mnbt", type=int, nargs="+", choices=POINTS, default=list(POINTS))
    cli.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    cli.add_argument("--max-model-len", type=int, default=1048576)
    cli.add_argument("--max-num-seqs", type=int, default=64)
    cli.add_argument("--omp-num-threads", type=int, default=10)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--timeout", type=int, default=5400, help="Seconds per sweep point")
    cli.add_argument("--out", type=Path, help="New output directory")
    cli.add_argument("--deepinfer-results", type=Path, help="DeepInfer sweep results.jsonl")
    cli.add_argument("--dry-run", action="store_true", help="Validate plan without loading vLLM")
    args = cli.parse_args()
    if (
        not 0 < args.gpu_memory_utilization <= 1
        or args.max_model_len <= CONTEXT
        or args.max_num_seqs < max(args.mnbt) // SUFFIX
        or args.max_num_seqs < 1
        or args.timeout <= 0
        or args.omp_num_threads <= 0
        or len(set(args.mnbt)) != len(args.mnbt)
    ):
        cli.error("Check memory, model length, max sequences, timeout and duplicate budgets")
    refs = load_reference(args.deepinfer_results)
    print(f"DP{DP} TP1 EP{DP} | context={CONTEXT} hit={PREFIX} new={SUFFIX}")
    print("MNBT   requests/DP   full steps   window steps   window tokens/DP")
    for n in args.mnbt:
        p = plan(n)
        print(
            f"{n:5} {p['batch_num_requests']:13} {p['full_steps']:12} {MEASURE:14} {n * MEASURE:18}"
        )
    if args.dry_run:
        return
    if not Path(args.model).is_dir():
        cli.error(f"Local model directory not found: {args.model}")
    packages = {pkg: version(pkg) for pkg in ("vllm", "vllm-ascend", "torch", "torch-npu")}
    for pkg, expected in (("vllm", "0.34.0"), ("vllm-ascend", "0.34.0rc1")):
        if packages[pkg].split("+")[0] != expected:
            warnings.warn(
                f"Expected {pkg} {expected}, found {packages[pkg]}. Verify the image tag."
            )
    root = args.out or Path("results") / datetime.now().strftime("prefill-%Y%m%d-%H%M%S")
    root.mkdir(parents=True, exist_ok=False)
    config = {
        "args": vars(args),
        "packages": packages,
        "engine_options": [engine_options(args, plan(n)) for n in args.mnbt],
    }
    (root / "config.json").write_text(json.dumps(config, indent=2, default=str))
    print(f"Output: {root.resolve()}", flush=True)
    with (
        (root / "results.jsonl").open("w") as raw,
        (root / "summary.csv").open("w", newline="") as table,
    ):
        writer = csv.writer(table)
        writer.writerow(
            [
                "mnbt",
                "requests_per_dp",
                "step_ms",
                "vllm_tokens_per_s_per_npu",
                "deepinfer_tokens_per_s_per_npu",
                "deepinfer_over_vllm",
            ]
        )
        for n in args.mnbt:
            print(f"Starting MNBT={n}", flush=True)
            result = run_point(args, plan(n), root / str(n))
            rate = result[METRIC]
            ratio = refs[n] / rate if n in refs else None
            print(json.dumps(result), file=raw, flush=True)
            writer.writerow(
                [
                    n,
                    result["batch_num_requests"],
                    result["prefill_step_ms"],
                    rate,
                    refs.get(n),
                    ratio,
                ]
            )
            table.flush()
            print(
                f"MNBT={n}  {result['prefill_step_ms']:.2f} ms/step  {rate:.1f} tokens/s/NPU"
                + (f"  DeepInfer/vLLM={ratio:.3f}x" if ratio else ""),
                flush=True,
            )


if __name__ == "__main__":
    main()
