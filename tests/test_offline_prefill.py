"""CPU-only checks. No model, vLLM or NPU is used here."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from offline_prefill import bench


class FakeEngine:
    """Submit full steps, return their outputs one call later, then drain."""

    def __init__(self, budget, hit=bench.PREFIX, replay=0):
        self.budget = budget
        self.hit = hit
        self.replay = replay
        self.prefix_replay_tokens = replay
        self.requests = {}
        self.engine_core = NS(engine_core=NS(scheduler=self))
        self.waiting = {}
        self.outputs = []

    def add_request(self, name, prompt, params):
        tokens = prompt["prompt_token_ids"]
        if name == "prime":
            if len(tokens) != bench.PREFIX + 1:
                raise AssertionError("prime must end one token after the shared boundary")
            self.prefix = tokens[:-1]
            self.guard = tokens[-1]
        elif (
            tokens[: bench.PREFIX] != self.prefix
            or len(tokens) != bench.CONTEXT
            or tokens[bench.PREFIX] == self.guard
        ):
            raise AssertionError("bad prompt")
        self.waiting[name] = 0
        self.requests[name] = NS(
            prefill_stats=NS(num_local_cached_tokens=self.hit, num_external_cached_tokens=0)
        )

    def has_unfinished_requests(self):
        return bool(self.waiting or self.outputs)

    def schedule(self):
        new, counts = [], {}
        left = self.budget
        per_req = bench.SUFFIX + self.replay
        while left and self.waiting:
            key = next(iter(self.waiting))
            done = self.waiting[key]
            if not done:
                new.append(NS(req_id=key, num_computed_tokens=self.hit - self.replay))
            counts[key] = min(per_req - done, left)
            left -= counts[key]
            self.waiting[key] += counts[key]
            if self.waiting[key] == per_req:
                del self.waiting[key]
                self.outputs.append(
                    NS(
                        request_id=key,
                        finished=True,
                        num_cached_tokens=self.hit,
                        prompt_token_ids=range(bench.CONTEXT),
                        outputs=[NS(token_ids=[1])],
                    )
                )
        return NS(
            scheduled_new_reqs=new,
            num_scheduled_tokens=counts,
            total_num_scheduled_tokens=sum(counts.values()),
            preempted_req_ids=None,
        )

    def step(self):
        if "prime" in self.waiting:
            self.waiting.clear()
            return [NS(finished=True)]
        prev, self.outputs = self.outputs, []
        self.schedule()
        return prev


def inputs(n=64, seed=0):
    tok = NS(get_added_vocab=lambda: {"special": 1}, all_special_ids=[0])
    llm = NS(get_tokenizer=lambda: tok, llm_engine=NS(model_config=NS(get_vocab_size=lambda: 512)))
    return bench.make_inputs(llm, seed, n)


class PrefillTests(unittest.TestCase):
    def test_workload(self):
        plans = [bench.plan(n) for n in bench.POINTS]
        self.assertEqual([p["prefill_num_requests"] for p in plans], [16, 31, 62, 124, 248])
        self.assertEqual([p["batch_num_requests"] for p in plans], [64, 64, 64, 124, 248])
        self.assertEqual([p["full_steps"] for p in plans], [128, 64, 32, 31, 31])

    def test_prompts(self):
        prefix, remaining, guard = inputs(248)
        self.assertEqual(len(prefix), 126976)
        self.assertEqual(prefix, inputs()[0])
        self.assertNotEqual(prefix, inputs(seed=1)[0])
        self.assertGreater(min(prefix), 1)
        first = set()
        for suffix in remaining:
            self.assertEqual(len(suffix), 4096)
            self.assertGreater(min(suffix), 1)
            first.add(suffix[0])
        self.assertEqual(len(first), 248)
        self.assertGreater(guard, 1)
        self.assertNotIn(guard, first)

    def test_diagnose_cache_miss_vs_replay(self):
        for local, replay in [(126848, 0), (126976, 128)]:
            stats = NS(num_local_cached_tokens=local, num_external_cached_tokens=0)
            sched = NS(requests={"0": NS(prefill_stats=stats)}, prefix_replay_tokens=replay)
            req = NS(req_id="0", num_computed_tokens=126848)
            with self.assertRaisesRegex(
                RuntimeError, f"starts at 126848.*local_hit={local}.*prefix_replay_tokens={replay}"
            ):
                bench.check_start(sched, req, first=False)

    def test_window_excludes_warmup_and_timestamp_anchor(self):
        steps = [(4096, i * 10) for i in range(54)]
        steps += [(4096, 530 + i * 0.25) for i in range(1, 11)]
        row = bench.summarize(bench.plan(4096), steps, {126976: 64})
        self.assertEqual(row["prefill_window_seconds"], 2.5)
        self.assertEqual(row["prefill_window_tokens"], 40960)
        self.assertEqual(row[bench.METRIC], 16384)
        steps[-2] = (4095, steps[-2][1])
        with self.assertRaisesRegex(RuntimeError, "Underfilled"):
            bench.summarize(bench.plan(4096), steps, {126976: 64})

    def test_async_with_chunked_and_batched_prefill(self):
        for budget in bench.POINTS:
            with self.subTest(budget=budget):
                p = bench.plan(budget)
                engine = FakeEngine(budget)
                times = [i * 0.125 for i in range(p["full_steps"])] + [1000]
                with patch.object(bench.time, "perf_counter", side_effect=times):
                    row = bench.run_batch(engine, p, None, *inputs(p["batch_num_requests"]))
                self.assertEqual(row[bench.METRIC], budget * 8)
                self.assertEqual(row["prefill_step_ms"], 125)
                self.assertEqual(row["cache_hit_histogram"], {126976: p["batch_num_requests"]})
                self.assertEqual(engine.schedule, FakeEngine.schedule.__get__(engine))

    def test_reject_incorrect_hit_and_restore_observer(self):
        for hit in [0, 126848, 127104]:
            engine = FakeEngine(4096, hit)
            with self.assertRaisesRegex(RuntimeError, "expected 126976"):
                bench.run_batch(engine, bench.plan(4096), None, *inputs())
            self.assertEqual(engine.schedule, FakeEngine.schedule.__get__(engine))

    def test_rank0_and_binding(self):
        ranks = [
            {
                "rank": i,
                "device": i,
                "async_scheduling": True,
                "step_tokens": [4096] * 64,
                "prefill_tokens_per_s_per_gpu": 20000 + i,
            }
            for i in range(8)
        ]
        args = NS(model="model", seed=0)
        self.assertEqual(bench.combine(args, bench.plan(4096), ranks)[bench.METRIC], 20000)
        ranks[-1]["device"] = 0
        with self.assertRaisesRegex(RuntimeError, "distinct NPUs"):
            bench.combine(args, bench.plan(4096), ranks)

    def test_deepinfer_reference(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            row = {
                "ep_size": 8,
                "dp_size": 8,
                "cp_size": 1,
                "context_length": 131072,
                "non_cached_tokens": 4096,
                "batch_num_requests": 64,
                "prefill_batch_size": 8192,
                "prefill_tokens_per_s_per_gpu": 32000,
            }
            path.write_text(json.dumps(row))
            points = {8192: bench.plan(8192)}
            self.assertEqual(bench.load_references([path], "prefill", points), {8192: row})
            row["non_cached_tokens"] = 8192
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(RuntimeError, "non_cached_tokens"):
                bench.load_references([path], "prefill", points)

    def test_swa_bounded_replay_workload_and_net_new_scaling(self):
        plans = [bench.plan(n, replay_tokens=bench.SWA_REPLAY_TOKENS) for n in bench.POINTS]
        self.assertEqual([p["full_steps"] for p in plans], [132, 66, 33, 31, 31])
        self.assertEqual([p["tail_tokens"] for p in plans], [0, 0, 0, 15872, 31744])
        for p in plans:
            budget = p["prefill_batch_size"]
            with self.subTest(budget=budget):
                engine = FakeEngine(budget, hit=bench.PREFIX, replay=bench.SWA_REPLAY_TOKENS)
                total_steps = p["full_steps"] + int(p["tail_tokens"] > 0)
                times = [i * 0.125 for i in range(total_steps)] + [1000]
                with patch.object(bench.time, "perf_counter", side_effect=times):
                    row = bench.run_batch(engine, p, None, *inputs(p["batch_num_requests"]))
                self.assertAlmostEqual(row["prefill_scheduled_tokens_per_s_per_gpu"], budget * 8)
                self.assertAlmostEqual(
                    row[bench.METRIC], budget * 8 * bench.SUFFIX / (bench.SUFFIX + 128)
                )
                self.assertEqual(row["prefill_step_ms"], 125)
                self.assertEqual(len(row["step_tokens"]), total_steps)
                if p["tail_tokens"]:
                    self.assertEqual(row["step_tokens"][-1], p["tail_tokens"])

        # Under SWA replay, a true cache miss to 126848 must still fail local_hit check.
        stats = NS(num_local_cached_tokens=126848, num_external_cached_tokens=0)
        sched = NS(requests={"0": NS(prefill_stats=stats)}, prefix_replay_tokens=128)
        req = NS(req_id="0", num_computed_tokens=126848)
        with self.assertRaisesRegex(RuntimeError, "local_hit=126848"):
            bench.check_start(sched, req, first=False, expected_replay=128)

    def test_engine_options_profiles_and_overrides(self):
        base = NS(
            model="/m",
            max_model_len=1048576,
            max_num_seqs=64,
            gpu_memory_utilization=0.90,
            profile="colocated",
            swa_bounded_replay=None,
            enforce_eager=None,
            enable_fused_mc2=None,
            force_eplb=False,
            sparse_indexer_topk_backend=None,
            async_scheduling=None,
            prefill_nextn=5,
        )
        col = bench.engine_options(base, bench.plan(4096))
        self.assertFalse(col["swa_bounded_replay"])
        self.assertEqual(col["compilation_config"], {"cudagraph_mode": "FULL_DECODE_ONLY"})
        self.assertNotIn("enforce_eager", col)
        self.assertEqual(
            col["additional_config"],
            {"multistream_overlap_shared_expert": True, "combine_quant_mode": 4},
        )

        prefill_args = NS(
            **{
                **vars(base),
                "profile": "prefill",
                "force_eplb": True,
                "sparse_indexer_topk_backend": "deep_select",
            }
        )
        pre = bench.engine_options(prefill_args, bench.plan(8192, replay_tokens=128))
        self.assertTrue(pre["swa_bounded_replay"])
        self.assertTrue(pre["enforce_eager"])
        self.assertNotIn("compilation_config", pre)
        self.assertEqual(pre["sparse_indexer_topk_backend"], "deep_select")
        self.assertEqual(
            pre["speculative_config"],
            {"method": "dspark", "num_speculative_tokens": 5, "enforce_eager": True},
        )
        self.assertEqual(
            pre["additional_config"],
            {
                "multistream_engram_overlap": False,
                "multistream_overlap_shared_expert": False,
                "enable_cpu_binding": True,
                "enable_fused_mc2": 3,
                "enable_force_eplb": True,
            },
        )

        no_spec = bench.engine_options(NS(**{**vars(prefill_args), "prefill_nextn": 0}), bench.plan(8192))
        self.assertNotIn("speculative_config", no_spec)

        max_args = NS(
            **{
                **vars(base),
                "profile": "prefill-max",
                "force_eplb": None,
                "sparse_indexer_topk_backend": None,
                "engram_storage": "hbm",
            }
        )
        pmax = bench.engine_options(max_args, bench.plan(16384, replay_tokens=128))
        self.assertTrue(pmax["swa_bounded_replay"])
        self.assertTrue(pmax["enforce_eager"])
        self.assertEqual(pmax["sparse_indexer_topk_backend"], "deep_select")
        self.assertEqual(
            pmax["engram_config"],
            {"cpu_offload": False, "dp_shared_memory": False, "embedding_across_dp": True},
        )
        self.assertTrue(pmax["additional_config"]["enable_force_eplb"])
        self.assertEqual(pmax["additional_config"]["enable_fused_mc2"], 3)

        override_max = bench.engine_options(
            NS(
                **{
                    **vars(max_args),
                    "force_eplb": False,
                    "sparse_indexer_topk_backend": "auto",
                    "moe_backend": "deep_gemm_mega_moe",
                    "attention_backend": "FLASHMLA_MEGA_ATTN_DSV41",
                }
            ),
            bench.plan(16384, replay_tokens=128),
        )
        self.assertNotIn("enable_force_eplb", override_max["additional_config"])
        self.assertNotIn("sparse_indexer_topk_backend", override_max)
        self.assertEqual(override_max["moe_backend"], "deep_gemm_mega_moe")
        self.assertEqual(
            override_max["attention_config"], {"backend": "FLASHMLA_MEGA_ATTN_DSV41"}
        )

        auto_backends = bench.engine_options(
            NS(**{**vars(max_args), "moe_backend": "auto", "attention_backend": "auto"}),
            bench.plan(16384, replay_tokens=128),
        )
        self.assertNotIn("moe_backend", auto_backends)
        self.assertNotIn("attention_config", auto_backends)

        dec_128 = bench.engine_options(base, bench.decode_plan(128, 16384, 3, 0.75))
        self.assertEqual(dec_128["compilation_config"], {"cudagraph_mode": "FULL_DECODE_ONLY"})
        dec_256 = bench.engine_options(base, bench.decode_plan(256, 16384, 3, 0.75))
        self.assertEqual(
            dec_256["compilation_config"],
            {"cudagraph_mode": "FULL_DECODE_ONLY", "max_cudagraph_capture_size": 1024},
        )

    def test_inspect_worker_runtime(self):
        active = NS(
            device=NS(index=3),
            model_runner=NS(
                model=NS(model=NS(decoder_replay_layers=object(), decoder_replay_start=20))
            ),
        )
        self.assertEqual(
            bench.inspect_worker_runtime(active),
            {"device": 3, "decoder_replay_enabled": True, "decoder_replay_start": 20},
        )
        disabled = NS(
            device=NS(index=1),
            model_runner=NS(model=NS(model=NS(decoder_replay_layers=None, decoder_replay_start=40))),
        )
        self.assertEqual(
            bench.inspect_worker_runtime(disabled),
            {"device": 1, "decoder_replay_enabled": False, "decoder_replay_start": None},
        )
        unknown = NS(device=NS(index=0))
        self.assertEqual(
            bench.inspect_worker_runtime(unknown),
            {"device": 0, "decoder_replay_enabled": None, "decoder_replay_start": None},
        )


class FakeDecodeEngine(FakeEngine):
    """Mix admission and generation, then return one DELTA per active request."""

    def __init__(self, nextn=3, delivered=2):
        super().__init__(32768)
        self.dp_group = object()
        self.vllm_config = NS(parallel_config=NS(has_unfinished_dp=lambda group, pending: pending))
        self.nextn, self.delivered = nextn, delivered
        self.active = set()
        self.decode_calls = 0

    def schedule(self):
        admitted = list(self.waiting)[:8]
        drafts = {k: [-1] * self.nextn for k in self.active}
        counts = {k: self.nextn + 1 for k in self.active}
        for k in admitted:
            del self.waiting[k]
            counts[k] = bench.SUFFIX
        self.active.update(admitted)
        return NS(
            scheduled_new_reqs=[NS(req_id=k, num_computed_tokens=self.hit) for k in admitted],
            num_scheduled_tokens=counts,
            scheduled_spec_decode_tokens=drafts,
            preempted_req_ids=None,
        )

    def step(self):
        if "prime" in self.waiting:
            return super().step()
        batch = self.schedule()
        new = {r.req_id for r in batch.scheduled_new_reqs}
        if not new:
            self.decode_calls += 1
        return [
            NS(
                request_id=k,
                prompt_token_ids=range(bench.CONTEXT),
                num_cached_tokens=self.hit,
                finished=False,
                outputs=[NS(token_ids=[1] * (1 if k in new else self.delivered))],
            )
            for k in self.active
        ]

    def abort_request(self, ids):
        self.active.difference_update(ids)


class DecodeTests(unittest.TestCase):
    def test_fixed_batch_and_actual_vs_assumed_rates(self):
        p = bench.decode_plan(16, 32768, 3, 0.75)
        engine = FakeDecodeEngine()
        times = [i / 8 for i in range(171)]
        with patch.object(bench.time, "perf_counter", side_effect=times):
            result = bench.run_decode(engine, p, None, None, *inputs(16))
        self.assertFalse(engine.active)
        self.assertEqual(engine.decode_calls, 171)
        self.assertEqual(result["startup_steps"], 2)
        self.assertEqual(result["decode_window_steps"], 60)
        self.assertEqual(result["decode_window_tokens"], 60 * 16 * 2)
        self.assertEqual(result["decode_avg_sps"], 8)
        self.assertEqual(result[bench.DECODE_METRIC], 256)
        self.assertEqual(result["decode_assumed_tokens_per_s_per_npu"], 416)
        ref = {"decode_avg_sps": 10, "decode_window_steps": 54, "decode_tokens_per_s_per_gpu": 640}
        row = bench.summary_row({**result, **p}, ref)
        self.assertEqual(row["deepinfer_assumed_tps_npu"], 520)
        self.assertEqual(row["deepinfer_over_vllm_sps"], 1.25)

    def test_without_speculation(self):
        p = bench.decode_plan(8, 32768, 0, 0.75)
        result = bench.run_decode(FakeDecodeEngine(0, 1), p, None, None, *inputs(8))
        self.assertAlmostEqual(
            result[bench.DECODE_METRIC], result["decode_assumed_tokens_per_s_per_npu"]
        )

    def test_invalid_width_and_hit(self):
        p = bench.decode_plan(8, 32768, 3, 0.75)
        with self.assertRaisesRegex(RuntimeError, "expected 8 requests"):
            bench.run_decode(FakeDecodeEngine(5), p, None, None, *inputs(8))
        engine = FakeDecodeEngine()
        engine.hit = bench.PREFIX - 128
        with self.assertRaisesRegex(RuntimeError, "starts at 126848, expected 126976"):
            bench.run_decode(engine, p, None, None, *inputs(8))

    def test_reject_mixed_reference(self):
        p = bench.decode_plan(8, 32768, 3, 0.75)
        ref = {
            "ep_size": 8,
            "dp_size": 8,
            "cp": 1,
            "context_length": 131072,
            "non_cached_tokens": 4096,
            "prefill_batch_size": 32768,
            "nextn": 3,
            "decode_num_requests": 8,
            "decode_avg_sps": 10,
            "mtp_varlen": False,
            "yoco_clip": 0,
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            path.write_text(json.dumps(ref))
            self.assertEqual(bench.load_references([path], "decode", {8: p})[8], ref)
            path.write_text(json.dumps({**ref, "cp_size": 2}))
            with self.assertRaisesRegex(RuntimeError, "cp_size"):
                bench.load_references([path], "decode", {8: p})
            for key, bad in (
                ("nextn", 5),
                ("mtp_varlen", True),
                ("yoco_clip", 140),
                ("ep_size", 64),
            ):
                path.write_text(json.dumps({**ref, key: bad}))
                with self.assertRaisesRegex(RuntimeError, key):
                    bench.load_references([path], "decode", {8: p})

    def test_separate_prefill_files_with_nine_clean_steps(self):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            points = {n: bench.plan(n) for n in (2048, 4096)}
            for n, p in points.items():
                path = Path(d) / f"{n}.jsonl"
                row = {
                    **p,
                    "dp_size": 8,
                    "cp_size": 1,
                    "ep_size": 8,
                    "context_length": 131072,
                    "non_cached_tokens": 4096,
                    "prefill_window_steps": 9,
                    "prefill_window_tokens": 9 * n,
                    "prefill_window_seconds": 9,
                    bench.METRIC: n,
                }
                path.write_text(json.dumps(row))
                paths.append(path)
            refs = bench.load_references(paths, "prefill", points)
            self.assertEqual(set(refs), set(points))
            ref = refs[4096]
            result = {
                **ref,
                "prefill_window_steps": 10,
                "prefill_step_ms": 2000,
                bench.METRIC: 2048,
            }
            row = bench.summary_row(result, ref)
            self.assertEqual((row["vllm_steps"], row["deepinfer_steps"]), (10, 9))
            self.assertEqual(row["deepinfer_over_vllm"], 2)


if __name__ == "__main__":
    unittest.main()
