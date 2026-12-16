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

    def __init__(self, budget, hit=bench.PREFIX):
        self.budget = budget
        self.hit = hit
        self.engine_core = NS(engine_core=NS(scheduler=self))
        self.waiting = {}
        self.outputs = []

    def add_request(self, name, prompt, params):
        tokens = prompt["prompt_token_ids"]
        if name == "prime":
            self.prefix = tokens
        elif tokens[: bench.PREFIX] != self.prefix or len(tokens) != bench.CONTEXT:
            raise AssertionError("bad prompt")
        self.waiting[name] = 0

    def has_unfinished_requests(self):
        return bool(self.waiting or self.outputs)

    def schedule(self):
        new, counts = [], {}
        left = self.budget
        while left and self.waiting:
            key = next(iter(self.waiting))
            done = self.waiting[key]
            if not done:
                new.append(NS(req_id=key, num_computed_tokens=bench.PREFIX))
            counts[key] = min(bench.SUFFIX - done, left)
            left -= counts[key]
            self.waiting[key] += counts[key]
            if self.waiting[key] == bench.SUFFIX:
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
        prefix, remaining = inputs(248)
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
            self.assertEqual(bench.load_reference(path), {8192: 32000})
            row["non_cached_tokens"] = 8192
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(RuntimeError, "non_cached_tokens"):
                bench.load_reference(path)


if __name__ == "__main__":
    unittest.main()
