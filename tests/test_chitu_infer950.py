"""Unit tests for chitu_infer950/bench_decode.py using a local mock SSE server."""

from __future__ import annotations

import csv
import http.server
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "chitu_infer950"))

import bench_decode as bd  # noqa: E402


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    # Configured per test class/instance via server attributes.
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "DeepSeek-V4.1-Flash"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        content = payload["messages"][0]["content"]
        # Deterministic synthetic token count: 12 overhead + word count.
        prompt_tokens = 12 + len(content.split())
        max_tokens = int(payload.get("max_tokens", 16))
        stream = bool(payload.get("stream", False))

        if not stream:
            body = json.dumps(
                {
                    "id": "cmpl-probe",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1, "total_tokens": prompt_tokens + 1},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        # Emit tokens in MTP-like chunks of 2 tokens every 15ms (~133 tok/s per request).
        chunk_size = 2
        n_chunks = max(1, max_tokens // chunk_size)
        for i in range(n_chunks):
            time.sleep(0.015)
            chunk = {
                "id": "chatcmpl-mock",
                "choices": [{"index": 0, "delta": {"content": "ab"}, "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()

        final_chunk = {
            "id": "chatcmpl-mock",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": n_chunks * chunk_size,
                "total_tokens": prompt_tokens + n_chunks * chunk_size,
            },
        }
        self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestChituInfer950Bench(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_dry_run_decode_sweep(self) -> None:
        rc = bd.main(
            [
                "--mode", "decode-sweep",
                "--concurrency", "1", "8", "64",
                "--context-length", "131072",
                "--prefix-tokens", "126976",
                "--dry-run",
            ]
        )
        self.assertEqual(rc, 0)

    def test_calibration_and_prompt_synthesis(self) -> None:
        overhead, tpu = bd.calibrate_prompt_units(self.base_url, "DeepSeek-V4.1-Flash")
        self.assertEqual(overhead, 12)
        self.assertAlmostEqual(tpu, 1.0, places=3)

        prefix, prompts = bd.synthesize_prompts(
            prefix_tokens=200,
            suffix_tokens=50,
            count=3,
            chat_overhead_tokens=overhead,
            tokens_per_unit=tpu,
            seed=7,
        )
        self.assertEqual(len(prompts), 3)
        self.assertTrue(all(p.startswith(prefix) for p in prompts))
        # Distinct suffixes across requests.
        suffixes = [p[len(prefix):] for p in prompts]
        self.assertEqual(len(set(suffixes)), 3)

    def test_end_to_end_decode_sweep_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            rc = bd.main(
                [
                    "--mode", "decode-sweep",
                    "--base-url", self.base_url,
                    "--model", "auto",
                    "--context-length", "128",
                    "--prefix-tokens", "96",
                    "--max-tokens", "24",
                    "--concurrency", "1", "4",
                    "--num-npus", "8",
                    "--prime-prefix",
                    "--disable-thinking",
                    "--output-dir", str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)

            jsonl_lines = (out_dir / "results.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(jsonl_lines), 2)
            rows = [json.loads(line) for line in jsonl_lines]
            self.assertEqual([r["concurrency"] for r in rows], [1, 4])
            for r in rows:
                self.assertEqual(r["failed_requests"], 0)
                self.assertEqual(r["completion_tokens_mean"], 24.0)
                self.assertTrue(r["steady_overlap_valid"])
                self.assertGreater(r["steady_per_user_tok_s"], 20.0)
                self.assertAlmostEqual(
                    r["steady_per_npu_tok_s"],
                    r["steady_total_output_tok_s"] / 8.0,
                    places=1,
                )

            with (out_dir / "summary.csv").open("r", encoding="utf-8") as fh:
                csv_rows = list(csv.DictReader(fh))
            self.assertEqual(len(csv_rows), 2)
            self.assertEqual(csv_rows[1]["concurrency"], "4")
            self.assertEqual(csv_rows[1]["concurrency_per_npu"], "0.5")

    def test_non_overlapping_window_flagged(self) -> None:
        r1 = bd.RequestResult(
            request_index=0, ok=True, t_submit=0.0, t_first_token=1.0, t_last_token=2.0,
            prompt_tokens=100, completion_tokens=20, chunk_events=[(1.0, 2.0), (2.0, 18.0)],
        )
        r2 = bd.RequestResult(
            request_index=1, ok=True, t_submit=0.0, t_first_token=2.5, t_last_token=3.5,
            prompt_tokens=100, completion_tokens=20, chunk_events=[(2.5, 2.0), (3.5, 18.0)],
        )
        rec = bd.summarize_batch(
            mode="decode-sweep",
            tag="no_overlap",
            concurrency=2,
            num_npus=8,
            max_tokens=20,
            context_length_target=100,
            prefix_tokens_target=80,
            suffix_tokens_target=20,
            results=[r1, r2],
            wall_start=0.0,
            wall_end=3.5,
        )
        self.assertFalse(rec["steady_overlap_valid"])
        self.assertGreater(rec["req_decode_per_user_tok_s_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
