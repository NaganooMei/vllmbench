#!/usr/bin/env python3
"""Decode benchmark harness for Chitu / Qingcheng.AI infer950 on Ascend 950DT.

Supports two modes over the OpenAI-compatible HTTP SSE endpoint:
1. ``official-smoke``: Reproduces the 4 official BS=1 prompts from
   thu-pacman/chitu docs/zh/LOW_LATENCY_INFER_ON_950.md.
2. ``decode-sweep``: Aligns with the DeepInfer / vLLM-Ascend 128K decode sweep
   methodology using shared-prefix + distinct-suffix concurrent requests and a
   strict all-requests-active steady-state overlap decode window.

Uses only the Python standard library so it runs in any container/host env.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import http.client
import json
import math
import os
import socket
import statistics
import sys
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

OFFICIAL_SMOKE_PROMPTS: list[tuple[str, str]] = [
    (
        "classics_prose",
        "请完整背诵《滕王阁序》《出师表》《岳阳楼记》《兰亭集序》全文，每篇标明标题和作者。",
    ),
    (
        "tang_poetry",
        "请完整默写《长恨歌》《琵琶行》《将进酒》《蜀道难》全文，并每篇附一句话简介。",
    ),
    (
        "algo_templates",
        "请用 Python 写出最经典的 10 个数据结构与算法模板（快速排序、归并排序、堆排序、二分查找、BFS、DFS、Dijkstra、并查集、前缀和、线段树），附带简明中文注释。",
    ),
    (
        "cli_tables",
        "请用 Markdown 表格整理程序员最常用的 Linux 命令、Git 命令和 Docker 命令，每类 25 条，包含命令、作用和示例。",
    ),
]

DEFAULT_CONCURRENCIES = [1, 8, 16, 32, 64, 128, 256]

CSV_FIELDS = [
    "mode",
    "tag",
    "context_length_target",
    "prefix_tokens_target",
    "suffix_tokens_target",
    "concurrency",
    "concurrency_per_npu",
    "num_npus",
    "max_tokens",
    "ok_requests",
    "failed_requests",
    "prompt_tokens_mean",
    "completion_tokens_mean",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_max_ms",
    "steady_overlap_valid",
    "steady_window_s",
    "steady_tokens_total",
    "steady_per_user_tok_s",
    "steady_tpot_ms",
    "steady_total_output_tok_s",
    "steady_per_npu_tok_s",
    "req_decode_per_user_tok_s_mean",
    "req_decode_per_npu_tok_s_est",
    "e2e_wall_s",
    "e2e_per_npu_tok_s",
]


@dataclass
class RequestResult:
    request_index: int
    ok: bool
    error: str = ""
    t_submit: float = 0.0
    t_first_token: float = 0.0
    t_last_token: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    # List of (timestamp_perf_counter, weight) for every emitted SSE content chunk.
    chunk_events: list[tuple[float, float]] = field(default_factory=list)

    @property
    def ttft_ms(self) -> float:
        return (self.t_first_token - self.t_submit) * 1000.0 if self.t_first_token > 0 else 0.0

    @property
    def decode_s(self) -> float:
        return max(0.0, self.t_last_token - self.t_first_token)

    @property
    def decode_tok_s(self) -> float:
        # First token is counted in TTFT; remaining (N - 1) tokens span decode_s.
        if self.completion_tokens <= 1 or self.decode_s <= 0:
            return 0.0
        return (self.completion_tokens - 1) / self.decode_s


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _make_connection(parsed: urllib.parse.ParseResult, timeout: float) -> http.client.HTTPConnection:
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if parsed.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.connect()
    if conn.sock is not None:
        try:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
    return conn


def _endpoint_path(parsed: urllib.parse.ParseResult, suffix: str) -> str:
    base = parsed.path.rstrip("/")
    if not suffix.startswith("/"):
        suffix = "/" + suffix
    return f"{base}{suffix}"


def _extract_delta_text(choice: dict[str, Any]) -> str:
    delta = choice.get("delta") or {}
    parts: list[str] = []
    for key in ("content", "reasoning_content", "reasoning"):
        val = delta.get(key)
        if isinstance(val, str) and val:
            parts.append(val)
    return "".join(parts)


def http_json_get(base_url: str, path: str, api_key: str = "", timeout: float = 30.0) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    conn = _make_connection(parsed, timeout=timeout)
    try:
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        conn.request("GET", _endpoint_path(parsed, path), headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"GET {path} failed ({resp.status}): {body[:400]}")
        return json.loads(body) if body.strip() else {}
    finally:
        conn.close()


def detect_model_name(base_url: str, api_key: str = "", timeout: float = 30.0) -> str:
    data = http_json_get(base_url, "/v1/models", api_key=api_key, timeout=timeout)
    models = data.get("data") or []
    if models and isinstance(models[0], dict) and models[0].get("id"):
        return str(models[0]["id"])
    raise RuntimeError(f"Unable to auto-detect model id from /v1/models response: {data}")


def send_probe_non_stream(
    base_url: str,
    model: str,
    prompt_text: str,
    max_tokens: int = 1,
    api_key: str = "",
    extra_body: dict[str, Any] | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if extra_body:
        payload.update(extra_body)
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn = _make_connection(parsed, timeout=timeout)
    try:
        conn.request("POST", _endpoint_path(parsed, "/v1/chat/completions"), body=raw, headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"POST /v1/chat/completions failed ({resp.status}): {body[:500]}")
        return json.loads(body)
    finally:
        conn.close()


def stream_chat_request(
    request_index: int,
    base_url: str,
    model: str,
    prompt_text: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    api_key: str = "",
    extra_body: dict[str, Any] | None = None,
    timeout: float = 1800.0,
) -> RequestResult:
    parsed = urllib.parse.urlparse(base_url)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    res = RequestResult(request_index=request_index, ok=False)
    conn: http.client.HTTPConnection | None = None
    try:
        conn = _make_connection(parsed, timeout=timeout)
        res.t_submit = time.perf_counter()
        conn.request("POST", _endpoint_path(parsed, "/v1/chat/completions"), body=raw, headers=headers)
        resp = conn.getresponse()
        if resp.status >= 400:
            err_body = resp.read().decode("utf-8", errors="replace")
            res.error = f"HTTP {resp.status}: {err_body[:400]}"
            return res

        chunk_count = 0
        while True:
            line_bytes = resp.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            now = time.perf_counter()
            usage = evt.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    res.prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    res.completion_tokens = int(usage["completion_tokens"])

            choices = evt.get("choices") or []
            if choices and isinstance(choices[0], dict):
                choice0 = choices[0]
                if choice0.get("finish_reason"):
                    res.finish_reason = str(choice0["finish_reason"])
                text = _extract_delta_text(choice0)
                if text:
                    chunk_count += 1
                    if res.t_first_token == 0.0:
                        res.t_first_token = now
                    res.t_last_token = now
                    res.chunk_events.append((now, float(max(1, len(text)))))

        if res.completion_tokens == 0 and chunk_count > 0:
            res.completion_tokens = chunk_count
        if res.t_first_token == 0.0:
            res.error = "No output tokens received"
            return res
        res.ok = True
        return res
    except Exception as exc:  # noqa: BLE001
        res.error = f"{type(exc).__name__}: {exc}"
        return res
    finally:
        if conn is not None:
            conn.close()


def build_unit_sequence(num_units: int, seed_offset: int = 0) -> str:
    """Build deterministic low-repetition text units so token count scales cleanly."""
    # Each unit is a short ASCII word (" w0001") that typically maps to 2-3 tokens
    # without collapsing across BPE merges when repeated with varying indices.
    vocab = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
        "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
        "yankee", "zulu", "amber", "bronze", "cobalt", "copper", "emerald", "granite",
    ]
    n_vocab = len(vocab)
    parts = [vocab[(i * 7 + seed_offset) % n_vocab] for i in range(num_units)]
    return " ".join(parts)


def calibrate_prompt_units(
    base_url: str,
    model: str,
    api_key: str = "",
    extra_body: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, float]:
    """Probe the server with 2 short prompts to get (chat_overhead_tokens, tokens_per_unit)."""
    p1 = build_unit_sequence(32, seed_offset=0)
    p2 = build_unit_sequence(288, seed_offset=0)
    r1 = send_probe_non_stream(base_url, model, p1, max_tokens=1, api_key=api_key, extra_body=extra_body, timeout=timeout)
    r2 = send_probe_non_stream(base_url, model, p2, max_tokens=1, api_key=api_key, extra_body=extra_body, timeout=timeout)
    t1 = int((r1.get("usage") or {}).get("prompt_tokens") or 0)
    t2 = int((r2.get("usage") or {}).get("prompt_tokens") or 0)
    if t1 <= 0 or t2 <= t1:
        # Fallback heuristic (~1.05 tokens per single common English word)
        return 12, 1.05
    tpu = (t2 - t1) / float(288 - 32)
    overhead = max(0, int(round(t1 - 32 * tpu)))
    return overhead, tpu


def synthesize_prompts(
    prefix_tokens: int,
    suffix_tokens: int,
    count: int,
    chat_overhead_tokens: int,
    tokens_per_unit: float,
    seed: int = 0,
) -> tuple[str, list[str]]:
    """Build one shared prefix and `count` requests with distinct first suffix tokens."""
    eff_prefix_toks = max(0, prefix_tokens - chat_overhead_tokens) if prefix_tokens > 0 else 0
    prefix_units = max(0, int(round(eff_prefix_toks / tokens_per_unit)))
    suffix_units = max(1, int(round(max(1, suffix_tokens) / tokens_per_unit)))

    shared_prefix = build_unit_sequence(prefix_units, seed_offset=seed * 13 + 3) if prefix_units > 0 else ""
    prompts: list[str] = []
    for idx in range(count):
        # Distinct marker at the start of every suffix prevents cross-request prefix cache hits
        # past the shared prefix boundary, matching offline_prefill/bench.py semantics.
        unique_header = f"req_{seed}_{idx:04d}:"
        suffix_body = build_unit_sequence(max(1, suffix_units - 4), seed_offset=seed * 97 + idx * 17 + 11)
        if shared_prefix:
            prompts.append(f"{shared_prefix}\n{unique_header} {suffix_body}")
        else:
            prompts.append(f"{unique_header} {suffix_body}")
    return shared_prefix, prompts


def _tokens_in_window(res: RequestResult, win_start: float, win_end: float) -> float:
    """Estimate output tokens emitted by `res` inside [win_start, win_end].

    Uses per-chunk timestamp events scaled so total decode tokens (completion_tokens - 1)
    across chunks after the first token are conserved exactly.
    """
    if not res.ok or win_end <= win_start:
        return 0.0
    decode_tokens = max(0, res.completion_tokens - 1)
    if decode_tokens == 0:
        return 0.0

    # Events after the first chunk represent decode progress.
    decode_events = res.chunk_events[1:]
    if not decode_events:
        if res.t_last_token <= res.t_first_token:
            return 0.0
        ov = max(0.0, min(res.t_last_token, win_end) - max(res.t_first_token, win_start))
        return decode_tokens * (ov / (res.t_last_token - res.t_first_token))

    total_weight = sum(w for _, w in decode_events)
    if total_weight <= 0:
        return 0.0
    in_win_weight = sum(w for ts, w in decode_events if win_start <= ts <= win_end)
    return decode_tokens * (in_win_weight / total_weight)


def summarize_batch(
    *,
    mode: str,
    tag: str,
    concurrency: int,
    num_npus: int,
    max_tokens: int,
    context_length_target: int,
    prefix_tokens_target: int,
    suffix_tokens_target: int,
    results: list[RequestResult],
    wall_start: float,
    wall_end: float,
    warmup_frac: float = 0.15,
) -> dict[str, Any]:
    ok_res = [r for r in results if r.ok]
    fail_res = [r for r in results if not r.ok]

    ttfts = [r.ttft_ms for r in ok_res]
    prompt_toks = [r.prompt_tokens for r in ok_res if r.prompt_tokens > 0]
    comp_toks = [r.completion_tokens for r in ok_res]
    req_decode_rates = [r.decode_tok_s for r in ok_res if r.decode_tok_s > 0]

    # Strict all-requests-active overlap window:
    # starts after the slowest request emits its first token (all C requests are decoding),
    # ends before the fastest request emits its last token (concurrency still == C).
    steady_overlap_valid = False
    steady_window_s = 0.0
    steady_tokens_total = 0.0
    steady_per_user_tok_s = 0.0
    steady_tpot_ms = 0.0
    steady_total_output_tok_s = 0.0
    steady_per_npu_tok_s = 0.0

    if len(ok_res) == concurrency and concurrency > 0:
        t_all_decoding = max(r.t_first_token for r in ok_res)
        t_first_done = min(r.t_last_token for r in ok_res)
        raw_overlap = t_first_done - t_all_decoding
        if raw_overlap > 0.05:
            win_start = t_all_decoding + raw_overlap * max(0.0, min(0.5, warmup_frac))
            win_end = t_first_done
            if win_end > win_start:
                tok_sum = sum(_tokens_in_window(r, win_start, win_end) for r in ok_res)
                if tok_sum > 0:
                    steady_overlap_valid = True
                    steady_window_s = win_end - win_start
                    steady_tokens_total = tok_sum
                    steady_total_output_tok_s = tok_sum / steady_window_s
                    steady_per_user_tok_s = steady_total_output_tok_s / concurrency
                    steady_tpot_ms = 1000.0 / steady_per_user_tok_s if steady_per_user_tok_s > 0 else 0.0
                    steady_per_npu_tok_s = steady_total_output_tok_s / max(1, num_npus)

    req_decode_mean = statistics.mean(req_decode_rates) if req_decode_rates else 0.0
    req_decode_per_npu_est = (req_decode_mean * len(ok_res)) / max(1, num_npus)
    e2e_wall_s = max(1e-9, wall_end - wall_start)
    e2e_per_npu_tok_s = (sum(comp_toks) / e2e_wall_s) / max(1, num_npus)

    return {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "mode": mode,
        "tag": tag,
        "context_length_target": context_length_target,
        "prefix_tokens_target": prefix_tokens_target,
        "suffix_tokens_target": suffix_tokens_target,
        "concurrency": concurrency,
        "concurrency_per_npu": round(concurrency / max(1, num_npus), 4),
        "num_npus": num_npus,
        "max_tokens": max_tokens,
        "ok_requests": len(ok_res),
        "failed_requests": len(fail_res),
        "errors": [r.error for r in fail_res[:5]],
        "prompt_tokens_mean": round(statistics.mean(prompt_toks), 1) if prompt_toks else 0.0,
        "completion_tokens_mean": round(statistics.mean(comp_toks), 1) if comp_toks else 0.0,
        "ttft_p50_ms": round(percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(percentile(ttfts, 95), 2),
        "ttft_max_ms": round(max(ttfts), 2) if ttfts else 0.0,
        "steady_overlap_valid": steady_overlap_valid,
        "steady_window_s": round(steady_window_s, 4),
        "steady_tokens_total": round(steady_tokens_total, 1),
        "steady_per_user_tok_s": round(steady_per_user_tok_s, 2),
        "steady_tpot_ms": round(steady_tpot_ms, 3),
        "steady_total_output_tok_s": round(steady_total_output_tok_s, 2),
        "steady_per_npu_tok_s": round(steady_per_npu_tok_s, 2),
        "req_decode_per_user_tok_s_mean": round(req_decode_mean, 2),
        "req_decode_per_npu_tok_s_est": round(req_decode_per_npu_est, 2),
        "e2e_wall_s": round(e2e_wall_s, 4),
        "e2e_per_npu_tok_s": round(e2e_per_npu_tok_s, 2),
    }


def run_concurrent_batch(
    *,
    prompts: list[str],
    base_url: str,
    model: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    api_key: str,
    extra_body: dict[str, Any] | None,
    timeout: float,
) -> tuple[list[RequestResult], float, float]:
    wall_start = time.perf_counter()
    results: list[RequestResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futs = [
            pool.submit(
                stream_chat_request,
                idx,
                base_url,
                model,
                prompt,
                max_tokens,
                temperature,
                top_p,
                api_key,
                extra_body,
                timeout,
            )
            for idx, prompt in enumerate(prompts)
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wall_end = time.perf_counter()
    results.sort(key=lambda r: r.request_index)
    return results, wall_start, wall_end


def write_outputs(output_dir: Path, records: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "results.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Rebuild summary.csv from the full results.jsonl so incremental runs stay consistent.
    all_records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                all_records.append(json.loads(line))
    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for rec in all_records:
            writer.writerow(rec)


def print_summary_table(records: list[dict[str, Any]]) -> None:
    header = (
        f"{'Tag':<18} {'C(total)':>8} {'C/NPU':>6} {'InTok':>7} {'OutTok':>6} "
        f"{'TTFTp50':>8} {'Steady?':>7} {'User tok/s':>10} {'TPOTms':>7} {'NPU tok/s':>10}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in records:
        user_spd = r["steady_per_user_tok_s"] if r["steady_overlap_valid"] else r["req_decode_per_user_tok_s_mean"]
        tpot = r["steady_tpot_ms"] if r["steady_overlap_valid"] else (1000.0 / user_spd if user_spd > 0 else 0.0)
        npu_spd = r["steady_per_npu_tok_s"] if r["steady_overlap_valid"] else r["req_decode_per_npu_tok_s_est"]
        print(
            f"{str(r['tag'])[:18]:<18} {r['concurrency']:>8d} {r['concurrency_per_npu']:>6.2f} "
            f"{r['prompt_tokens_mean']:>7.0f} {r['completion_tokens_mean']:>6.0f} "
            f"{r['ttft_p50_ms']:>7.1f}m {('yes' if r['steady_overlap_valid'] else 'no*'):>7} "
            f"{user_spd:>10.2f} {tpot:>7.2f} {npu_spd:>10.1f}"
        )
    if any(not r["steady_overlap_valid"] for r in records):
        print("* steady_overlap_valid=no: fallback shown from per-request decode rate; raise --max-tokens for clean overlap.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Chitu infer950 decode performance over OpenAI HTTP SSE.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Server base URL")
    parser.add_argument("--model", default="auto", help="Model id or 'auto' to query /v1/models")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="Optional Bearer token")
    parser.add_argument(
        "--mode",
        choices=("official-smoke", "decode-sweep"),
        default="decode-sweep",
        help="Benchmark mode",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        default=DEFAULT_CONCURRENCIES,
        help="Total concurrent requests sent to the 8-NPU server (e.g. 1 8 16 32 64 128 256)",
    )
    parser.add_argument("--num-npus", type=int, default=8, help="NPUs backing this server endpoint (for per-NPU metric)")
    parser.add_argument(
        "--context-length",
        type=int,
        default=131072,
        help="Total target prompt tokens in decode-sweep (default 131072 = 128K, aligned with DeepInfer/vLLM)",
    )
    parser.add_argument(
        "--prefix-tokens",
        type=int,
        default=126976,
        help="Shared prefix token count in decode-sweep (default 126976 = 124K; set 0 for no shared prefix)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Max output tokens per request (default 512; use >=768 for 128K high-concurrency overlap)",
    )
    parser.add_argument("--prime-prefix", action="store_true", help="Send 1 warm prefix request (max_tokens=1) before sweep")
    parser.add_argument("--warmup-frac", type=float, default=0.15, help="Fraction of overlap window skipped as decode warmup")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (official smoke uses 1.0)")
    parser.add_argument("--top-p", type=float, default=1.0, help="Sampling top_p (official smoke uses 1.0)")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Pass chat_template_kwargs={thinking: false} (matches official CoT-disabled setup)",
    )
    parser.add_argument(
        "--extra-body-json",
        default="",
        help="Additional JSON object merged into every request payload",
    )
    parser.add_argument("--timeout", type=float, default=1800.0, help="Per-request HTTP timeout in seconds")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic prompt generation seed")
    parser.add_argument("--output-dir", default="results/chitu-infer950", help="Directory for results.jsonl & summary.csv")
    parser.add_argument("--dry-run", action="store_true", help="Print planned run matrix without calling the server")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    extra_body: dict[str, Any] = {}
    if args.disable_thinking:
        extra_body["chat_template_kwargs"] = {"thinking": False}
    if args.extra_body_json:
        parsed_extra = json.loads(args.extra_body_json)
        if not isinstance(parsed_extra, dict):
            raise ValueError("--extra-body-json must be a JSON object")
        extra_body.update(parsed_extra)

    suffix_tokens = max(1, args.context_length - args.prefix_tokens) if args.mode == "decode-sweep" else 0
    if args.prefix_tokens >= args.context_length and args.mode == "decode-sweep":
        raise ValueError(f"--prefix-tokens ({args.prefix_tokens}) must be < --context-length ({args.context_length})")

    if args.dry_run:
        plan = {
            "mode": args.mode,
            "base_url": args.base_url,
            "model": args.model,
            "num_npus": args.num_npus,
            "max_tokens": args.max_tokens,
            "extra_body": extra_body,
            "output_dir": args.output_dir,
        }
        if args.mode == "official-smoke":
            plan["prompts"] = [name for name, _ in OFFICIAL_SMOKE_PROMPTS]
        else:
            plan["context_length"] = args.context_length
            plan["prefix_tokens"] = args.prefix_tokens
            plan["suffix_tokens"] = suffix_tokens
            plan["concurrency"] = args.concurrency
            plan["concurrency_per_npu"] = [round(c / args.num_npus, 4) for c in args.concurrency]
            plan["prime_prefix"] = args.prime_prefix
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    model = args.model
    if model == "auto":
        model = detect_model_name(args.base_url, api_key=args.api_key, timeout=min(30.0, args.timeout))
        print(f"Auto-detected model: {model}", flush=True)

    records: list[dict[str, Any]] = []
    out_dir = Path(args.output_dir)

    if args.mode == "official-smoke":
        for name, prompt_text in OFFICIAL_SMOKE_PROMPTS:
            print(f"[official-smoke] Running {name} (BS=1, max_tokens={args.max_tokens})...", flush=True)
            res_list, t0, t1 = run_concurrent_batch(
                prompts=[prompt_text],
                base_url=args.base_url,
                model=model,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                api_key=args.api_key,
                extra_body=extra_body or None,
                timeout=args.timeout,
            )
            rec = summarize_batch(
                mode="official-smoke",
                tag=name,
                concurrency=1,
                num_npus=args.num_npus,
                max_tokens=args.max_tokens,
                context_length_target=0,
                prefix_tokens_target=0,
                suffix_tokens_target=0,
                results=res_list,
                wall_start=t0,
                wall_end=t1,
                warmup_frac=args.warmup_frac,
            )
            records.append(rec)
            write_outputs(out_dir, [rec])
            print(
                f"  -> ok={rec['ok_requests']} out={rec['completion_tokens_mean']:.0f} "
                f"ttft={rec['ttft_p50_ms']:.1f}ms steady_user={rec['steady_per_user_tok_s']:.1f} tok/s "
                f"req_decode={rec['req_decode_per_user_tok_s_mean']:.1f} tok/s",
                flush=True,
            )
    else:
        print("Calibrating prompt tokens/unit against server...", flush=True)
        overhead, tpu = calibrate_prompt_units(
            args.base_url, model, api_key=args.api_key, extra_body=extra_body or None, timeout=min(180.0, args.timeout)
        )
        print(f"Calibration: chat_overhead≈{overhead} tok, tokens_per_unit≈{tpu:.3f}", flush=True)

        if args.prime_prefix and args.prefix_tokens > 0:
            prime_prefix, _ = synthesize_prompts(
                args.prefix_tokens, 16, 1, overhead, tpu, seed=args.seed
            )
            print(f"Priming shared prefix (~{args.prefix_tokens} tok)...", flush=True)
            t_p0 = time.perf_counter()
            prime_resp = send_probe_non_stream(
                args.base_url,
                model,
                prime_prefix,
                max_tokens=1,
                api_key=args.api_key,
                extra_body=extra_body or None,
                timeout=args.timeout,
            )
            primed_toks = (prime_resp.get("usage") or {}).get("prompt_tokens")
            print(
                f"Priming done in {time.perf_counter() - t_p0:.2f}s (server prompt_tokens={primed_toks})",
                flush=True,
            )

        for conc in args.concurrency:
            print(
                f"[decode-sweep] Running C={conc} (C/NPU={conc / args.num_npus:.2f}, "
                f"ctx={args.context_length}, prefix={args.prefix_tokens}, max_tokens={args.max_tokens})...",
                flush=True,
            )
            _, prompts = synthesize_prompts(
                args.prefix_tokens, suffix_tokens, conc, overhead, tpu, seed=args.seed
            )
            res_list, t0, t1 = run_concurrent_batch(
                prompts=prompts,
                base_url=args.base_url,
                model=model,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                api_key=args.api_key,
                extra_body=extra_body or None,
                timeout=args.timeout,
            )
            rec = summarize_batch(
                mode="decode-sweep",
                tag=f"ctx{args.context_length}_c{conc}",
                concurrency=conc,
                num_npus=args.num_npus,
                max_tokens=args.max_tokens,
                context_length_target=args.context_length,
                prefix_tokens_target=args.prefix_tokens,
                suffix_tokens_target=suffix_tokens,
                results=res_list,
                wall_start=t0,
                wall_end=t1,
                warmup_frac=args.warmup_frac,
            )
            records.append(rec)
            write_outputs(out_dir, [rec])
            print(
                f"  -> ok={rec['ok_requests']}/{conc} in={rec['prompt_tokens_mean']:.0f} "
                f"out={rec['completion_tokens_mean']:.0f} ttft_p50={rec['ttft_p50_ms']:.1f}ms "
                f"steady={rec['steady_overlap_valid']} user={rec['steady_per_user_tok_s']:.1f} "
                f"npu={rec['steady_per_npu_tok_s']:.1f} tok/s",
                flush=True,
            )

    print_summary_table(records)
    print(f"\nSaved JSONL & CSV to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
