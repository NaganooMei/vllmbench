# Chitu `infer950` Decode Benchmark (Ascend 950DT · DeepSeek-V4.1-Flash)

Scripts to launch and benchmark Qingcheng.AI's standalone 950DT low-latency image (`infer950-20261211-156d0c111-cann9.2.2-aarch64.sif`, from `thu-pacman/chitu` `docs/zh/LOW_LATENCY_INFER_ON_950.md`) over its OpenAI-compatible HTTP SSE endpoint, with zero third-party Python dependencies.

## 1. Launch Server

First check all CLI flags supported by the image:

```bash
apptainer run --cleanenv --contain ./infer950-20261211-156d0c111-cann9.2.2-aarch64.sif --help
```

Start the server (with optional `--request-log` and `--synthetic-acceptance-rate` for fixed-acceptance decode sweeps):

```bash
# Real-acceptance mode (for official smoke test)
SIF=/path/to/infer950-20261211-156d0c111-cann9.2.2-aarch64.sif \
MODEL_DIR=/models/DeepSeek-V4.1-Flash \
RESULTS_DIR=/home/vllmwork85/logs/chitu-server \
bash chitu_infer950/start_server.sh

# Fixed-acceptance mode (for throughput sweep aligned with DeepInfer/vLLM)
SIF=/path/to/infer950-20261211-156d0c111-cann9.2.2-aarch64.sif \
MODEL_DIR=/models/DeepSeek-V4.1-Flash \
SYNTHETIC_ACCEPTANCE_RATE=0.75 \
RESULTS_DIR=/home/vllmwork85/logs/chitu-server-syn75 \
bash chitu_infer950/start_server.sh
```

## 2. Official BS=1 Low-Latency Smoke

Reproduces the 4 prompts from `LOW_LATENCY_INFER_ON_950.md`:

```bash
python3 chitu_infer950/bench_decode.py \
  --mode official-smoke \
  --base-url http://127.0.0.1:8000 \
  --max-tokens 2048 \
  --disable-thinking \
  --output-dir results/chitu-official-smoke
```

## 3. Aligned Multi-Concurrency Decode Sweep

> **Concurrency mapping vs DP8/EP8**: `infer950` serves all 8 NPUs behind one endpoint, so `--concurrency C` is the **total 8-NPU concurrency** (`C/8` per NPU). For example, `C=64` on `infer950` corresponds to `BS=8` per DP rank on DP8/EP8 (`8 × 8 = 64`).

Short-context probe first (fast check of max supported concurrency):

```bash
python3 chitu_infer950/bench_decode.py \
  --mode decode-sweep \
  --base-url http://127.0.0.1:8000 \
  --context-length 2048 --prefix-tokens 1024 \
  --max-tokens 512 \
  --concurrency 1 4 8 16 32 64 128 \
  --prime-prefix --disable-thinking \
  --output-dir results/chitu-decode-2k
```

128K context sweep aligned with DeepInfer / vLLM-Ascend (`126,976` shared prefix + `4,096` distinct suffix):

```bash
python3 chitu_infer950/bench_decode.py \
  --mode decode-sweep \
  --base-url http://127.0.0.1:8000 \
  --context-length 131072 --prefix-tokens 126976 \
  --max-tokens 768 \
  --concurrency 1 8 16 32 64 128 \
  --prime-prefix --disable-thinking \
  --output-dir results/chitu-decode-128k
```

## 4. Metric Semantics

- **`steady_overlap_valid`**: `True` when all `C` requests finish prefill before the earliest request finishes decode (`max(t_first_token) < min(t_last_token)`).
- **`steady_per_user_tok_s` / `steady_per_npu_tok_s`**: Output throughput measured strictly inside the all-requests-active overlap window (after skipping `--warmup-frac`, default 15%), removing prefill queuing and finish tail bias.
- Outputs are written incrementally to `results.jsonl` and `summary.csv`.
