#!/usr/bin/env bash
set -euo pipefail

# Helper launcher for Chitu / Qingcheng.AI infer950 Apptainer image on Ascend 950DT.
# Reference: https://github.com/thu-pacman/chitu/blob/public-main/docs/zh/LOW_LATENCY_INFER_ON_950.md

SIF="${SIF:-./infer950-20261211-156d0c111-cann9.2.2-aarch64.sif}"
MODEL_DIR="${MODEL_DIR:-/models/DeepSeek-V4.1-Flash}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
RESULTS_DIR="${RESULTS_DIR:-}"
ENABLE_MTP="${ENABLE_MTP:-1}"
SYNTHETIC_ACCEPTANCE_RATE="${SYNTHETIC_ACCEPTANCE_RATE:-}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-}"
EXTRA_ARGS=("$@")

if ! command -v apptainer >/dev/null 2>&1; then
  echo "ERROR: apptainer not found in PATH. Install apptainer (tested 1.5.4) first." >&2
  exit 1
fi
if [ ! -f "$SIF" ]; then
  echo "ERROR: SIF image not found: $SIF" >&2
  exit 1
fi
if [ ! -d "$MODEL_DIR" ]; then
  echo "ERROR: MODEL_DIR not found: $MODEL_DIR" >&2
  exit 1
fi

echo "=== Host preflight ==="
uname -m
apptainer --version
head -n 5 /usr/local/Ascend/driver/version.info 2>/dev/null || true

BINDS=()
for p in \
  /dev/davinci[0-9]* /dev/davinci_manager /dev/hisi_hdc /dev/hisi_soc_cache_mgmt \
  /dev/ubcore /dev/uburma /dev/ubagg /dev/ummu /dev/infiniband \
  /usr/local/Ascend/driver /usr/local/dcmi /usr/local/bin/npu-smi \
  /etc/ascend_install.info /etc/hdcBasic.cfg /etc/hccn.conf \
  /etc/hccl_rootinfo.json /etc/cloud/topo /etc/libibverbs.d /usr/lib64/libibverbs
do
  [ -e "$p" ] && BINDS+=(--bind "$p:$p")
done

for lib in \
  liburma.so.0 liburma_common.so.0 urma libummu.so.1 \
  libnl-3.so.200 libnl-genl-3.so.200 libnl-route-3.so.200 \
  libibverbs.so.1 libhrn5-rdmav34.so libibv_extend.so libibv_extend.so.4
do
  for d in /usr/lib64 /usr/lib/aarch64-linux-gnu; do
    if [ -e "$d/$lib" ]; then
      BINDS+=(--bind "$d/$lib:/opt/host-libs/$lib")
      break
    fi
  done
done

SERVE_ARGS=(
  --checkpoint /models/DeepSeek-V4.1-Flash
  --host "$HOST"
  --port "$PORT"
)
if [ "$ENABLE_MTP" = "1" ]; then
  SERVE_ARGS+=(--enable-mtp)
fi
if [ -n "$SYNTHETIC_ACCEPTANCE_RATE" ]; then
  SERVE_ARGS+=(--synthetic-acceptance-rate "$SYNTHETIC_ACCEPTANCE_RATE")
fi
if [ -n "$MAX_SEQ_LEN" ]; then
  SERVE_ARGS+=(--max-seq-len "$MAX_SEQ_LEN")
fi
if [ -n "$RESULTS_DIR" ]; then
  mkdir -p "$RESULTS_DIR"
  BINDS+=(--bind "$RESULTS_DIR:/results")
  SERVE_ARGS+=(--request-log /results/requests.jsonl)
fi
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
  SERVE_ARGS+=("${EXTRA_ARGS[@]}")
fi

echo "Launching infer950 on ${HOST}:${PORT} (SIF=${SIF}, MODEL_DIR=${MODEL_DIR})"
exec apptainer --quiet run --cleanenv --contain --pwd /tmp \
  "${BINDS[@]}" \
  --scratch /var/log/hiudma3 \
  --scratch /var/log/hiroce5 \
  --bind /tmp:/tmp \
  --bind "${MODEL_DIR}:/models/DeepSeek-V4.1-Flash:ro" \
  "$SIF" \
  "${SERVE_ARGS[@]}"
