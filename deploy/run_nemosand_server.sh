#!/usr/bin/env bash
# Portable launcher for NemoSand (patched llama-server with NEMOSAND_ENGRAM_AUTO=1).
set -euo pipefail

: "${LLAMA_SERVER_BIN:?Set LLAMA_SERVER_BIN=/path/to/llama-server}"
: "${NEMOSAND_MODEL:?Set NEMOSAND_MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}"
: "${NEMOSAND_ENGRAM_FILE:?Set NEMOSAND_ENGRAM_FILE=/path/to/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file}"
: "${NEMOSAND_DONOR_GGUF:?Set NEMOSAND_DONOR_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-shard1.gguf}"
: "${NEMOSAND_ADAPTER_DIR:?Set NEMOSAND_ADAPTER_DIR=/path/to/nemosand-m4-sparse-adapter-v0.1.0}"

export NEMOSAND_ENGRAM_AUTO="${NEMOSAND_ENGRAM_AUTO:-1}"
export NEMOSAND_META_JSON="${NEMOSAND_META_JSON:-$NEMOSAND_ADAPTER_DIR/ds41_engram_meta.json}"
export NEMOSAND_TOKEN_MAP="${NEMOSAND_TOKEN_MAP:-$NEMOSAND_ADAPTER_DIR/ds41_token_map.bin}"
export NEMOSAND_KV_BIN="${NEMOSAND_KV_BIN:-$NEMOSAND_ADAPTER_DIR/adapter_m4mx_slot0_kv_f16.bin}"
export NEMOSAND_GATE_BIN="${NEMOSAND_GATE_BIN:-$NEMOSAND_ADAPTER_DIR/adapter_m4mx_slot0_gate_f32.bin}"
export NEMOSAND_ALPHA0="${NEMOSAND_ALPHA0:-0.80}"
export NEMOSAND_ALPHA1="${NEMOSAND_ALPHA1:-0.00}"
export NEMOSAND_TAU0="${NEMOSAND_TAU0:-0.05}"
export NEMOSAND_TAU1="${NEMOSAND_TAU1:-0.00}"
export NEMOSAND_SMASK="${NEMOSAND_SMASK:-0,0,1}"
export NEMOSAND_PREFILL_ONLY="${NEMOSAND_PREFILL_ONLY:-0}"
export NEMOSAND_WINDOW="${NEMOSAND_WINDOW:-8}"

HOST="${NEMOSAND_HOST:-127.0.0.1}"
PORT="${NEMOSAND_PORT:-18085}"
API_KEY="${NEMOSAND_API_KEY:-local}"
CTX_SIZE="${NEMOSAND_CTX_SIZE:-262144}"
PARALLEL="${NEMOSAND_PARALLEL:-2}"
THREADS="${NEMOSAND_THREADS:-10}"
THREADS_BATCH="${NEMOSAND_THREADS_BATCH:-20}"

exec "$LLAMA_SERVER_BIN" \
  -m "$NEMOSAND_MODEL" \
  -a NemoSand \
  --api-key "$API_KEY" \
  -ngl 99 -fit off -fa on \
  -ctk q8_0 -ctv q8_0 \
  -c "$CTX_SIZE" -np "$PARALLEL" -b 2048 -ub 1024 \
  -t "$THREADS" -tb "$THREADS_BATCH" \
  --jinja --metrics \
  --host "$HOST" --port "$PORT" \
  "$@"
