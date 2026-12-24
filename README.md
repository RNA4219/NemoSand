# NemoSand

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![CI](https://github.com/RNA4219/NemoSand/actions/workflows/ci.yml/badge.svg)](https://github.com/RNA4219/NemoSand/actions/workflows/ci.yml)

<p align="center">
  <img src="assets/hero.jpg" width="380" alt="NemoSand: NemoChonk orange tabby cat in a DeepSeek whale suit with a LongCat elongated torso">
</p>

**Zero-copy cross-tokenizer, cross-architecture Conditional Memory (`Engram`) grafting onto frozen LLMs.**

`NemoSand` grafts a pretrained **196.6B-parameter** Conditional Memory (`Engram`) lookup table from a donor frontier model (`DeepSeek-V4.1-Flash-1214`, `208.9 GB` `Q8_0`) directly onto a completely heterogeneous frozen recipient model (`NemoChonk-Nano-95B-A7B-Preview`, 95B MoE / 7B active, `tekken` 262,144-vocab tokenizer) — **without modifying a single byte of either GGUF file and adding only `153 MiB` of GPU VRAM**.

> **Why `196.6B` onto `95B`? (The LongCat Scaling Ratio)**: Guided by the **LongCat** Engram scaling findings (*Scaling Embeddings Outperforms Scaling Experts in Language Models*), which show that pairing an MoE backbone with an $\approx 1\text{--}2\times$ $O(1)$ N-gram lookup memory maximizes factual capacity per active FLOP, `DeepSeek-V4.1`'s `196.6B` Engram table lands right at the **`2.07×` (`196.6B / 95B`)** sweet spot for `NemoChonk-Nano-95B` *(illustrated above: Mistral/NemoChonk chonky orange cat × DeepSeek blue whale suit × LongCat elongated body)*.

*[日本語ドキュメントは英語パートの下にあります / Japanese documentation follows below.](#nemosand日本語ドキュメント)*

---

## Key Capabilities

- **Causal UTF-8 suffix bridge**. The original 8-token bridge matched all 24 heads at 572 sampled boundaries. A token can end inside a character. The bridge now skips that lookup and resumes once the character is complete.
- **Shared Lexical + Readout Subspace Alignment (`80,349` anchors on this pair)**: Anchors the cross-model linear projection ($5120 \to 3072$) across exact byte-matched shared vocabulary tokens (`80,349` tokens for `DeepSeek-V4.1` $\to$ `NemoChonk`; on a `2,048`-anchor evaluation slice, `M3` reaches **`98.97%`** `tok_embd` Top-1 / `69.63–79.98%` `LM Head` Top-1, while deployed `M4-Sparse` reaches **`96.29%`** `tok_embd` Top-1 / **`80.37%`** untied `LM Head` Top-1) folded directly into a single runtime projection matrix (`W_grafted = P @ W_donor`).
- **`llama.cpp` Sidecar Runtime (`b13522`)**: Read-only `mmap` + batched `MADV_WILLNEED` NVMe readahead (Wave-1 `wave1_verification.json`: `336.63 μs/tok` cold / `19.96 μs/tok` warm total sidecar overhead, `323.55 → 7.73 μs/tok` dequant), `Q8_0` sidecar weights (`153 MiB` VRAM), and verified bit-exact baseline parity (`MAX_DELTA_LOGIT = 0.0000000` at `alpha = 0`).
- **Shuffled control**. SplitMix64 scrambles rows within each bucket. Both the gate and the value depend on those rows, so this comparison alone cannot identify factual transfer.

> **Scope Note**: This repository provides the portable Python package/CLI (`nemosand` / `engram-graft`), adapter training script, `llama.cpp` C++ patches, and empirical verification datasets (`results/`). The donor and recipient model checkpoints used in our experiments and server deployment are downloaded from the following Hugging Face repositories:

| Role / Env Var | Model Checkpoint / File Used | Hugging Face Source |
|---|---|---|
| Recipient Backbone (4-bit `MXFP4`, `NEMOSAND_MODEL`) | `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (base weights & `tekken.json`) | [`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) / [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| Recipient Backbone (2-bit `IQ2_XS` gap-closure eval) | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf` | [`Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) |
| Donor 196.6B Engram (`NEMOSAND_ENGRAM_FILE`) | `engram/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file` (`208.9 GB`) | [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/engram/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file) (base: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)) |
| Donor Vocab Header (`NEMOSAND_DONOR_GGUF`) | Any `DeepSeek-V4.1-Flash-1214` GGUF shard 1 (`vocab_only` load) | [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) / [`AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) |

---

## Installation

The core package and CLI (`nemosand` / `engram-graft`) use **zero external dependencies** (Python 3.10+ standard library only). Install the optional `[train,dev]` extras only when training new adapters or running the test suite.

```bash
git clone https://github.com/RNA4219/NemoSand.git
cd NemoSand
python -m pip install -e .
# Optional: adapter training (numpy + torch) and test runner (pytest)
python -m pip install -e ".[train,dev]"
```

---

## Quick Start

Verify the cross-tokenizer 24-head rolling N-gram hash bridge (`#1`) and audit the bundled empirical metrics (`#2`) immediately after installation with no model download required (`#3` inspects any row of a downloaded donor `Q8_0` Engram GGUF file):

```bash
# 1. Compute causal cross-tokenizer 24-head 4-gram row IDs (TRUE vs SHUFFLED, no weights required)
nemosand hash-demo --pieces attribute - specifier - sequence --pretty

# 2. Audit signal-vs-noise NLL decomposition and AA-Omniscience lift (no weights required)
nemosand audit-results --results-dir results --pretty

# 3. (After downloading donor GGUF) Inspect and dequantize any row of a Q8_0 Engram sidecar via mmap
nemosand inspect-q8 \
  --file DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file \
  --data-offset 192 --num-rows 768022850 --row-id 123456 --pretty
```

To wire the sidecar runtime into `llama.cpp` (`b13522`), launch a persistent `NemoSand` OpenAI-compatible server using the pre-trained `M4-Sparse` adapter from [GitHub Releases (`v0.1.0`)](https://github.com/RNA4219/NemoSand/releases/tag/v0.1.0) (no retraining needed), or retrain an adapter from scratch:

```bash
# 1. Apply patches to llama.cpp (b13522) and build llama-server
git -C /path/to/llama.cpp apply /path/to/NemoSand/patches/llama_cpp_b13522/llama.h.diff
git -C /path/to/llama.cpp apply /path/to/NemoSand/patches/llama_cpp_b13522/nemochonk.cpp.diff

# 2. Extract the pre-trained M4-Sparse adapter bundle (~145 MB) from Releases v0.1.0 and launch llama-server
tar -xzf nemosand-m4-sparse-adapter-v0.1.0.tar.gz
LLAMA_SERVER_BIN=/path/to/llama.cpp/build/bin/llama-server \
NEMOSAND_MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
NEMOSAND_ENGRAM_FILE=/path/to/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file \
NEMOSAND_DONOR_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-00001-of-00006.gguf \
NEMOSAND_ADAPTER_DIR=./nemosand-m4-sparse-adapter-v0.1.0 \
  bash deploy/run_nemosand_server.sh

# Optional: install as a persistent systemd user daemon (edit placeholder paths first)
cp deploy/nemosand.service.example ~/.config/systemd/user/nemosand.service

# Optional: train a new M4-Sparse adapter from scratch
python scripts/train_sparse_engram_adapter.py \
  --data-dir ./data --asset-dir ./assets --out-dir ./adapters_out
```

### Regenerating training captures

Older companion extractors could lose a carry when rounding to FP16. Apply [capture_fp16.diff](patches/capture_fp16.diff) with `git -C /path/to/capture-tools apply /path/to/NemoSand/patches/capture_fp16.diff` to the external `extract_ds41_teacher.cpp` and `extract_nano_student.cpp` sources. Rebuild with the updated runtime patches and regenerate both splits for DS41, Nano IQ2 and Nano MXFP4. Reading the old files cannot recover the lost values.

M4 and M5 check Nano token IDs and byte ends and discard zero rows from skipped lookups. They calibrate value scales on training data and still use validation for gate checkpoint selection (M5 Stage-B computes its training gate signal from the validation-selected Stage-A checkpoint). Published weights and results below predate these fixes. The `prefill_only` heuristic treats a single position per sequence as decode. Singleton prompts, chunked prefills whose final `ubatch` has length 1 (`prompt_len % n_ubatch == 1`), and multi-token speculative decoding remain ambiguous.

---

## How It Works: Four Structural Requirements for Cross-Model Engram Grafting

Naive linear hidden-state regression across heterogeneous models fails due to tokenizer hash lock-in, stream interference on multi-stream Hyper-Connection (`mHC`) backbones, and background projection leakage on ordinary grammar tokens. Our architecture resolves each failure mode cleanly:

1. **Zero-Copy Causal UTF-8 Suffix Bridge**: Instead of rebuilding or copying a 208.9 GB hash table (which drops unseen N-grams and explodes memory), we decode an 8-token causal UTF-8 suffix from the recipient stream, retokenize into the donor's canonical `engram.token_map`, and execute the exact 64-bit XOR-multiply-prime-mod lookup on CPU in `6.46 μs/token`.
2. **Shallow Lexical-Anchor Insertion (`Layer 1` vs `Layer 14`)**: At mid-network (`Layer 14`), divergent architectural mixers (`MLA` vs Householder-3 `GDP` SSM) rotate representations out of alignment ($R^2 = 0.333$). Immediately after token embedding (`Layer 1`), both models remain anchored to a universal lexical basis ($R^2 = 0.618$), where `80,349` byte-identical shared tokens align `tok_embd` at `98.97%` Top-1 (`M3`, `2,048`-anchor slice) and `M4-Sparse` aligns `tok_embd` at `96.29%` Top-1 and untied `LM Head` unembeddings at `80.37%` Top-1 (`2,048`-anchor slice).
3. **Post-Sigmoid `mHC` Trunk Isolation**: In `NemoChonk-Nano-95B`, `Layer 1`'s three `mHC` streams have sharply asymmetric RMS norms `[0.0189, 0.0142, 0.9570]` (`cos(1, 2) = -0.1089`). Because `DeepSeek-V4.1`'s signed-sqrt gate evaluates `dot = 0` to `sigmoid(10^-3) ≈ 0.50025` (half-open!), zeroing gate weights causes runaway `0.536` injection into the two low-RMS leading streams (`Streams 0–1`). Applying `stream_mask = {0, 0, 1}` **post-sigmoid** isolates injection strictly to the `99.9%`-energy trunk (`Stream 2`).
4. **Sparse gating** uses `max(0, gate - 0.05)`. The historical [validation sweep](results/sweeps/val_sweep_m4mx.csv) recorded 216/3,290 active tokens with true hashes and 2/3,290 with shuffled hashes (108×, `m4mx`, `alpha0=0.2`). These counts apply to `engram_val`. For Omni-300, 293 identical reported NLL values between shuffled and base do not establish zero gate activity.

---

## Empirical Results (`DeepSeek-V4.1` 196.6B Engram $\to$ `NemoChonk-Nano-95B`)

### 1. 2-Bit Quantization Gap Closure (`IQ2_XS` Backbone, Zero Backbone Fine-Tuning)

On the compressed `IQ2_XS` (`30.2 GiB`) backbone, `Layer 1` grafting consistently outperformed both the unpatched baseline and `SHUFFLED_HASH` across three independent NLL evaluations, recovering **`6.6%` (`engram_val`)**, **`7.8%` (`WikiText-2` 8k: `PPL 7.2447 → 7.2245`)**, and **`7.0%` (`AA-Omniscience-Public-v1.1` 300-item gold-answer NLL: `4.3671 → 4.3520` vs `Shuffled 4.3674`)** of the `IQ2_XS → MXFP4` quantization deficit.

### 2. Full 4-Bit `MXFP4` Frontier Factual Lift (`AA-Omniscience-100` Direct Generation)

On the full 4-bit `MXFP4` (`56 GiB`) backbone (forced-answer `[THINK][/THINK]`, `0%` truncation), `M4-Sparse` lifts exact factual accuracy from **`14.0%` to `18.0%` (`+28.6%` relative, Token F1 `+11.9%` relative)** while **`SHUFFLED_HASH` remains completely flat at `14.0%`** across both threshold settings:

| Configuration (`MXFP4` 56 GiB Backbone) | `AA-Omniscience-100` Exact ↑ | Omniscience Score ↑ | Token F1 ↑ | Mean Gen Tokens | Control & Sparsity Behavior |
|---|---:|---:|---:|---:|---|
| `mx0`: `MXFP4` Base (Unpatched) | `14 / 100 (14.0%)` | `-0.720` | `0.2112` | `32.0` | — |
| `mx2`: `+ Shuffled` Control (`tau=0.03, a0=0.35`) | `14 / 100 (14.0%)` | `-0.720` | `0.2103` | `31.6` | Exact tie with base (`1W/1L`) |
| `mx1`: `+ DS4.1 Engram` (`tau=0.03, a0=0.35`) | `17 / 100 (17.0%)` | `-0.660` | `0.2335` | `29.6` | `+21.4%` relative lift |
| `mx2`: `+ Shuffled` Control (`tau=0.05, a0=0.80`) | `14 / 100 (14.0%)` | `-0.720` | `0.2042` | `32.4` | Same accuracy as base |
| **`mx1`: `+ DS4.1 Engram` (`tau=0.05, a0=0.80`)** | **`18 / 100 (18.0%)`** | **`-0.640`** | **`0.2363`** | **`30.9`** | **`+28.6%` relative lift (vs shuffled, exact paired `p=0.2188`)** |

Qualitative rescues include exact multi-token technical nomenclature where unpatched `MXFP4` and `Shuffled` confabulate near-misses — e.g., restoring ISO C23's exact grammar nonterminal `` `attribute-specifier-sequence` `` (vs C++ `` `attribute-specifier-seq` ``) and Charles Taylor's exact philosophical term `Import-attributing desires` (vs `Strong evaluations`).

### 3. `AAII-128` 4-Pillar Reasoning & Knowledge Suite (`MXFP4`, Budget-Forced `2048` tok)

Full 4-arm evaluation on `AAII-128` — a 128-item suite combining 32 items each from four Artificial Analysis Intelligence Index pillars (`AA-Omniscience-32`, `HLE-Gold-32` [*Humanity's Last Exam*], `GPQA-Diamond-32`, and `MMLU-ProX-JA-32`) with `0%` mid-thought truncation via `2048`-token Budget-Forced `[/THINK]`. Total accuracy climbs monotonically across all four arms: **`mx0` Base (`60/128`, `46.9%`) $\to$ `mx2` `SHUFFLED_HASH` Control (`64/128`, `50.0%`, `p = 0.2188` vs `mx0`) $\to$ `mx1_pf` Prefill-Only (`67/128`, `52.3%`) $\to$ `mx1` All-Token (`71/128`, `55.5%`, `+8.6 pp`, `13W-2L` vs `mx0`, exact McNemar `p = 0.0074`; `10W-3L` vs `mx2`, `p = 0.0923`)**. While `mx2` (`SHUFFLED_HASH`) increases mean generation length (`1294.7 → 1321.9` tok), hesitation markers (`219 → 231`), and DGX Spark wall-clock time per correct answer (`123.5s → 136.5s`, `+10.5%` slower), `mx1` improves all three reasoning pillars (`HLE-Gold-32` `8→14` [`1.75×`], `GPQA-Diamond-32` `24→26`, `MMLU-ProX-JA-32` `22→26`, while `AA-Omniscience-32` edged from `6→5`), cuts forced cutoffs (`58→52`) and hesitations (`219→193`), and reduces wall-clock time per correct answer to **`116.9s`** (`-5.4%` vs `mx0` unrounded [`116.86s` vs `123.52s`], `-14.4%` vs `mx2`). Total recorded prefill and decode time increased from `7,411 s` (`mx0`) to `8,297 s` (`mx1`). The time per correct answer uses a different denominator.

| Configuration (`MXFP4` `AAII-128` Budget-Forced `2048` tok) | `AA-Omniscience-32` | `HLE-Gold-32` | `GPQA-Diamond-32` | `MMLU-ProX-JA-32` | Total (`128` items) | Mean Gen | Sec / Correct ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mx0`: `MXFP4` Base (Unpatched) | `6 / 32 (18.8%)` | `8 / 32 (25.0%)` | `24 / 32 (75.0%)` | `22 / 32 (68.8%)` | `60 / 128 (46.9%)` | `1294.7` | `123.5s` |
| `mx2`: `+ Shuffled` Control | `6 / 32 (18.8%)` | `9 / 32 (28.1%)` | `26 / 32 (81.3%)` | `23 / 32 (71.9%)` | `64 / 128 (50.0%)` | `1321.9` | `136.5s` |
| `mx1_pf`: `+ DS4.1 Engram` (Prefill-Only) | `5 / 32 (15.6%)` | `12 / 32 (37.5%)` | `25 / 32 (78.1%)` | `25 / 32 (78.1%)` | `67 / 128 (52.3%)` | `1262.2` | `117.8s` |
| **`mx1`: `+ DS4.1 Engram` (All-Token)** | `5 / 32 (15.6%)` | **`14 / 32 (43.8%)`** | **`26 / 32 (81.3%)`** | **`26 / 32 (81.3%)`** | **`71 / 128 (55.5%)`** | **`1250.6`** | **`116.9s`** |

### 4. Bundled Experimental Data (`results/`)

All empirical verification artifacts, validation sweeps, and per-item evaluation telemetry (excluding gated third-party prompt text and model weights) are included directly under [`results/`](results/):

- [`results/summary_metrics.json`](results/summary_metrics.json) & [`results/wave1/`](results/wave1/): Summary bridge metrics (`572/572` causal cross-tokenizer hash parity, `6.46 μs/tok` hash lookup, `80,349` shared anchors), Wave-1 bit-exact `alpha = 0` & cold/warm sidecar latency checks (`wave1_verification.json`), and `DeepSeek-V4.1` Engram hash metadata (`ds41_engram_meta.json`).
- [`results/sweeps/`](results/sweeps/): Adapter training summaries and validation NLL/gate-sparsity sweeps across `M2`, `M3` (`IQ2_XS` / `MXFP4`), and `M4-Sparse`.
- [`results/iq2_xs/`](results/iq2_xs/): 2-bit `IQ2_XS` `WikiText-2` 8k & `AA-Omniscience-300` per-item gold-answer NLL logs across Base / Engram / Shuffled / `MXFP4`.
- [`results/mxfp4_m3/`](results/mxfp4_m3/), [`results/mxfp4_m4_tau03/`](results/mxfp4_m4_tau03/), [`results/mxfp4_m4_tau05/`](results/mxfp4_m4_tau05/): Full 4-bit `MXFP4` `WikiText-2`, `AA-Omniscience-300` teacher-forced NLL TSVs, and `AA-Omniscience-100` direct generation token-ID telemetry (`mx0`, `mx1`, `mx2`).
- [`results/mxfp4_aaii_bf/`](results/mxfp4_aaii_bf/): Complete 4-arm `MXFP4` `AAII-128` Budget-Forced (`2048` tok) summary metrics, throughput stats, and per-item generated token-ID logs (`mx0`, `mx2`, `mx1_pf`, `mx1`).
- [`results/v02_ablation/`](results/v02_ablation/): `v0.2.0` kernel & selective-risk telemetry — disabled-slot I/O & matmul short-circuit + `131,072`-row (`128 MiB`) FP32 Hot-Row RAM cache (`MAX_DELTA_LOGIT = 0.0`, warm row fetch `1462.19 → 18.23 μs/tok` [`80.2×` speedup], `20.34–20.82 tok/s` sustained decode on DGX Spark with `FP16` KV cache), dual Strict/Semantic Risk-Coverage audit confirming identical `12/32 (37.5%)` semantic abstention across `mx0`, `mx1_pf`, and `mx1`, and the `M5-KL` / 3-phase `[THINK]` ablation (`-0.0505 nats/tok` continuous NLL gain and `78/128 [60.9%]` union with `mx1`, while `65/128` standalone confirms why unattenuated `71/128` `M4-Sparse` All-Token remains the production default).

---

## License

Released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).

---

# NemoSand（日本語ドキュメント）

`NemoSand` は、ある大規模言語モデルで事前学習された巨大な条件付き記憶（Engram）テーブルを、トークナイザも隠れ次元も異なる別の凍結LLMへゼロコピーで移植するためのツールキットおよび実証データです。
208.9 GBのドナーGGUFや95Bバックボーンの重みを1バイトも書き換えず、GPU側の追加VRAMを153 MiBに抑えたまま、ホスト側のメモリマップ参照だけで長尾の事実知識を補強できます。
この構成はバックボーンの約1〜2倍の条件付き記憶が最適とするLongCatのEngramスケーリング論文に基づき、95Bの `NemoChonk-Nano` へ `2.07倍` の `DeepSeek-V4.1` 196.6B Engramを組み合わせています。
冒頭の図はMistral系 `NemoChonk` の茶トラ猫・`DeepSeek` のクジラ・`LongCat` の長い胴体を掛け合わせたモチーフです。
なお、本リポジトリはブリッジ実装・アダプタ学習コード・`llama.cpp` パッチ・検証結果を提供するものであり、実験および推論で使用したドナーとバックボーンの各モデル重みは次のHugging Faceリポジトリから取得します。

| 役割 / 環境変数 | 使用モデル・対象ファイル | Hugging Face 配布元 |
|---|---|---|
| バックボーン（4bit `MXFP4`・`NEMOSAND_MODEL`） | `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`（原典重み・`tekken.json`） | [`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) / [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| バックボーン（2bit `IQ2_XS` 検証用） | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf` | [`Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) |
| ドナー 196.6B Engram（`NEMOSAND_ENGRAM_FILE`） | `engram/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file`（`208.9 GB`） | [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/engram/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file)（原典: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)） |
| ドナー語彙ヘッダ参照（`NEMOSAND_DONOR_GGUF`） | `DeepSeek-V4.1-Flash-1214` 任意のGGUF先頭シャード（`vocab_only` 読込） | [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) / [`AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) |

## 何ができるか

- 直近トークンのUTF-8文字列終端だけを過去文脈から再トークン化する因果UTF-8終端ブリッジにより、異なるトークナイザ間（例：`tekken` 262,144語から `DeepSeek-V4.1` 正規化語彙）の24ヘッド4-gramハッシュ行IDをC++実装（DGX Spark CPU実測）で1トークンあたり `6.46 μs` で算出できます。
- 共有語彙アンカー（実証ペアでは80,349語）と高マージン対照学習を用いて、出力 `LM Head` 空間と整合したスパース翻訳アダプタを学習し、1枚の射影行列へ畳み込むことができます。
- 同梱の `llama.cpp`（`b13522` 基準）パッチを適用することで、208.9 GBの `Q8_0` Engramテーブルを `mmap` と一括 `MADV_WILLNEED` プリフェッチで高速に参照できます。
- `SHUFFLED_HASH` 対照群は同一バケット内で参照行を入れ替えるため、ゲートの発火と注入値の両方が変わり、この対照だけでは事実知識の転移を特定できません。

## 導入方法

コアライブラリとCLIはPython 3.10以上の標準ライブラリのみで動作します。
アダプタの再学習や単体テストを実行する場合のみ、`[train,dev]` オプションを追加で指定してください。

```bash
git clone https://github.com/RNA4219/NemoSand.git
cd NemoSand
python -m pip install -e .
# アダプタ再学習や単体テストも実行する場合
python -m pip install -e ".[train,dev]"
```

## 使用方法

導入した直後は、モデル重みを用意しなくても同梱の評価データとCLIでハッシュ算出（`# 1`）と実測メトリクスの監査（`# 2`）を実行できます（`# 3` はドナーGGUF取得後に任意の行を検査するコマンドです）。

```bash
# 1. トークナイザ跨ぎの24ヘッド4-gramハッシュ（TRUE vs SHUFFLED）を確認する（重み不要）
nemosand hash-demo --pieces attribute - specifier - sequence --pretty

# 2. 同梱の評価データからシグナル・背景漏れノイズ分解とAA-Omniscience改善率を監査する（重み不要）
nemosand audit-results --results-dir results --pretty

# 3. （ドナーGGUF取得後）任意のQ8_0 Engram GGUFテーブルの指定行をmmapで読み出して検査する
nemosand inspect-q8 --file DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file --data-offset 192 --num-rows 768022850 --row-id 123456 --pretty
```

実モデルの推論や常駐サーバへ組み込む場合は、`llama.cpp`（`b13522`）へ `patches/llama_cpp_b13522/` の2差分を適用してビルドした上で、[GitHub Releases（`v0.1.0`）](https://github.com/RNA4219/NemoSand/releases/tag/v0.1.0) の学習済み `M4-Sparse` アダプタと `deploy/` 配下の起動スクリプトまたは `systemd` 雛形を使用します（再学習する場合は `scripts/train_sparse_engram_adapter.py` を実行します）。

```bash
# 1. llama.cpp (b13522) へのサイドカーパッチ適用（NEMOSAND_ENGRAM_AUTO=1 対応）
git -C /path/to/llama.cpp apply /path/to/NemoSand/patches/llama_cpp_b13522/llama.h.diff
git -C /path/to/llama.cpp apply /path/to/NemoSand/patches/llama_cpp_b13522/nemochonk.cpp.diff

# 2. GitHub Releases (v0.1.0) の学習済み M4-Sparse アダプタ（約145 MB）を展開してサーバ起動
tar -xzf nemosand-m4-sparse-adapter-v0.1.0.tar.gz
LLAMA_SERVER_BIN=/path/to/llama.cpp/build/bin/llama-server \
NEMOSAND_MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
NEMOSAND_ENGRAM_FILE=/path/to/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file \
NEMOSAND_DONOR_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-00001-of-00006.gguf \
NEMOSAND_ADAPTER_DIR=./nemosand-m4-sparse-adapter-v0.1.0 \
  bash deploy/run_nemosand_server.sh

# 任意: systemd ユーザーサービスとして常駐化（雛形内のパスを環境に合わせて置換）
cp deploy/nemosand.service.example ~/.config/systemd/user/nemosand.service

# 任意: M4-Sparse アダプタをゼロから再学習する場合
python scripts/train_sparse_engram_adapter.py --data-dir ./data --asset-dir ./assets --out-dir ./adapters_out
```

### 再学習時の注意

旧版の抽出ツールには、FP16への丸めで桁上がりが失われる不具合があります。
別途用意した `extract_ds41_teacher.cpp` と `extract_nano_student.cpp` に [修正差分](patches/capture_fp16.diff) を適用し、再ビルドしてください。
推論用の差分も最新版を適用したうえで、DS41・Nano IQ2・Nano MXFP4の訓練用と検証用の活性記録を取り直してください。
保存時に失われた数値は、読み込み時には復元できません。
M4とM5の学習スクリプトは、2つのNano記録のトークンIDとバイト終端を照合し、参照を保留したゼロ行を除外します。
値のスケールは訓練データから決め、ゲートの重みの選択には検証データを使います（M5のStage-Bは、検証データで選んだStage-Aのゲート重みから訓練時のゲート信号を算出します）。
公開済みの重みと以下の評価結果は、これらの修正より前のものです。
`prefill_only` は系列ごとに1位置だけのバッチを生成とみなすため、単一トークンの入力、最終チャンクが1トークンになる分割プレフィル（`prompt_len % n_ubatch == 1`）、および複数トークンの投機的生成では判定が曖昧になります。

## 仕組み

異なるモデル間で条件付き記憶をそのまま線形射影すると、トークナイザ不一致・多ストリーム構成モデルでのストリーム干渉・通常語での背景ノイズ漏れの3点が障壁になるため、本実装では次の4つの設計要素を採用しています。

1. 直近8トークンのバイト列をドナーの語彙（`engram.token_map` 129,280語）で再分割する因果UTF-8終端ブリッジは、既存の標本572か所すべてで24ヘッドが一致し、文字の途中で終わる位置では参照を保留して、その文字が完成した時点で再開します。
2. 中盤層（`Layer 14`、`R^2 = 0.333`）ではモデル固有の回転で基底が崩れるのに対し、最浅層 `Layer 1` では80,349語の完全一致語彙を基準とする2,048語評価スライスで、`M3` が `tok_embd` Top-1 `98.97%`、採用版の `M4-Sparse` が `tok_embd` Top-1 `96.29%`・出力 `LM Head` Top-1 `80.37%` の線形翻訳を達成しています。
3. `NemoChonk` の `Layer 1` は3ストリームのRMS強度が `[0.0189, 0.0142, 0.9570]` と非対称で内積ゼロが `sigmoid(10^-3) ≈ 0.50025` となるため、シグモイド後に `stream_mask = {0, 0, 1}` を掛けてRMSの小さい先頭2ストリームへの干渉を遮断し、主幹（`Stream 2`）のみへ注入しています。
4. `M4-Sparse` は `max(0, gate - 0.05)` のハード閾値を使い、旧版の[検証記録](results/sweeps/val_sweep_m4mx.csv)では `engram_val` の3,290トークン中、通常参照で216件、撹拌時に2件が発火しました（選択比108倍、`m4mx`、`alpha0=0.2`）。なお、Omni-300で撹拌時とベースのNLL記録値が一致した293問については、ゲートが閉じていたかどうかを判定できません。

## 実測ベンチマーク結果

ドナーに `DeepSeek-V4.1-Flash-1214` の196.6B Engram（`Q8_0` 208.9 GB）を、レシピエントに凍結した `NemoChonk-Nano-95B`（95B MoE・活性7B）を用い、`alpha = 0` 時の最大ロジット差 `0.0000000` を確認した上で評価しました。
2bit量子化の `IQ2_XS` では独立した3つのNLLデータセットすべてで `MXFP4` との量子化ギャップを `6.6%〜7.8%` 回収しました。
フル4bitの `MXFP4` 本体でも、`M4-Sparse` が `AA-Omniscience-100` の直答正答率を `14.0%` から `18.0%`（相対 `+28.6%`）へ引き上げた一方、`Shuffled` 対照群は `14.0%` のまま変動しませんでした。

| 構成（`MXFP4` 56 GiB バックボーン） | `AA-Omniscience-100` Exact ↑ | Omniscience Score ↑ | Token F1 ↑ | 平均生成長 | 対照群・発火特性 |
|---|---:|---:|---:|---:|---|
| `mx0`: `MXFP4` 単体（ベースライン） | `14 / 100 (14.0%)` | `-0.720` | `0.2112` | `32.0 tok` | — |
| `mx2`: `+ Shuffled` 対照群（`tau=0.03, a0=0.35`） | `14 / 100 (14.0%)` | `-0.720` | `0.2103` | `31.6 tok` | ベースと完全同点 |
| `mx1`: `+ DS4.1 Engram`（`tau=0.03, a0=0.35`） | `17 / 100 (17.0%)` | `-0.660` | `0.2335` | `29.6 tok` | 相対 `+21.4%` |
| `mx2`: `+ Shuffled` 対照群（`tau=0.05, a0=0.80`） | `14 / 100 (14.0%)` | `-0.720` | `0.2042` | `32.4 tok` | ベースと同じ正答率 |
| **`mx1`: `+ DS4.1 Engram`（`tau=0.05, a0=0.80`）** | **`18 / 100 (18.0%)`** | **`-0.640`** | **`0.2363`** | **`30.9 tok`** | **相対 `+28.6%`（撹拌対照比で正確McNemar検定 `p=0.2188`）** |

Artificial Analysis Intelligence Index準拠の4分野各32問から成る `AAII-128` 評価（思考予算2,048トークン・途中切断 `0%`）では、合計正答数が `mx0`（`60/128`）→ `SHUFFLED_HASH` 対照群の `mx2`（`64/128`）→ Prefill限定注入の `mx1_pf`（`67/128`）→ 全トークン注入の `mx1`（`71/128`）と全4群で単調に向上しました。
Exact McNemar検定でも、`mx2` は `mx0` 比で非有意（`5勝1敗`・`p = 0.2188`）にとどまる一方、`mx1` は `mx0` 比 `13勝2敗`（`p = 0.0074`）の有意な向上を示し、`mx2` に対しても `10勝3敗`（`p = 0.0923`）と上回っています。
分野別では推論3分野（`HLE-Gold-32`・`GPQA-Diamond-32`・`MMLU-ProX-JA-32`）すべてが改善した一方、`AA-Omniscience-32` は `6/32` から `5/32` へ低下しました。
DGX Spark実測での1正答あたり所要時間は、`mx2` 対照群が生成長と言い淀み語（`Wait`・`Actually` 等）の増加で `mx0` の `123.5秒` から `136.5秒`（`+10.5%`）へ悪化した一方、`mx1` では `116.9秒`（非丸め換算で `mx0` 比 `-5.4%`・`mx2` 比 `-14.4%`）へ短縮しています。
ただし、全128問の入力処理と生成にかかった合計時間は `mx0` の7,411秒から `mx1` の8,297秒へ増加しました。

| 構成（`MXFP4` `AAII-128` Budget-Forced `2048` tok） | `AA-Omniscience-32` | `HLE-Gold-32` | `GPQA-Diamond-32` | `MMLU-ProX-JA-32` | 合計（`128` 問） | 平均生成長 | 1正答あたり秒 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mx0`: `MXFP4` 単体（ベースライン） | `6 / 32 (18.8%)` | `8 / 32 (25.0%)` | `24 / 32 (75.0%)` | `22 / 32 (68.8%)` | `60 / 128 (46.9%)` | `1294.7` | `123.5s` |
| `mx2`: `+ Shuffled` 対照群 | `6 / 32 (18.8%)` | `9 / 32 (28.1%)` | `26 / 32 (81.3%)` | `23 / 32 (71.9%)` | `64 / 128 (50.0%)` | `1321.9` | `136.5s` |
| `mx1_pf`: `+ DS4.1 Engram`（Prefill限定注入） | `5 / 32 (15.6%)` | `12 / 32 (37.5%)` | `25 / 32 (78.1%)` | `25 / 32 (78.1%)` | `67 / 128 (52.3%)` | `1262.2` | `117.8s` |
| **`mx1`: `+ DS4.1 Engram`（全トークン注入）** | `5 / 32 (15.6%)` | **`14 / 32 (43.8%)`** | **`26 / 32 (81.3%)`** | **`26 / 32 (81.3%)`** | **`71 / 128 (55.5%)`** | **`1250.6`** | **`116.9s`** |

ブリッジ検証・`IQ2_XS`・`MXFP4`・`AAII-128` の各検証ログ・探索表・問題別NLL・生成トークンID統計は [`results/`](results/) 配下の各実験フォルダに同梱しており、外部ベンチマークの設問本文を再配布せずに第三者監査できます。
`v0.2.0` では無効スロットのI/O・行列積短絡と131,072行（128 MiB）のFP32 Hot-Rowキャッシュを追加し、出力ロジットの完全一致（最大差 `0.0`）を保ったままDGX Spark実測でウォーム時の行取得を `1462.19 μs/tok` から `18.23 μs/tok`（`80.2倍`）へ高速化し、`FP16` KVキャッシュ条件でも `20.34〜20.82 tok/s` のデコード速度を達成しました。
また、文章表現による辞退も含めた棄権再評価（[`results/v02_ablation/`](results/v02_ablation/)）により、`AA-Omniscience-32` の実質棄権数が `mx0`・`mx1_pf`・`mx1` すべてで `12/32`（`37.5%`）と同一であることも確認しました。
あわせて、`[THINK]` 区間の注入減衰と `Layer 1` 局所共分散Wiener縮小を組み合わせた比較実験では連続NLL改善（最大 `-0.0505 nats/tok`）と `mx1` との和集合 `78/128`（`60.9%`）が得られた一方、思考途中の専門語参照と主幹（`Stream 2`）を後段の出力層まで通過する直交記憶成分が減衰して単独正答数が `65/128` にとどまったため、本番既定には `71/128` の `M4-Sparse` 全トークン注入を維持しています。

## ライセンス

本プロジェクトは [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）の下で公開されています。
