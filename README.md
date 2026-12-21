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

- **Zero-Copy Causal UTF-8 Suffix Bridge (`6.46 μs/token`)**: Bridges arbitrary tokenizers (`tekken` $\to$ `DeepSeek-V4.1` canonical `engram.token_map`) via strictly causal trailing UTF-8 byte-boundary retokenization, achieving **`100.0%` (`572/572`)** 24-head 4-gram hash bucket agreement with zero table reallocation.
- **80,349-Token Lexical + Readout Subspace Alignment**: Anchors the cross-model linear projection ($5120 \to 3072$) across `80,349` exact byte-matched shared vocabulary tokens (`tok_embd` Top-1 nearest-neighbor accuracy **`98.97%`**, untied `LM Head` readout Top-1 accuracy **`80.37%`**) folded directly into a single runtime projection matrix (`W_grafted = P @ W_donor`).
- **`llama.cpp` Sidecar Runtime (`b13522`)**: Read-only `mmap` + batched `MADV_WILLNEED` NVMe readahead (`11.0×` cold speedup, `159.1 μs/tok` cold / `25.3 μs/tok` warm), `Q8_0` sidecar weights (`153 MiB` VRAM), and verified bit-exact baseline parity (`MAX_DELTA_LOGIT = 0.0000000` at `alpha = 0`).
- **Causal Negative-Control Verification (`SHUFFLED_HASH`)**: Deterministic SplitMix64 within-bucket row scrambling isolates genuine 196.6B factual retrieval from generic residual perturbation.

> **Scope Note**: This repository provides the portable Python package/CLI (`nemosand` / `engram-graft`), adapter training script, `llama.cpp` C++ patches, and empirical verification datasets (`results/`). Donor/recipient GGUF model checkpoints and third-party benchmark prompt corpora are downloaded separately from their official sources.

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

Verify the cross-tokenizer 24-head rolling N-gram hash bridge and audit the bundled empirical metrics immediately after installation (no model download required):

```bash
# 1. Compute causal cross-tokenizer 24-head 4-gram row IDs (TRUE vs SHUFFLED control)
nemosand hash-demo --pieces attribute - specifier - sequence --pretty

# 2. Audit signal-vs-noise NLL decomposition and AA-Omniscience accuracy lift
nemosand audit-results --results-dir results --pretty

# 3. Inspect and dequantize any row of a Q8_0 Engram GGUF sidecar via read-only mmap
nemosand inspect-q8 \
  --file DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file \
  --data-offset 192 --num-rows 768022850 --row-id 123456 --pretty
```

To wire the sidecar runtime into `llama.cpp` (`b13522`) and train a folded `M4-Sparse` adapter:

```bash
git -C /path/to/llama.cpp apply /path/to/NemoSand/patches/llama_cpp_b13522/llama.h.diff
git -C /path/to/llama.cpp apply /path/to/NemoSand/patches/llama_cpp_b13522/nemochonk.cpp.diff

python scripts/train_sparse_engram_adapter.py \
  --data-dir ./data --asset-dir ./assets --out-dir ./adapters_out
```

---

## How It Works: Four Structural Requirements for Cross-Model Engram Grafting

Naive linear hidden-state regression across heterogeneous models fails due to tokenizer hash lock-in, multi-stream Hyper-Connection (`mHC`) interference, and background projection leakage on ordinary grammar tokens. Our architecture resolves each failure mode cleanly:

1. **Zero-Copy Causal UTF-8 Suffix Bridge**: Instead of rebuilding or copying a 208.9 GB hash table (which drops unseen N-grams and explodes memory), we decode an 8-token causal UTF-8 suffix from the recipient stream, retokenize into the donor's canonical `engram.token_map`, and execute the exact 64-bit XOR-multiply-prime-mod lookup on CPU in `6.46 μs/token`.
2. **Shallow Lexical-Anchor Insertion (`Layer 1` vs `Layer 14`)**: At mid-network (`Layer 14`), divergent architectural mixers (`MLA` vs Householder-3 `GDP` SSM) rotate representations out of alignment ($R^2 = 0.333$). Immediately after token embedding (`Layer 1`), both models remain anchored to a universal lexical basis ($R^2 = 0.618$), where `80,349` byte-identical shared tokens align `tok_embd` at `98.97%` Top-1 and untied `LM Head` unembeddings at `80.37%` Top-1.
3. **Post-Sigmoid `mHC` Trunk Isolation**: In `NemoChonk-Nano-95B`, `Layer 1`'s three `mHC` streams have sharply asymmetric RMS norms `[0.0189, 0.0142, 0.9570]` (`cos(1, 2) = -0.1089`). Because `DeepSeek-V4.1`'s signed-sqrt gate evaluates `dot = 0` to `sigmoid(10^-3) ≈ 0.50025` (half-open!), zeroing gate weights causes runaway `0.536` injection into low-amplitude control streams. Applying `stream_mask = {0, 0, 1}` **post-sigmoid** isolates injection strictly to the `99.9%`-energy trunk (`Stream 2`).
4. **Hard-Thresholded Sparse Sentinel Gating (`M4-Sparse`, `66×` Selectivity)**: Subtracting a hard post-sigmoid threshold $\tilde{g} = \max(0, g - \tau)$ ($\tau = 0.05$) silences `SHUFFLED_HASH` collisions to a **`0.1%` active rate** (`97.7%` of `AA-Omniscience-300` items completely untouched) while firing on **`6.6%` of `TRUE_HASH` rare-entity 4-grams** (`66.0×` selectivity), enabling high-gain factual injection (`alpha0 = 0.80`) without degrading ordinary syntax.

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
| `mx2`: `+ Shuffled` Control (`tau=0.05, a0=0.80`) | `14 / 100 (14.0%)` | `-0.720` | `0.2042` | `32.4` | Silent on `293/300 (97.7%)` items |
| **`mx1`: `+ DS4.1 Engram` (`tau=0.05, a0=0.80`)** | **`18 / 100 (18.0%)`** | **`-0.640`** | **`0.2363`** | **`30.9`** | **`+28.6%` relative lift (`66.0×` selectivity)** |

Qualitative rescues include exact multi-token technical nomenclature where unpatched `MXFP4` and `Shuffled` confabulate near-misses — e.g., restoring ISO C23's exact grammar nonterminal `` `attribute-specifier-sequence` `` (vs C++ `` `attribute-specifier-seq` ``) and Charles Taylor's exact philosophical term `Import-attributing desires` (vs `Strong evaluations`).

### 3. `AAII-128` 4-Pillar Reasoning & Knowledge Suite (`MXFP4`, Budget-Forced `2048` tok)

Full 4-arm evaluation across `AA-Omniscience-32`, `HLE-Gold-32` (*Humanity's Last Exam*), `GPQA-Diamond-32`, and `MMLU-ProX-JA-32` (`0%` mid-thought truncation via `2048`-token Budget-Forced `[/THINK]`). Every reasoning pillar rises monotonically from **`mx0` Base (`60/128`) $\to$ `mx1_pf` Prefill-Only (`67/128`, `+7`) $\to$ `mx1` All-Token (`71/128`, `+11`, `13W-2L`, exact McNemar `p = 0.0074`)**, cutting wall-clock time per correct answer from `123.5s` to `116.9s` (`mx2` `SHUFFLED_HASH` control is completing and will be appended):

| Configuration (`MXFP4` `AAII-128` Budget-Forced `2048` tok) | `AA-Omniscience-32` | `HLE-Gold-32` | `GPQA-Diamond-32` | `MMLU-ProX-JA-32` | Total (`128` items) | Sec / Correct ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `mx0`: `MXFP4` Base (Unpatched) | `6 / 32 (18.8%)` | `8 / 32 (25.0%)` | `24 / 32 (75.0%)` | `22 / 32 (68.8%)` | `60 / 128 (46.9%)` | `123.5s` |
| `mx1_pf`: `+ DS4.1 Engram` (Prefill-Only) | `5 / 32 (15.6%)` | `12 / 32 (37.5%)` | `25 / 32 (78.1%)` | `25 / 32 (78.1%)` | `67 / 128 (52.3%)` | `117.8s` |
| **`mx1`: `+ DS4.1 Engram` (All-Token)** | `5 / 32 (15.6%)` | **`14 / 32 (43.8%)`** | **`26 / 32 (81.3%)`** | **`26 / 32 (81.3%)`** | **`71 / 128 (55.5%)`** | **`116.9s`** |
| `mx2`: `+ Shuffled` Control | *Running* | *Running* | *Running* | *Running* | *Running* | *Running* |

### 4. Bundled Experimental Data (`results/`)

All empirical verification artifacts, validation sweeps, and per-item evaluation telemetry (excluding gated third-party prompt text and model weights) are included directly under [`results/`](results/):

- [`results/wave1/`](results/wave1/): Causal cross-tokenizer hash parity (`572/572 = 100%`), bit-exact `alpha = 0` checks (`wave1_verification.json`), and `DeepSeek-V4.1` Engram hash metadata (`ds41_engram_meta.json`).
- [`results/sweeps/`](results/sweeps/): Adapter training summaries and validation NLL/gate-sparsity sweeps across `M2`, `M3` (`IQ2_XS` / `MXFP4`), and `M4-Sparse`.
- [`results/iq2_xs/`](results/iq2_xs/): 2-bit `IQ2_XS` `WikiText-2` 8k & `AA-Omniscience-300` per-item gold-answer NLL logs across Base / Engram / Shuffled / `MXFP4`.
- [`results/mxfp4_m3/`](results/mxfp4_m3/), [`results/mxfp4_m4_tau03/`](results/mxfp4_m4_tau03/), [`results/mxfp4_m4_tau05/`](results/mxfp4_m4_tau05/): Full 4-bit `MXFP4` `WikiText-2`, `AA-Omniscience-300` teacher-forced NLL/active-rate TSVs, and `AA-Omniscience-100` direct generation token-ID telemetry (`mx0`, `mx1`, `mx2`).
- [`results/mxfp4_aaii_bf/`](results/mxfp4_aaii_bf/): `MXFP4` `AAII-128` Budget-Forced (`2048` tok) summary metrics, throughput stats, and per-item generated token-ID logs (`mx0`, `mx1_pf`, `mx1`; `mx2` added upon completion).

---

## License

Released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).

---

# NemoSand（日本語ドキュメント）

`NemoSand` は、ある大規模言語モデルで事前学習された巨大な条件付き記憶（Engram）テーブルを、トークナイザも隠れ次元も異なる別の凍結LLMへゼロコピーで移植するためのツールキットおよび実証データです。
208.9 GBのドナーGGUFや95Bバックボーンの重みを1バイトも書き換えず、GPU側の追加VRAMを153 MiBに抑えたまま、ホスト側のメモリマップ参照だけで長尾の事実知識を補強できます。
本実験はLongCatのEngramスケーリング論文（バックボーンの約1〜2倍の条件付き記憶が最適とする知見）に基づき、95Bの `NemoChonk-Nano` へ `2.07倍` にあたる `DeepSeek-V4.1` の196.6B Engramを組み合わせています（冒頭のイラストはMistral系 `NemoChonk` の茶トラ猫・`DeepSeek` のクジラ・`LongCat` の長い胴体を掛け合わせたモチーフです）。
なお、本リポジトリはブリッジ実装・アダプタ学習コード・`llama.cpp` パッチ・検証結果を提供するものであり、ドナーおよびバックボーンのGGUF重み本体はHugging Faceの各公式配布元から取得します。

## 何ができるか

- 因果UTF-8終端ブリッジにより、異なるトークナイザ間（例：`tekken` 262,144語から `DeepSeek-V4.1` 正規化語彙）で24ヘッドの4-gramハッシュ行IDを1トークンあたり `6.46 μs` で算出できます。
- 80,349語の共有語彙アンカーと高マージン対照学習を用いて、出力 `LM Head` 空間と整合したスパース翻訳アダプタを学習し、1枚の射影行列へ畳み込むことができます。
- 同梱の `llama.cpp`（`b13522` 基準）パッチを適用することで、208.9 GBの `Q8_0` Engramテーブルを `mmap` と一括 `MADV_WILLNEED` プリフェッチで高速に参照できます。
- 同一アダプタ重みのままハッシュ行IDだけをバケット内で撹拌する `SHUFFLED_HASH` 対照群により、性能向上が単なる残差ノイズではなく実際の知識参照によるものかを検証できます。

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

導入した直後は、モデル重みが無くても同梱の検証データとCLIを使ってハッシュ算出と実測メトリクスの監査を確認できます。

```bash
# 1. トークナイザ跨ぎの24ヘッド4-gramハッシュ（TRUE vs SHUFFLED）を確認する
nemosand hash-demo --pieces attribute - specifier - sequence --pretty

# 2. 同梱の検証結果からシグナル・背景漏れノイズ分解とAA-Omniscience改善率を監査する
nemosand audit-results --results-dir results --pretty

# 3. 任意のQ8_0 Engram GGUFテーブルの指定行をmmapで読み出して検査する
nemosand inspect-q8 --file DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file --data-offset 192 --num-rows 768022850 --row-id 123456 --pretty
```

実モデルの推論へ組み込む場合は、`llama.cpp`（`b13522`）に `patches/llama_cpp_b13522/` 配下の2つの差分を適用してビルドし、`scripts/train_sparse_engram_adapter.py` で畳み込み済みのアダプタバイナリを生成します。

```bash
# llama.cpp (b13522) へのサイドカーパッチ適用
git -C /path/to/llama.cpp apply /path/to/NemoSand/patches/llama_cpp_b13522/llama.h.diff
git -C /path/to/llama.cpp apply /path/to/NemoSand/patches/llama_cpp_b13522/nemochonk.cpp.diff

# M4-Sparse アダプタの学習と単一行列への畳み込み
python scripts/train_sparse_engram_adapter.py --data-dir ./data --asset-dir ./assets --out-dir ./adapters_out
```

## 仕組み

異なるモデル間で条件付き記憶をそのまま線形射影すると、トークナイザ不一致・多ストリーム干渉・通常語での背景ノイズ漏れの3点が障壁になるため、本実装では次の4段階の設計を採用しています。

1. **ゼロコピー因果UTF-8終端ブリッジ**: 直近8トークンのUTF-8文字列終端をドナーの正規化語彙（`engram.token_map` 129,280語）へ因果的に再トークン化することで、208.9 GBのテーブルを無改変のまま境界一致572箇所すべてで24ヘッド完全一致（`100.0%`）を達成しています。
2. **最浅層（`Layer 1`）への80,349語共有語彙アンカー移植**: 中盤層（`Layer 14`、文脈決定係数 `R^2 = 0.333`）ではモデル固有の非線形回転で共通基底が崩れるのに対し、Embedding直後の `Layer 1` では80,349語の完全一致語彙により `tok_embd` Top-1一致率 `98.97%`・出力 `LM Head` Top-1一致率 `80.37%` の線形翻訳が成立します。
3. **シグモイド後の `mHC` 主幹ストリーム分離**: `NemoChonk` の `Layer 1` は3ストリームのRMS強度が `[0.0189, 0.0142, 0.9570]` と極端に非対称であり、内積ゼロが `sigmoid(10^-3) ≈ 0.50025` になる罠を避けるため、シグモイド後に `stream_mask = {0, 0, 1}` を掛けて微小な制御ストリームへの干渉を完全に遮断しています。
4. **ハード閾値スパースゲート（`M4-Sparse`）**: シグモイド出力から閾値 `tau = 0.05` を差し引く `max(0, gate - tau)` により、通常トークンや `SHUFFLED_HASH` での誤発火率を `0.1%`（`AA-Omniscience` 300問中293問で完全無発火）に抑えつつ、真の4-gram発火率 `6.6%`（選択比 `66.0倍`）で強い知識注入（`alpha0 = 0.80`）を可能にしています。

## 実測ベンチマーク結果

ドナーに `DeepSeek-V4.1-Flash-1214` の196.6B Engramテーブル（`[256, 768,022,850]`、`Q8_0` 208.9 GB）、レシピエントに凍結した `NemoChonk-Nano-95B-A7B-Preview`（95B MoE・活性7B）を用い、`alpha = 0` 時の最大ロジット差が `0.0000000` であることを確認した上で評価しました。
2bit量子化の `IQ2_XS` では独立した3つのNLLデータセットすべてで `MXFP4` との量子化ギャップの `6.6%〜7.8%` を回収し、さらにフル4bitの `MXFP4` 本体に対しても `M4-Sparse` が `AA-Omniscience-100` 直答正答率を `14.0%` から `18.0%`（相対 `+28.6%`、`Shuffled` 対照群は `14.0%` で無風）へ引き上げました。

| 構成（`MXFP4` 56 GiB バックボーン） | `AA-Omniscience-100` Exact ↑ | Omniscience Score ↑ | Token F1 ↑ | 平均生成長 | 対照群・発火特性 |
|---|---:|---:|---:|---:|---|
| `mx0`: `MXFP4` 単体（ベースライン） | `14 / 100 (14.0%)` | `-0.720` | `0.2112` | `32.0 tok` | — |
| `mx2`: `+ Shuffled` 対照群（`tau=0.03, a0=0.35`） | `14 / 100 (14.0%)` | `-0.720` | `0.2103` | `31.6 tok` | ベースと完全同点 |
| `mx1`: `+ DS4.1 Engram`（`tau=0.03, a0=0.35`） | `17 / 100 (17.0%)` | `-0.660` | `0.2335` | `29.6 tok` | 相対 `+21.4%` |
| `mx2`: `+ Shuffled` 対照群（`tau=0.05, a0=0.80`） | `14 / 100 (14.0%)` | `-0.720` | `0.2042` | `32.4 tok` | 300問中293問（`97.7%`）で完全無発火 |
| **`mx1`: `+ DS4.1 Engram`（`tau=0.05, a0=0.80`）** | **`18 / 100 (18.0%)`** | **`-0.640`** | **`0.2363`** | **`30.9 tok`** | **相対 `+28.6%`（選択比 `66.0倍`）** |

また、思考予算2,048トークン（Budget-Forced `[/THINK]` 方式・途中切断 `0%`）による `AAII-128` 4分野推論ベンチマークでは、`mx0`（`60/128`）→ Prefill限定の `mx1_pf`（`67/128`、`+7問`）→ 全トークンの `mx1`（`71/128`、`+11問`、Exact McNemar `13勝2敗`、`p = 0.0074`）と推論3分野すべてで単調に向上し、1正答あたり所要時間も `123.5秒 → 116.9秒` へ短縮しました（残る `mx2` 対照群は完走後に追記します）。

| 構成（`MXFP4` `AAII-128` Budget-Forced `2048` tok） | `AA-Omniscience-32` | `HLE-Gold-32` | `GPQA-Diamond-32` | `MMLU-ProX-JA-32` | 合計（`128` 問） | 1正答あたり秒 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `mx0`: `MXFP4` 単体（ベースライン） | `6 / 32 (18.8%)` | `8 / 32 (25.0%)` | `24 / 32 (75.0%)` | `22 / 32 (68.8%)` | `60 / 128 (46.9%)` | `123.5s` |
| `mx1_pf`: `+ DS4.1 Engram`（Prefill限定注入） | `5 / 32 (15.6%)` | `12 / 32 (37.5%)` | `25 / 32 (78.1%)` | `25 / 32 (78.1%)` | `67 / 128 (52.3%)` | `117.8s` |
| **`mx1`: `+ DS4.1 Engram`（全トークン注入）** | `5 / 32 (15.6%)` | **`14 / 32 (43.8%)`** | **`26 / 32 (81.3%)`** | **`26 / 32 (81.3%)`** | **`71 / 128 (55.5%)`** | **`116.9s`** |
| `mx2`: `+ Shuffled` 対照群 | *計測中 (Running)* | *計測中 (Running)* | *計測中 (Running)* | *計測中 (Running)* | *計測中 (Running)* | *計測中* |

これら全フェーズの検証ログ・ハイパーパラメータ探索表・問題別NLL・生成トークンID統計は [`results/`](results/) 配下（`wave1/`・`sweeps/`・`iq2_xs/`・`mxfp4_m3/`・`mxfp4_m4_tau03/`・`mxfp4_m4_tau05/`・`mxfp4_aaii_bf/`）に同梱しており、外部ベンチマークの設問本文を再配布せずに第三者監査できます。

## ライセンス

本プロジェクトは [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）の下で公開されています。
