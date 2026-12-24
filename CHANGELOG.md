# Changelog

All notable changes to this project are documented in this file.

## [0.2.1] - 2026-12-24

### Fixed

- **Capture FP16 rounding.** The companion activation extractors could drop the mantissa carry when rounding FP32 to FP16 (for example, `1.9998779` was stored as `1.0` instead of `2.0`). `patches/capture_fp16.diff` replaces the hand-written conversion with `ggml_fp32_to_fp16`. Captures written by the old extractors cannot be repaired on read and must be regenerated.
- **Incomplete UTF-8 suffixes.** A byte-fallback token can end inside a multi-byte character. The bridge (Python and the `llama.cpp` patch) now skips the lookup at that position instead of hashing a replacement character, and resumes once the character is complete.
- **Factual-answer grading.** `grade_selective_factual_answer` now compares numbers exactly (dates, ranges, decimals, thousands separators), grades only the text after `[/THINK]`, and requires hyphenated compound terms to appear as one unit.
- **Trainer alignment.** The M4 and M5 trainers share `scripts/activation_data.py`, which rejects token-ID or byte-end shifts between the two recipient captures and drops zero rows from skipped lookups. Value scales are calibrated on training data only.
- **`hash-demo` byte mapping.** The standalone demo maps every byte to its own donor ID, so different inputs no longer collide modulo 64.
- **Runtime state reset.** `llama_nemochonk_engram_init` resets the stream mask, `prefill_only`, row capture, and phase-schedule parameters, and a disabled graph now rejects reuse after the sidecar is re-enabled.

### Changed

- `audit-results` reports the gate selectivity ratio from the recorded validation sweep (`results/sweeps/val_sweep_m4mx.csv`, `108.0x`) and names its source and McNemar comparator.
- README wording on the shuffled control: because shuffling changes both the gate and the injected value, that control alone cannot identify factual transfer.

### Notes

- Published adapter weights and the benchmark tables in the README predate these fixes.
