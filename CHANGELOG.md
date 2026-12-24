# Changelog

All notable changes to this project are documented in this file.

## [0.2.1] - 2026-12-24

### Fixed

- **Capture FP16 rounding.** The companion activation extractors could drop the mantissa carry when rounding FP32 to FP16 (for example, `1.9998779` was stored as `1.0` instead of `2.0`). `patches/capture_fp16.diff` replaces the hand-written conversion with `ggml_fp32_to_fp16`. Captures written by the old extractors cannot be repaired on read and must be regenerated.
- **Incomplete UTF-8 suffixes & left-edge boundaries.** A byte-fallback token can end inside a multi-byte character or start with orphaned continuation bytes when sliced by the fixed sliding window. Both the Python bridge and the `llama.cpp` patch now strip orphaned leading continuation bytes, enforce RFC 3629 second-byte bounds (rejecting overlongs, UTF-16 surrogates, and `> U+10FFFF`), trim incomplete UTF-8 at prior prompt/segment boundaries in modes 1–2, and skip lookups when the active suffix ends mid-character.
- **Factual-answer grading.** `grade_selective_factual_answer` now returns empty string on unclosed `[THINK]` blocks, normalizes Unicode dashes/minus signs and canonical signed numbers (including `.5`, trailing decimal zeros, SI spaces, `%` units, ordered numeric ranges, and month-day adjacency), and enforces word/hyphen boundaries on compound terms.
- **Trainer alignment & trust-region calibration.** The M4 and M5 trainers share `scripts/activation_data.py`, which checks exact binary file lengths/seek bounds, rejects token-ID/byte-end shifts, non-monotonic or duplicate bends, and mismatched teacher/student final byte ends, and drops zero rows from skipped lookups. M5 computes `p99_raw` over active tokens (`f_ref > 0`) on training data only.
- **`hash-demo` byte mapping.** The standalone demo maps every byte to its own donor ID, so different inputs no longer collide modulo 64.
- **Runtime state reset.** `llama_nemochonk_engram_init` resets the stream mask, `prefill_only`, row capture, and phase-schedule parameters, and a disabled graph now rejects reuse after the sidecar is re-enabled.

### Changed

- `audit-results` reports the gate selectivity ratio from the recorded validation sweep (`results/sweeps/val_sweep_m4mx.csv`, `108.0x`) and names its source and McNemar comparator; duplicate `results/val_sweep_m4mx.csv` removed.
- CI installs `numpy` alongside `.[dev]` and `pyproject.toml` sets `pythonpath = ["src", "."]` so `tests/test_training.py` runs across all OS/Python CI jobs.
- README wording on the shuffled control: because shuffling changes both the gate and the injected value, that control alone cannot identify factual transfer.

### Notes

- Published adapter weights and the benchmark tables in the README predate these fixes.
