"""Zero-copy cross-tokenizer, cross-model conditional memory (Engram) grafting toolkit."""

from .gating import (
    apply_mhc_stream_mask,
    apply_sparse_gate_threshold,
    engram_signed_sqrt_gate,
    fold_linear_projection_stdlib,
    resolve_three_phase_schedule,
)
from .hash_bridge import (
    DEAD_TOKEN,
    CausalCrossTokenizerBridge,
    compute_engram_row_ids,
    match_shared_vocabulary,
    shuffle_in_bucket,
)
from .q8_mmap import (
    Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_SIZE,
    EngramMmapTable,
    dequantize_q8_0_row,
    fp16_to_fp32,
)
from .selective_eval import (
    grade_selective_factual_answer,
    normalize_answer_text,
    strip_thinking_block,
    summarize_selective_risk_coverage,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "DEAD_TOKEN",
    "Q8_0_BLOCK_BYTES",
    "Q8_0_BLOCK_SIZE",
    "CausalCrossTokenizerBridge",
    "EngramMmapTable",
    "apply_mhc_stream_mask",
    "apply_sparse_gate_threshold",
    "compute_engram_row_ids",
    "dequantize_q8_0_row",
    "engram_signed_sqrt_gate",
    "fold_linear_projection_stdlib",
    "fp16_to_fp32",
    "grade_selective_factual_answer",
    "match_shared_vocabulary",
    "normalize_answer_text",
    "resolve_three_phase_schedule",
    "shuffle_in_bucket",
    "strip_thinking_block",
    "summarize_selective_risk_coverage",
]
