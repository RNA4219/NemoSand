"""Causal cross-tokenizer UTF-8 suffix bridge and 64-bit rolling N-gram hashing."""

from __future__ import annotations

from collections.abc import Callable, Sequence

DEAD_TOKEN = -1
MASK64 = 0xFFFFFFFFFFFFFFFF


def shuffle_in_bucket(
    row_id: int,
    offset: int,
    prime: int,
    seed: int = 42,
    slot: int = 0,
    col: int = 0,
) -> int:
    """Deterministic SplitMix64 scrambler within [offset, offset + prime) for SHUFFLED_HASH controls."""
    if prime <= 0:
        raise ValueError("prime bucket size must be positive")
    r = (row_id - offset) & MASK64
    salt = ((seed & MASK64) * 64 + slot * 24 + col + 1) & MASK64
    x = (r + (0x9E3779B97F4A7C15 * salt)) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    x = (x ^ (x >> 31)) & MASK64
    return int(offset + (x % prime))


def compute_engram_row_ids(
    donor_token_ids: Sequence[int],
    *,
    token_map: Sequence[int],
    pad_mapped: int,
    multipliers: Sequence[int],
    head_offsets: Sequence[int],
    head_primes: Sequence[int],
    ngram_size: int = 4,
    heads_per_ngram: int = 8,
    dead_current: bool = False,
    shuffled: bool = False,
    shuffle_seed: int = 42,
    slot: int = 0,
) -> list[int]:
    """Return row IDs, or no rows for an invalid current token as in the C++ bridge."""
    n_cols = (ngram_size - 1) * heads_per_ngram
    if len(multipliers) != ngram_size:
        raise ValueError(f"Expected {ngram_size} multipliers, got {len(multipliers)}")
    if len(head_offsets) != n_cols or len(head_primes) != n_cols:
        raise ValueError(f"Expected {n_cols} head offsets/primes")

    def canonical_id(tid: int) -> int:
        if tid < 0 or tid >= len(token_map):
            return DEAD_TOKEN
        return int(token_map[tid])

    n_ds = len(donor_token_ids)
    toks = [0] * ngram_size
    if dead_current or not n_ds:
        return []
    toks[0] = canonical_id(donor_token_ids[-1])
    if toks[0] == DEAD_TOKEN:
        return []
    blocked = False

    for shift in range(1, ngram_size):
        idx = n_ds - 1 - shift
        c = DEAD_TOKEN if idx < 0 else canonical_id(donor_token_ids[idx])
        blocked = blocked or (c == DEAD_TOKEN)
        toks[shift] = pad_mapped if blocked else c

    out_rows = [0] * n_cols
    rolling = (toks[0] * (multipliers[0] & MASK64)) & MASK64
    for order in range(1, ngram_size):
        term = (toks[order] * (multipliers[order] & MASK64)) & MASK64
        rolling = (rolling ^ term) & MASK64
        for h in range(heads_per_ngram):
            col = (order - 1) * heads_per_ngram + h
            prime = int(head_primes[col])
            offset = int(head_offsets[col])
            rid = int((rolling % prime) + offset)
            if shuffled:
                rid = shuffle_in_bucket(rid, offset, prime, seed=shuffle_seed, slot=slot, col=col)
            out_rows[col] = rid
    return out_rows


class CausalCrossTokenizerBridge:
    """Strictly causal UTF-8 byte-suffix bridge from recipient tokens to donor N-gram row IDs.

    Supports three think_bridge_mode behaviors across [THINK] / [/THINK] reasoning tags:
      - 0: Hard window reset at all control tokens (v0.1.0 baseline).
      - 1: Newline-transparent bridge across think_open_id / think_close_id / inst_close_id.
      - 2: Prompt-anchored post-[/THINK] bridge (jumps over [THINK]...[/THINK] to trailing prompt tokens).
    """

    def __init__(
        self,
        *,
        recipient_decode_piece: Callable[[int], bytes],
        recipient_is_control: Callable[[int], bool],
        donor_encode_utf8: Callable[[bytes], Sequence[int]],
        window_tokens: int = 8,
        think_bridge_mode: int = 0,
        think_open_id: int = 34,
        think_close_id: int = 35,
        inst_close_id: int = 4,
        turn_boundary_ids: Sequence[int] = (1, 2, 3, 7, 17, 18),
        tool_results_close_id: int = 8,
    ) -> None:
        if window_tokens < 1:
            raise ValueError("window_tokens must be >= 1")
        if think_bridge_mode not in (0, 1, 2):
            raise ValueError("think_bridge_mode must be 0, 1, or 2")
        self._decode_piece = recipient_decode_piece
        self._is_control = recipient_is_control
        self._donor_encode = donor_encode_utf8
        self.window_tokens = window_tokens
        self.think_bridge_mode = think_bridge_mode
        self.think_open_id = think_open_id
        self.think_close_id = think_close_id
        self.inst_close_id = inst_close_id
        self.answer_start_ids = frozenset((inst_close_id, tool_results_close_id))
        self.turn_boundary_ids = frozenset(turn_boundary_ids) | self.answer_start_ids

    def classify_token_phase(self, recipient_prefix: Sequence[int], pos: int) -> tuple[int, int, int]:
        """Classify causal token phase: (phase, think_open_pos, think_close_pos).

        phase: 0 = Prompt/Prefill, 1 = Inside [THINK], 2 = Post-[/THINK] Answer.
        """
        phase = 0
        think_open_pos = -1
        think_close_pos = -1
        for k in range(pos - 1, -1, -1):
            tk = recipient_prefix[k]
            if tk == self.think_close_id:
                if think_close_pos < 0:
                    think_close_pos = k
                if phase == 0:
                    phase = 2
                if self.think_bridge_mode != 2:
                    break
            elif tk == self.think_open_id:
                think_open_pos = k
                if phase == 0:
                    phase = 1
                break
            elif tk in self.turn_boundary_ids:
                if phase == 0 and tk in self.answer_start_ids:
                    phase = 2
                break
        return phase, think_open_pos, think_close_pos

    @staticmethod
    def _strip_leading_utf8_cont(raw: bytes) -> bytes:
        k = 0
        n = len(raw)
        while k < n and (raw[k] & 0xC0) == 0x80:
            k += 1
        return raw[k:]

    @staticmethod
    def _is_complete_utf8_end(raw: bytes) -> bool:
        if not raw:
            return False
        n = len(raw)
        i = n - 1
        while i > 0 and n - i < 4 and (raw[i] & 0xC0) == 0x80:
            i -= 1
        lead = raw[i]
        if lead < 0x80:
            return n - i == 1
        if lead < 0xC2 or lead > 0xF4:
            return False
        width = 2 if lead < 0xE0 else 3 if lead < 0xF0 else 4
        if n - i != width:
            return False
        if width >= 3:
            b1 = raw[i + 1]
            if (lead == 0xE0 and b1 < 0xA0) or (lead == 0xED and b1 >= 0xA0):
                return False
            if (lead == 0xF0 and b1 < 0x90) or (lead == 0xF4 and b1 > 0x8F):
                return False
        return True

    @classmethod
    def _trim_incomplete_utf8_end(cls, raw: bytes) -> bytes:
        cur = cls._strip_leading_utf8_cont(raw)
        while cur and not cls._is_complete_utf8_end(cur):
            n = len(cur)
            i = n - 1
            while i > 0 and n - i < 4 and (cur[i] & 0xC0) == 0x80:
                i -= 1
            cur = cur[:i]
        return cur

    def _encode_suffix(self, raw: bytes) -> tuple[bool, list[int]]:
        # Strip orphaned continuation bytes sliced at the left window edge,
        # and skip lookup if the trailing code point is incomplete or RFC 3629-illegal.
        raw = self._strip_leading_utf8_cont(raw)
        if not self._is_complete_utf8_end(raw):
            return True, []
        ids = list(self._donor_encode(raw))
        return not ids, ids

    def donor_suffix_ids(self, recipient_prefix: Sequence[int], pos: int) -> tuple[bool, list[int]]:
        """Return (is_dead, donor_ids_for_trailing_window) using ONLY recipient_prefix[:pos+1]."""
        if pos < 0 or pos >= len(recipient_prefix):
            return True, []
        cur_tok = recipient_prefix[pos]
        if self._is_control(cur_tok):
            return True, []

        if self.think_bridge_mode == 0:
            start = max(0, pos - (self.window_tokens - 1))
            for k in range(pos, start - 1, -1):
                if self._is_control(recipient_prefix[k]):
                    start = k + 1
                    break
            if start > pos:
                return True, []
            raw = b"".join(self._decode_piece(recipient_prefix[k]) for k in range(start, pos + 1))
            return self._encode_suffix(raw)

        transparent = {self.think_open_id, self.think_close_id, self.inst_close_id}
        phase, think_open_pos, think_close_pos = self.classify_token_phase(recipient_prefix, pos)

        # Mode 2 in Phase 2: jump directly across [THINK]...[/THINK] to prompt suffix before [/INST][THINK]
        if self.think_bridge_mode == 2 and phase == 2 and think_close_pos >= 0:
            ans_pieces: list[bytes] = []
            for k in range(pos, think_close_pos, -1):
                tk = recipient_prefix[k]
                if self._is_control(tk):
                    break
                ans_pieces.append(self._decode_piece(tk))
                if len(ans_pieces) >= self.window_tokens:
                    break
            ans_pieces.reverse()
            rem = self.window_tokens - len(ans_pieces)
            prompt_pieces: list[bytes] = []
            if rem > 0 and think_open_pos > 0:
                p_idx = think_open_pos - 1
                while p_idx >= 0 and recipient_prefix[p_idx] in self.answer_start_ids:
                    p_idx -= 1
                while p_idx >= 0 and len(prompt_pieces) < rem:
                    tk = recipient_prefix[p_idx]
                    if self._is_control(tk):
                        break
                    prompt_pieces.append(self._decode_piece(tk))
                    p_idx -= 1
                prompt_pieces.reverse()
            ans_raw = self._strip_leading_utf8_cont(b"".join(ans_pieces))
            if not self._is_complete_utf8_end(ans_raw):
                return True, []
            prompt_raw = self._trim_incomplete_utf8_end(b"".join(prompt_pieces)) if prompt_pieces else b""
            raw = (prompt_raw + b"\n" + ans_raw) if prompt_raw else ans_raw
            return self._encode_suffix(raw)

        # Mode 1 (or Mode 2 in Phase 0/1): newline-transparent across [THINK], [/THINK], [/INST]
        chunks_rev: list[bytes] = []
        n_real = 0
        pending_nl = False
        for k in range(pos, -1, -1):
            tk = recipient_prefix[k]
            if tk in transparent:
                if n_real > 0:
                    pending_nl = True
                continue
            if self._is_control(tk):
                break
            if pending_nl:
                chunks_rev.append(b"\n")
                pending_nl = False
            chunks_rev.append(self._decode_piece(tk))
            n_real += 1
            if n_real >= self.window_tokens:
                break
        chunks_rev.reverse()
        segments = b"".join(chunks_rev).split(b"\n")
        if len(segments) == 1:
            return self._encode_suffix(segments[0])
        tail = self._strip_leading_utf8_cont(segments[-1])
        if not self._is_complete_utf8_end(tail):
            return True, []
        cleaned_prefix = [s for s in (self._trim_incomplete_utf8_end(seg) for seg in segments[:-1]) if s]
        raw = b"\n".join([*cleaned_prefix, tail])
        return self._encode_suffix(raw)


def match_shared_vocabulary(
    donor_pieces: Sequence[tuple[int, bytes, bool]],
    recipient_pieces: Sequence[tuple[int, bytes, bool]],
) -> list[tuple[int, int, bytes]]:
    """Find canonical lowest-ID exact byte-identical non-control vocabulary pairs (donor_id, recipient_id, piece)."""
    donor_first: dict[bytes, int] = {}
    for tid, raw, is_ctrl in donor_pieces:
        if not is_ctrl and raw and raw not in donor_first:
            donor_first[raw] = tid

    recip_first: dict[bytes, int] = {}
    for tid, raw, is_ctrl in recipient_pieces:
        if not is_ctrl and raw and raw not in recip_first:
            recip_first[raw] = tid

    shared_bytes = sorted(set(donor_first).intersection(recip_first), key=lambda b: (donor_first[b], recip_first[b]))
    return [(donor_first[b], recip_first[b], b) for b in shared_bytes]
