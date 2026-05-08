import numpy as np
from src.preprocessing.midi_parser import (
    NOTE_ON_OFFSET, NOTE_OFF_OFFSET, TIME_SHIFT_OFF, TIME_BINS,
    VEL_OFFSET, VEL_BINS, PAD_ID, BOS_ID, EOS_ID, FULL_VOCAB,
)


class MIDITokenizer:
    """
    Handles padding / truncation of event-token sequences.

    Vocabulary (391 tokens total):
        0  –127  : NOTE_ON
        128–255  : NOTE_OFF
        256–355  : TIME_SHIFT  (100 bins × 0.032 s)
        356–387  : VELOCITY    (32 bins)
        388      : PAD
        389      : BOS
        390      : EOS
    """

    vocab_size = FULL_VOCAB
    pad_id     = PAD_ID
    bos_id     = BOS_ID
    eos_id     = EOS_ID

    # ── human-readable decode ──────────────────────────────────────────────
    def decode_token(self, tok: int) -> str:
        if tok < 128:
            import pretty_midi
            return f"NOTE_ON({pretty_midi.note_number_to_name(tok)})"
        if tok < 256:
            import pretty_midi
            return f"NOTE_OFF({pretty_midi.note_number_to_name(tok - 128)})"
        if tok < 356:
            ms = (tok - 256) * 32
            return f"TIME_SHIFT({ms}ms)"
        if tok < 388:
            return f"VELOCITY({(tok - 356) * 4})"
        return {388: "PAD", 389: "BOS", 390: "EOS"}.get(tok, "UNK")

    # ── padding / truncation ───────────────────────────────────────────────
    def pad(self, tokens: np.ndarray, max_len: int) -> np.ndarray:
        """Truncate to max_len then right-pad with PAD_ID."""
        tokens = tokens[:max_len]
        pad_n  = max_len - len(tokens)
        if pad_n > 0:
            tokens = np.concatenate(
                [tokens, np.full(pad_n, PAD_ID, dtype=np.int32)]
            )
        return tokens.astype(np.int64)

    def attention_mask(self, tokens: np.ndarray) -> np.ndarray:
        """1 for real tokens, 0 for PAD."""
        return (tokens != PAD_ID).astype(np.int64)
