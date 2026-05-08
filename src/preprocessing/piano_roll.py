import numpy as np
import pretty_midi


def segment_roll(
    roll: np.ndarray,
    seq_len: int = 128,
    stride:  int = 64,
    min_sparsity: float = 0.02,
) -> list[np.ndarray]:
    """
    Segment piano-roll into overlapping windows.
    """
    T, P = roll.shape
    segs = []
    for start in range(0, T - seq_len + 1, stride):
        window = roll[start : start + seq_len]
        sparsity = np.count_nonzero(window) / window.size
        if sparsity >= min_sparsity:
            segs.append(window.astype(np.bool_))
    return segs


def piano_roll_to_midi(
    roll:  np.ndarray,
    fs:    int   = 16,
    threshold: float = 0.3,
    velocity: int = 80,
) -> pretty_midi.PrettyMIDI:
    """
    Convert piano-roll back to MIDI.
    """
    pm    = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0, name="Piano")
    dt    = 1.0 / fs

    T, P = roll.shape
    for p_idx in range(P):
        pitch = p_idx + 21
        active    = False
        note_start = 0
        for t in range(T):
            on = roll[t, p_idx] >= threshold
            if on and not active:
                note_start = t
                active     = True
            elif (not on) and active:
                piano.notes.append(pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=note_start * dt,
                    end=t * dt,
                ))
                active = False
        if active:
            piano.notes.append(pretty_midi.Note(
                velocity=velocity,
                pitch=pitch,
                start=note_start * dt,
                end=T * dt,
            ))

    piano.notes.sort(key=lambda n: n.start)
    pm.instruments.append(piano)
    return pm


def tokens_to_midi(
    tokens: list[int],
    tokenizer = None,
) -> pretty_midi.PrettyMIDI:
    """
    Convert token sequence back to MIDI.
    """
    if tokenizer is None:
        from src.preprocessing.midi_parser import get_remi_tokenizer
        tokenizer = get_remi_tokenizer()
    
    return tokenizer.decode([tokens.tolist() if hasattr(tokens, "tolist") else tokens])
