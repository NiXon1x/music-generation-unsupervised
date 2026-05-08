"""
Quantitative evaluation metrics for music generation.
Includes Pitch Histogram Similarity, Rhythm Diversity, and Repetition Ratio.
"""

import numpy as np
import pretty_midi
from collections import Counter


#gets a list of all notes from a midi file
def _notes_from_midi(path: str) -> list[pretty_midi.Note]:
    pm = pretty_midi.PrettyMIDI(path)
    notes = []
    for inst in pm.instruments:
        if not inst.is_drum:
            notes.extend(inst.notes)
    notes.sort(key=lambda n: n.start)
    return notes


def _notes_from_roll(
    roll: np.ndarray,
    fs: int = 16,
    threshold: float = 0.3,
) -> list[dict]:
    dt = 1.0 / fs
    T, P = roll.shape
    notes = []
    for p_idx in range(P):
        pitch = p_idx + 21
        active = False
        start  = 0
        for t in range(T):
            on = roll[t, p_idx] >= threshold
            if on and not active:
                start  = t
                active = True
            elif (not on) and active:
                dur = (t - start) * dt
                if dur > 0.02:
                    notes.append({"pitch": pitch, "start": start * dt,
                                  "end": t * dt, "duration": dur})
                active = False
    return notes


#calculates the distribution of pitches used in the music
def pitch_class_histogram(notes) -> np.ndarray:
    hist = np.zeros(12, dtype=np.float64)
    for n in notes:
        pc = (n.pitch if hasattr(n, "pitch") else n["pitch"]) % 12
        hist[pc] += 1
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


#measures how different the music is from the reference in terms of notes
def pitch_histogram_similarity(
    notes_gen,
    notes_ref,
) -> float:
    p = pitch_class_histogram(notes_gen)
    q = pitch_class_histogram(notes_ref)
    return float(np.sum(np.abs(p - q)))


#counts how many unique rhythmic durations are used
def rhythm_diversity_score(notes, quantise_ms: float = 50.0) -> float:
    if not notes:
        return 0.0
    durations = []
    for n in notes:
        if hasattr(n, "duration"):
            dur = n.duration
        elif hasattr(n, "end") and hasattr(n, "start"):
            dur = n.end - n.start
        else:
            dur = n["duration"]
        bin_id = round(dur * 1000 / quantise_ms)
        durations.append(bin_id)

    unique = len(set(durations))
    total  = len(durations)
    return unique / total if total > 0 else 0.0


def _pitch_ngrams(notes, n: int = 4) -> list[tuple]:
    pitches = [n.pitch if hasattr(n, "pitch") else n["pitch"] for n in notes]
    return [tuple(pitches[i : i + n]) for i in range(len(pitches) - n + 1)]


def repetition_ratio(notes, n: int = 4) -> float:
    ngrams = _pitch_ngrams(notes, n)
    if not ngrams:
        return 0.0
    counts  = Counter(ngrams)
    repeated = sum(1 for c in counts.values() if c > 1)
    return repeated / len(counts)


#reads the human survey results from a csv
def parse_survey_csv(csv_path: str) -> dict:
    import csv, os
    if not os.path.exists(csv_path):
        return {}
    results = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_lower = {k.lower().strip(): v for k, v in row.items()}
            sid = row_lower.get("sample_id", "unknown")
            results[sid] = {
                "melody":  float(row_lower.get("melody_score", 0)),
                "rhythm":  float(row_lower.get("rhythm_score", 0)),
                "overall": float(row_lower.get("overall_score", 0)),
            }
    return results


def aggregate_human_scores(survey: dict) -> dict:
    if not survey:
        return {"melody": 0.0, "rhythm": 0.0, "overall": 0.0}
    keys = ["melody", "rhythm", "overall"]
    return {
        k: float(np.mean([v[k] for v in survey.values()]))
        for k in keys
    }


def evaluate_midi(
    generated_midi_path: str,
    reference_midi_path: str | None = None,
) -> dict:
    gen_notes = _notes_from_midi(generated_midi_path)
    metrics = {
        "rhythm_diversity": rhythm_diversity_score(gen_notes),
        "repetition_ratio": repetition_ratio(gen_notes),
    }

    if reference_midi_path is not None:
        ref_notes = _notes_from_midi(reference_midi_path)
        metrics["pitch_similarity"] = pitch_histogram_similarity(gen_notes, ref_notes)
    else:
        metrics["pitch_similarity"] = None
    return metrics


def evaluate_roll(
    generated_roll: np.ndarray,
    reference_roll: np.ndarray | None = None,
) -> dict:
    gen_notes = _notes_from_roll(generated_roll)
    metrics = {
        "rhythm_diversity": rhythm_diversity_score(gen_notes),
        "repetition_ratio": repetition_ratio(gen_notes),
    }
    if reference_roll is not None:
        ref_notes = _notes_from_roll(reference_roll)
        metrics["pitch_similarity"] = pitch_histogram_similarity(gen_notes, ref_notes)
    else:
        metrics["pitch_similarity"] = None
    return metrics
