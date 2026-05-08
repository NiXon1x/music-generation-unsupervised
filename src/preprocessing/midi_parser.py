import os
import json
import numpy as np
import pretty_midi
from pathlib import Path
from miditok import REMI, TokenizerConfig


#maps composers to genre numbers
def _assign_genre(composer: str) -> int:
    """Map composer name to an integer genre label 0-3."""
    c = composer.lower()
    baroque   = ["bach", "handel", "vivaldi", "rameau", "telemann", "couperin"]
    classical = ["mozart", "haydn", "clementi", "dussek"]
    romantic  = ["chopin", "liszt", "schubert", "schumann", "brahms",
                 "mendelssohn", "grieg", "tchaikovsky"]
    modern    = ["prokofiev", "bartók", "bartok", "ravel", "debussy",
                 "scriabin", "rachmaninoff", "satie"]
    for kw in baroque:
        if kw in c: return 0
    for kw in classical:
        if kw in c: return 1
    for kw in romantic:
        if kw in c: return 2
    for kw in modern:
        if kw in c: return 3
    return 2


#reads the maestro json file for data info
def load_maestro_metadata(raw_dir: str) -> list[dict]:
    """
    Load maestro-v3.0.0.json and return a list of metadata records.
    """
    json_path = os.path.join(raw_dir, "maestro-v3.0.0.json")
    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    records = []
    if isinstance(meta, list):
        for item in meta:
            records.append({
                "midi_filename": item["midi_filename"],
                "composer": item.get("canonical_composer", ""),
                "title": item.get("canonical_title", ""),
                "year": item.get("year", ""),
                "split": item.get("split", ""),
                "genre": _assign_genre(item.get("canonical_composer", ""))
            })
        return records

    if isinstance(meta["midi_filename"], dict):
        keys = list(meta["midi_filename"].keys())
        for k in keys:
            composer = meta["canonical_composer"][k]
            records.append({
                "midi_filename": meta["midi_filename"][k],
                "composer":      composer,
                "title":         meta["canonical_title"][k],
                "year":          meta["year"][k],
                "split":         meta["split"][k],
                "genre":         _assign_genre(composer),
            })
    else:
        n = len(meta["midi_filename"])
        for i in range(n):
            composer = meta["canonical_composer"][i]
            records.append({
                "midi_filename": meta["midi_filename"][i],
                "composer":      composer,
                "title":         meta["canonical_title"][i],
                "year":          meta["year"][i],
                "split":         meta["split"][i],
                "genre":         _assign_genre(composer),
            })
    return records


#turns a midi file into a 2d matrix
def midi_to_piano_roll(
    midi_path: str,
    fs: int = 16,
    binarize: bool = True,
) -> np.ndarray | None:
    """
    Convert MIDI file to piano-roll matrix.
    """
    try:
        pm    = pretty_midi.PrettyMIDI(midi_path)
        roll  = pm.get_piano_roll(fs=fs)
        roll  = roll[21:109, :]
        if binarize:
            roll = (roll > 0).astype(np.bool_)
        else:
            roll = (roll / 127.0).astype(np.float32)
        return roll.T
    except Exception as exc:
        print(f"  [WARN] skip {os.path.basename(midi_path)}: {exc}")
        return None


#sets up the remi tokenizer for the transformer
def get_remi_tokenizer():
    """
    Initialize REMI tokenizer.
    """
    config = TokenizerConfig(
        num_velocities=32,
        use_chords=True,
        use_programs=False,
        use_tempos=True,
        use_time_signatures=True,
    )
    return REMI(config)


#converts midi into a sequence of numbers
def midi_to_tokens(midi_path: str, tokenizer=None) -> list[int] | None:
    """
    Convert MIDI file to token sequence.
    """
    if tokenizer is None:
        tokenizer = get_remi_tokenizer()
    try:
        # encode() is robust across miditok versions
        tokens = tokenizer.encode(midi_path)
        if isinstance(tokens, list):
            # miditok returns a list for multi-track, MAESTRO is single-track
            return tokens[0].ids if hasattr(tokens[0], "ids") else tokens[0]
        return tokens.ids if hasattr(tokens, "ids") else tokens
    except Exception as exc:
        print(f"  [WARN] skip {os.path.basename(midi_path)}: {exc}")
        return None
