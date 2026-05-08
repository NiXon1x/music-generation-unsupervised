"""
Pitch histogram visualisation and comparison utilities.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # headless for Colab

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F",
              "F#", "G", "G#", "A", "A#", "B"]


#plots the note distribution for different models
def plot_pitch_histograms(
    histograms: dict[str, np.ndarray],
    save_path:  str | None = None,
    title:      str = "Pitch Class Histograms",
) -> plt.Figure:
    """
    Plot overlaid pitch-class histograms for multiple models / references.

    Args:
        histograms : dict of {label: 12-element normalised histogram}
        save_path  : if given, save figure to this path
        title      : plot title
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(12)
    width = 0.8 / max(len(histograms), 1)

    colors = plt.cm.tab10.colors
    for i, (label, hist) in enumerate(histograms.items()):
        offset = (i - len(histograms) / 2) * width
        ax.bar(x + offset, hist, width=width, label=label,
               color=colors[i % 10], alpha=0.85, edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(NOTE_NAMES, fontsize=12)
    ax.set_ylabel("Normalised Frequency", fontsize=12)
    ax.set_xlabel("Pitch Class", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def compute_and_compare(
    midi_paths: dict[str, str],
    save_path:  str | None = None,
) -> dict[str, float]:
    """
    Given a dict {label: midi_path}, compute pairwise pitch histogram
    similarity scores H(p, q) between all pairs.

    Returns:
        dict of "labelA vs labelB" → similarity_score
    """
    import pretty_midi
    from src.evaluation.metrics import pitch_class_histogram, pitch_histogram_similarity

    histograms = {}
    note_lists = {}
    for label, path in midi_paths.items():
        pm = pretty_midi.PrettyMIDI(path)
        notes = []
        for inst in pm.instruments:
            if not inst.is_drum:
                notes.extend(inst.notes)
        histograms[label] = pitch_class_histogram(notes)
        note_lists[label] = notes

    # Plot
    plot_pitch_histograms(histograms, save_path=save_path)

    # Pairwise similarity
    labels = list(note_lists.keys())
    scores = {}
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            la, lb = labels[i], labels[j]
            sim = pitch_histogram_similarity(note_lists[la], note_lists[lb])
            scores[f"{la} vs {lb}"] = sim
    return scores
