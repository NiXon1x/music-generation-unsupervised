"""
Rhythm diversity and repetition ratio visualisation utilities.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from collections import Counter
import math
import pretty_midi


def compute_rhythm_diversity(midi_path: str) -> float:
    """
    Compute rhythmic diversity as the Shannon entropy of note durations.
    Diversity = -Σ p(d) log p(d)
    """
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
        durations = []
        for inst in pm.instruments:
            for note in inst.notes:
                # Round to 3 decimal places to group similar durations
                durations.append(round(note.duration, 3))
        
        if not durations:
            return 0.0
        
        counts = Counter(durations)
        total = len(durations)
        probs = [c / total for c in counts.values()]
        entropy = -sum(p * math.log(p) for p in probs)
        return entropy
    except Exception as exc:
        print(f"  [WARN] rhythm score failed for {midi_path}: {exc}")
        return 0.0


def plot_duration_distribution(
    durations_per_model: dict[str, list[float]],
    save_path: str | None = None,
    title: str = "Note Duration Distribution",
) -> plt.Figure:
    """
    Box-plot of note durations for each model — shows rhythmic variety visually.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    labels  = list(durations_per_model.keys())
    data    = [durations_per_model[k] for k in labels]
    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False)

    colors = plt.cm.Set2.colors
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.set_ylabel("Note Duration (s)", fontsize=12)
    ax.set_xlabel("Model", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_metric_comparison(
    metrics_per_model: dict[str, dict],
    save_path: str | None = None,
) -> plt.Figure:
    """
    Grouped bar chart comparing all three metrics across models.

    Args:
        metrics_per_model : {model_label: {"rhythm_diversity": ...,
                                           "repetition_ratio": ...,
                                           "pitch_similarity": ...}}
    """
    models  = list(metrics_per_model.keys())
    metric_keys = ["rhythm_diversity", "repetition_ratio", "pitch_similarity"]
    metric_labels = ["Rhythm Diversity ↑", "Repetition Ratio ↓", "Pitch Similarity ↓"]

    x     = np.arange(len(metric_keys))
    width = 0.8 / len(models)
    colors = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, model in enumerate(models):
        vals = [
            metrics_per_model[model].get(k, 0.0) or 0.0
            for k in metric_keys
        ]
        offset = (i - len(models) / 2) * width
        bars = ax.bar(x + offset, vals, width=width, label=model,
                      color=colors[i % 10], alpha=0.85,
                      edgecolor="black", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison — Quantitative Metrics", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.set_ylim(0, max(
        max(v for m in metrics_per_model.values() for v in m.values() if v) * 1.15,
        0.5,
    ))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_radar_chart(
    metrics_per_model: dict[str, dict],
    save_path: str | None = None,
) -> plt.Figure:
    """
    Radar / spider chart for holistic model comparison.
    Metrics: Rhythm Diversity, 1-Repetition (novelty), Pitch Sim (inverted), Human Score.
    """
    categories = ["Rhythm\nDiversity", "Novelty\n(1-Repetition)",
                  "Pitch\nAccuracy", "Human\nScore"]
    N = len(categories)
    angles = [n / N * 2 * np.pi for n in range(N)] + [0]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    colors = plt.cm.tab10.colors

    for i, (model, m) in enumerate(metrics_per_model.items()):
        rd   = m.get("rhythm_diversity", 0) or 0
        rr   = 1.0 - (m.get("repetition_ratio", 0) or 0)
        ph   = 1.0 - min((m.get("pitch_similarity", 1) or 1), 2) / 2
        hs   = (m.get("human_score", 0) or 0) / 5.0
        vals = [rd, rr, ph, hs] + [rd]

        ax.plot(angles, vals, "o-", linewidth=2,
                color=colors[i % 10], label=model)
        ax.fill(angles, vals, alpha=0.12, color=colors[i % 10])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title("Model Radar Chart", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
