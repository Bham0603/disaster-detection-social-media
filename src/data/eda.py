"""Exploratory Data Analysis for CrisisBench dataset.

Provides reusable plotting and analysis functions to explore:
- Class label distributions (binary informativeness and 11-class humanitarian)
- Train / Dev / Test split proportions
- Disaster event distributions
- Text length and token statistics
- Social-media text quality indicators (URLs, mentions, hashtags, emojis)
- Cross-tabulation heatmaps of labels across disaster events

Outputs high-resolution figures to `outputs/figures/`.

Usage:
    python -m src.data.eda
    python src/data/eda.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path for direct script execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.load_dataset import TASKS, load_crisisbench, validate_dataset

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


def ensure_figures_dir() -> Path:
    """Ensure outputs/figures directory exists and return its path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR


# ─────────────────────────────────────────────────────────────────
# PLOTTING FUNCTIONS
# ─────────────────────────────────────────────────────────────────

def plot_class_distribution(
    df: pd.DataFrame,
    task: str,
    filename: str | None = None,
) -> None:
    """Plot class label distribution with count and percentage annotations."""
    counts = df["class_label"].value_counts()
    total = len(df)

    fig, ax = plt.subplots(figsize=(10, 5 if len(counts) <= 2 else 7))
    palette = sns.color_palette("Blues_r" if len(counts) <= 2 else "Spectral", len(counts))

    y_pos = np.arange(len(counts))
    bars = ax.barh(y_pos, counts.values, color=palette, edgecolor="black", linewidth=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(counts.index, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Sample Count", fontsize=11)
    ax.set_title(f"Class Label Distribution — {task.title()} Task (Total: {total:,})", fontsize=12, pad=12)

    max_val = max(counts.values)
    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({pct:.1f}%)",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlim(0, max_val * 1.18)
    plt.tight_layout()

    if filename:
        save_path = ensure_figures_dir() / filename
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"  [Saved] {save_path.name}")
    plt.close(fig)


def plot_split_distribution(
    df: pd.DataFrame,
    task: str,
    filename: str | None = None,
) -> None:
    """Plot distribution of samples across train, dev, and test splits."""
    counts = df["split"].value_counts().reindex(["train", "dev", "test"]).fillna(0)
    total = len(df)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#27ae60", "#2980b9", "#c0392b"]
    bars = ax.bar(counts.index.str.upper(), counts.values, color=colors, edgecolor="black", width=0.5)

    ax.set_ylabel("Sample Count", fontsize=11)
    ax.set_title(f"Train / Dev / Test Split Distribution — {task.title()}", fontsize=12, pad=12)

    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.02,
            f"{int(count):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_ylim(0, max(counts.values) * 1.18)
    plt.tight_layout()

    if filename:
        save_path = ensure_figures_dir() / filename
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"  [Saved] {save_path.name}")
    plt.close(fig)


def plot_text_length_distribution(
    df: pd.DataFrame,
    task: str,
    filename: str | None = None,
) -> None:
    """Plot character length and word count distributions with mean/median markers."""
    char_lens = df["text"].str.len()
    word_lens = df["text"].str.split().str.len()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Characters
    axes[0].hist(char_lens, bins=50, color="#3498db", edgecolor="black", linewidth=0.5, alpha=0.85)
    axes[0].axvline(char_lens.mean(), color="red", linestyle="--", linewidth=1.5, label=f"Mean: {char_lens.mean():.1f}")
    axes[0].axvline(char_lens.median(), color="darkgreen", linestyle="-.", linewidth=1.5, label=f"Median: {char_lens.median():.0f}")
    axes[0].set_xlabel("Character Count", fontsize=10)
    axes[0].set_ylabel("Frequency", fontsize=10)
    axes[0].set_title(f"Character Length ({task.title()})", fontsize=11)
    axes[0].legend(loc="upper right")

    # Words
    axes[1].hist(word_lens, bins=40, color="#2ecc71", edgecolor="black", linewidth=0.5, alpha=0.85)
    axes[1].axvline(word_lens.mean(), color="red", linestyle="--", linewidth=1.5, label=f"Mean: {word_lens.mean():.1f}")
    axes[1].axvline(word_lens.median(), color="darkgreen", linestyle="-.", linewidth=1.5, label=f"Median: {word_lens.median():.0f}")
    axes[1].set_xlabel("Word Count", fontsize=10)
    axes[1].set_ylabel("Frequency", fontsize=10)
    axes[1].set_title(f"Word Count ({task.title()})", fontsize=11)
    axes[1].legend(loc="upper right")

    plt.suptitle(f"Text Length Profiles — {task.title()} Task", fontsize=13, y=1.02)
    plt.tight_layout()

    if filename:
        save_path = ensure_figures_dir() / filename
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"  [Saved] {save_path.name}")
    plt.close(fig)


def plot_top_events(
    df: pd.DataFrame,
    task: str,
    top_n: int = 15,
    filename: str | None = None,
) -> None:
    """Plot top N most frequent disaster events."""
    counts = df["event"].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    palette = sns.color_palette("mako", len(counts))

    y_pos = np.arange(len(counts))
    bars = ax.barh(y_pos, counts.values, color=palette, edgecolor="black", linewidth=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(counts.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Tweet Count", fontsize=10)
    ax.set_title(f"Top {top_n} Disaster Events — {task.title()} (Total Events: {df['event'].nunique()})", fontsize=11)

    max_val = max(counts.values)
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,}",
            va="center",
            fontsize=8.5,
        )

    ax.set_xlim(0, max_val * 1.15)
    plt.tight_layout()

    if filename:
        save_path = ensure_figures_dir() / filename
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"  [Saved] {save_path.name}")
    plt.close(fig)


def plot_source_distribution(
    df: pd.DataFrame,
    task: str,
    filename: str | None = None,
) -> None:
    """Plot breakdown of sub-dataset sources."""
    counts = df["source"].value_counts()

    fig, ax = plt.subplots(figsize=(10, 5))
    palette = sns.color_palette("tab10", len(counts))

    y_pos = np.arange(len(counts))
    bars = ax.barh(y_pos, counts.values, color=palette, edgecolor="black", linewidth=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(counts.index, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Sample Count", fontsize=10)
    ax.set_title(f"Data Sources Distribution — {task.title()} Task", fontsize=11)

    max_val = max(counts.values)
    for bar, count in zip(bars, counts.values):
        pct = count / len(df) * 100
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({pct:.1f}%)",
            va="center",
            fontsize=8.5,
        )

    ax.set_xlim(0, max_val * 1.15)
    plt.tight_layout()

    if filename:
        save_path = ensure_figures_dir() / filename
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"  [Saved] {save_path.name}")
    plt.close(fig)


def plot_text_quality_comparison(
    info_quality: dict[str, Any],
    human_quality: dict[str, Any],
    filename: str | None = "text_quality_comparison.png",
) -> None:
    """Plot comparative text quality indicators between tasks."""
    categories = [
        "Contains URL",
        "Contains @Mention",
        "Contains #Hashtag",
        "Repeated Chars",
        "Contains Emoji",
        "Short (<15 chars)",
        "Long (>280 chars)",
    ]

    info_vals = [
        info_quality["url_pct"],
        info_quality["mention_pct"],
        info_quality["hashtag_pct"],
        info_quality["repeated_pct"],
        info_quality["emoji_pct"],
        info_quality["short_pct"],
        info_quality["long_pct"],
    ]

    human_vals = [
        human_quality["url_pct"],
        human_quality["mention_pct"],
        human_quality["hashtag_pct"],
        human_quality["repeated_pct"],
        human_quality["emoji_pct"],
        human_quality["short_pct"],
        human_quality["long_pct"],
    ]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    bars1 = ax.bar(x - width / 2, info_vals, width, label="Informativeness (156.9k)", color="#3498db", edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, human_vals, width, label="Humanitarian (87.6k)", color="#e67e22", edgecolor="black", linewidth=0.5)

    ax.set_ylabel("Percentage of Posts (%)", fontsize=11)
    ax.set_title("Social Media Text Quality & Preprocessing Indicator Comparison", fontsize=12, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.5, rotation=15, ha="right")
    ax.legend(fontsize=10)

    for bar in list(bars1) + list(bars2):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.5,
            f"{height:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_ylim(0, max(max(info_vals), max(human_vals)) * 1.18)
    plt.tight_layout()

    if filename:
        save_path = ensure_figures_dir() / filename
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"  [Saved] {save_path.name}")
    plt.close(fig)


def plot_humanitarian_event_heatmap(
    df: pd.DataFrame,
    top_events: int = 12,
    filename: str | None = "humanitarian_label_by_event_heatmap.png",
) -> None:
    """Plot cross-tabulation heatmap of humanitarian categories across top disaster events."""
    top_ev_list = df["event"].value_counts().head(top_events).index
    filtered = df[df["event"].isin(top_ev_list)]
    ct = pd.crosstab(filtered["event"], filtered["class_label"])

    # Exclude not_humanitarian for cleaner visualization of crisis categories
    crisis_cols = [c for c in ct.columns if c != "not_humanitarian"]
    ct_crisis = ct[crisis_cols]

    fig, ax = plt.subplots(figsize=(13, 7))
    sns.heatmap(
        ct_crisis,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        linewidths=0.5,
        cbar_kws={"label": "Tweet Count"},
        ax=ax,
    )

    ax.set_title(f"Humanitarian Crisis Categories Across Top {top_events} Disaster Events", fontsize=12, pad=12)
    ax.set_ylabel("Disaster Event", fontsize=11)
    ax.set_xlabel("Humanitarian Category", fontsize=11)
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()

    if filename:
        save_path = ensure_figures_dir() / filename
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"  [Saved] {save_path.name}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────
# TEXT ANALYSIS HELPERS
# ─────────────────────────────────────────────────────────────────

def analyze_text_quality_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute detailed text characteristics and patterns."""
    texts = df["text"].tolist()
    total = len(texts)

    char_lens = [len(t) for t in texts]
    word_lens = [len(t.split()) for t in texts]

    url_pat = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
    mention_pat = re.compile(r"@\w+")
    hashtag_pat = re.compile(r"#\w+")
    repeated_pat = re.compile(r"(.)\1{2,}")

    urls = 0
    mentions = 0
    hashtags = 0
    emojis = 0
    repeated = 0
    short_texts = 0
    long_texts = 0
    empty_texts = 0

    for t in texts:
        t_str = t.strip()
        if not t_str:
            empty_texts += 1
        if len(t_str) < 15:
            short_texts += 1
        if len(t_str) > 280:
            long_texts += 1
        if url_pat.search(t):
            urls += 1
        if mention_pat.search(t):
            mentions += 1
        if hashtag_pat.search(t):
            hashtags += 1
        if repeated_pat.search(t):
            repeated += 1
        if any(0x1F000 <= ord(c) <= 0x1FA00 for c in t):
            emojis += 1

    sorted_chars = sorted(char_lens)
    sorted_words = sorted(word_lens)

    return {
        "total": total,
        "empty_count": empty_texts,
        "empty_pct": empty_texts / total * 100,
        "char_mean": sum(char_lens) / total,
        "char_median": sorted_chars[total // 2],
        "char_min": min(char_lens),
        "char_max": max(char_lens),
        "word_mean": sum(word_lens) / total,
        "word_median": sorted_words[total // 2],
        "word_min": min(word_lens),
        "word_max": max(word_lens),
        "url_count": urls,
        "url_pct": urls / total * 100,
        "mention_count": mentions,
        "mention_pct": mentions / total * 100,
        "hashtag_count": hashtags,
        "hashtag_pct": hashtags / total * 100,
        "emoji_count": emojis,
        "emoji_pct": emojis / total * 100,
        "repeated_count": repeated,
        "repeated_pct": repeated / total * 100,
        "short_count": short_texts,
        "short_pct": short_texts / total * 100,
        "long_count": long_texts,
        "long_pct": long_texts / total * 100,
    }


def run_eda() -> dict[str, Any]:
    """Execute complete EDA pipeline and generate all figures."""
    print("=" * 65)
    print(" Running Exploratory Data Analysis (EDA) — CrisisBench")
    print("=" * 65)

    ensure_figures_dir()

    results: dict[str, Any] = {}
    quality_metrics: dict[str, dict[str, Any]] = {}

    for task in TASKS:
        print(f"\nProcessing Task: {task.upper()}...")
        df = load_crisisbench(task)
        print(f"  Loaded {len(df):,} samples.")

        # Validation
        val = validate_dataset(df, task=task)
        results[f"{task}_validation"] = val

        # Quality metrics
        qm = analyze_text_quality_metrics(df)
        quality_metrics[task] = qm
        results[f"{task}_quality"] = qm

        # Generate Task Plots
        plot_class_distribution(df, task, filename=f"{task}_class_distribution.png")
        plot_split_distribution(df, task, filename=f"{task}_split_distribution.png")
        plot_text_length_distribution(df, task, filename=f"{task}_text_length_distribution.png")
        plot_top_events(df, task, top_n=15, filename=f"{task}_top_events.png")
        plot_source_distribution(df, task, filename=f"{task}_source_distribution.png")

        if task == "humanitarian":
            plot_humanitarian_event_heatmap(df, top_events=12, filename="humanitarian_label_by_event_heatmap.png")

    # Joint quality comparison plot
    if "informativeness" in quality_metrics and "humanitarian" in quality_metrics:
        plot_text_quality_comparison(
            quality_metrics["informativeness"],
            quality_metrics["humanitarian"],
            filename="text_quality_comparison.png",
        )

    print("\n" + "=" * 65)
    print(f" All figures saved successfully to: {FIGURES_DIR}")
    print("=" * 65)
    return results


if __name__ == "__main__":
    run_eda()
