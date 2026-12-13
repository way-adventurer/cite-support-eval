"""Generate a research figure from the complete archived citation benchmark."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_results import load_preds, RESULTS_DIR

MODELS = {
    "qwen3-8b-think": "Qwen3-8B · Think",
    "qwen3-8b-nothink": "Qwen3-8B · NoThink",
    "ds-r1-llama-8b": "R1-Distill-Llama-8B",
    "ds-r1-qwen-7b": "R1-Distill-Qwen-7B",
}
CONTEXTS = ("abstract_only", "fulltext_bm25", "fulltext_bge")


def collect():
    data = RESULTS_DIR.parent / "data/benchmark_v1.jsonl"
    labels = {
        r["id"]: r["gold_label"] for r in map(json.loads, data.read_text().splitlines())
    }
    rows = defaultdict(dict)
    for r in load_preds():
        key = r["model"], r["context_mode"]
        item = r["id"], r["repeat"]
        if item in rows[key] or labels[item[0]] != r["gold_label"]:
            raise ValueError(f"Duplicate or mismatched prediction {key} {item}")
        rows[key][item] = (r["pred_label"] == r["gold_label"], r["latency_sec"])
    expected = {(i, k) for i in labels for k in (1, 2, 3)}
    if len(labels) != 36 or set(rows) != {(m, c) for m in MODELS for c in CONTEXTS}:
        raise ValueError("Expected 36 unique claims and 12 configurations")
    if any(set(group) != expected for group in rows.values()):
        raise ValueError("Each claim must have three predictions per configuration")
    for model in MODELS:
        scores = [mean(hit for hit, _ in rows[model, c].values()) for c in CONTEXTS]
        group = rows[model, "fulltext_bm25"]
        repeats = [[group[i, k][0] for k in (1, 2, 3)] for i in labels]
        yield (
            scores,
            mean(map(any, repeats)),
            mean(map(all, repeats)),
            mean(t for _, t in group.values()),
        )


def main():
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(6.30, 2.35), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(100, 0))
    ax.axis("off")
    navy, teal, gray = "#1E3A5F", "#0F766E", "#475569"

    def label(x, y, msg, col=navy, bold=False, left=False, size=6.1):
        ax.text(
            x,
            y,
            msg,
            ha="left" if left else "center",
            va="center",
            color=col,
            weight="bold" if bold else "normal",
            fontsize=size,
        )

    label(
        2, 8, "Citation support across retrieval settings", bold=True, left=True, size=7
    )
    label(81, 8, "36 claims  ×  3 repeats per setting", gray, size=5.8)
    ax.axhspan(16, 37, color="#F1F5F9")
    label(2, 26, "Model configuration", bold=True, left=True)
    label(43, 21, "Mean accuracy", bold=True)
    label(80, 21, "Full text · BM25", bold=True)
    xs = [31, 43, 55, 68, 80, 92]
    for x, h in zip(
        xs, ["Abstract", "BM25", "BGE-M3", "Best-of-3", "Pass³", "Latency"]
    ):
        label(x, 31, h, gray, size=5.8)
    for i, (name, (acc, best, stable, latency)) in enumerate(
        zip(MODELS.values(), collect(), strict=True)
    ):
        y = 44 + i * 15
        label(2, y, name, left=True)
        for j, (x, v) in enumerate(zip(xs, [*acc, best, stable, latency])):
            if j < 3:
                ax.add_patch(
                    plt.Rectangle(
                        (x - 5.65, y - 6.5),
                        11.3,
                        13,
                        fc=teal,
                        alpha=0.04 + 0.27 * v,
                        ec="none",
                    )
                )
            label(
                x,
                y,
                f"{v:.1%}" if j < 5 else f"{v:.1f} s",
                teal if j == 4 else navy,
                j == 4,
            )
    ax.plot([61.5, 61.5], [18, 96], color="#CBD5E1", lw=0.6)
    out = RESULTS_DIR / "paper"
    out.mkdir(exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"overview.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
