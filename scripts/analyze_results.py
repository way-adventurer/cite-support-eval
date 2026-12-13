#!/usr/bin/env python3
"""Analyze cite-support-eval results: accuracy, pass^k vs best-of-k, abstract vs fulltext, overclaim recall."""

import json
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"


def load_preds():
    rows = []
    for p in sorted(RESULTS_DIR.glob("preds_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def summarize():
    rows = load_preds()
    if not rows:
        print("No prediction files found.")
        return

    by_group = defaultdict(list)
    for r in rows:
        by_group[(r["model"], r["context_mode"])].append(r)

    md = ["# cite-support-eval Plan A 评测汇总\n"]
    md.append("| Model | Context | N_runs | Avg Acc | Best-of-k (Oracle) | Pass^k (All Correct) | Fulltext-Only Acc | Overclaim/Bad Recall | Parse OK | Avg Latency |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for (model, ctx), grp in sorted(by_group.items()):
        by_item = defaultdict(list)
        for r in grp:
            by_item[r["id"]].append(r)

        n_runs = len(grp)
        avg_acc = sum(r["pred_label"] == r["gold_label"] for r in grp) / n_runs
        parse_ok = sum(r["parse_ok"] for r in grp) / n_runs
        avg_lat = sum(r["latency_sec"] for r in grp) / n_runs

        # Best-of-k vs Pass^k
        best_hits = 0
        all_hits = 0
        for iid, irecs in by_item.items():
            corrects = [r["pred_label"] == r["gold_label"] for r in irecs]
            if any(corrects):
                best_hits += 1
            if all(corrects):
                all_hits += 1
        best_rate = best_hits / len(by_item)
        pass_all_rate = all_hits / len(by_item)

        # Fulltext-only subset accuracy
        ft_recs = [r for r in grp if r["evidence_scope"] == "fulltext_only"]
        ft_acc = sum(r["pred_label"] == r["gold_label"] for r in ft_recs) / max(len(ft_recs), 1)

        # Problematic claim recall: gold in {PARTIALLY_SUPPORTED, NOT_SUPPORTED}, did model NOT blindly mark SUPPORTED?
        bad_recs = [r for r in grp if r["gold_label"] in {"PARTIALLY_SUPPORTED", "NOT_SUPPORTED"}]
        bad_recall = sum(r["pred_label"] != "SUPPORTED" for r in bad_recs) / max(len(bad_recs), 1)

        md.append(
            f"| `{model}` | `{ctx}` | {n_runs} | {avg_acc:.1%} | {best_rate:.1%} | {pass_all_rate:.1%} | "
            f"{ft_acc:.1%} | {bad_recall:.1%} | {parse_ok:.1%} | {avg_lat:.1f}s |"
        )

    # Error breakdown on overclaim items
    md.append("\n## 夸大类样本（PARTIALLY_SUPPORTED）细粒度表现\n")
    md.append("| Model | Context | Exact PARTIALLY Acc | Flagged as Non-SUPPORTED | Blindly Marked SUPPORTED (漏报) |")
    md.append("| :--- | :--- | :---: | :---: | :---: |")
    for (model, ctx), grp in sorted(by_group.items()):
        p_recs = [r for r in grp if r["gold_label"] == "PARTIALLY_SUPPORTED"]
        exact = sum(r["pred_label"] == "PARTIALLY_SUPPORTED" for r in p_recs) / max(len(p_recs), 1)
        flagged = sum(r["pred_label"] != "SUPPORTED" for r in p_recs) / max(len(p_recs), 1)
        missed = sum(r["pred_label"] == "SUPPORTED" for r in p_recs) / max(len(p_recs), 1)
        md.append(f"| `{model}` | `{ctx}` | {exact:.1%} | {flagged:.1%} | {missed:.1%} |")

    # Highlight top failure cases (blindly marked SUPPORTED on overclaim / wrong on fulltext_only)
    md.append("\n## 典型失败案例抽样\n")
    for (model, ctx), grp in sorted(by_group.items()):
        misses = [
            r for r in grp
            if r["repeat"] == 1 and r["gold_label"] == "PARTIALLY_SUPPORTED" and r["pred_label"] == "SUPPORTED"
        ]
        if misses:
            md.append(f"### `{model}` + `{ctx}` 漏报夸大案例（共 {len(misses)} 条，展示前 3 条）")
            for m in misses[:3]:
                md.append(f"- **{m['id']}** (`{m['gold_overclaim']}`): pred=`{m['pred_label']}` | reason: {m['reason'][:180]}")

    report = "\n".join(md) + "\n"
    out_md = RESULTS_DIR / "summary_plan_a.md"
    out_md.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to {out_md}")


if __name__ == "__main__":
    summarize()
