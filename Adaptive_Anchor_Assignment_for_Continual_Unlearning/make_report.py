#!/usr/bin/env python3
"""Build the Task 2 comparison table from the run outputs (plain numbers, no plots).

Usage: python make_report.py --root /home/dse_413/cuig_outputs/AdaptiveAnchor_to99_s3/Object
Works on partial results too: missing strategies/evaluations show as '-'.
"""
import argparse, json
from pathlib import Path

STRATS = ["Shared", "Independent", "Adaptive", "AdaptiveStatic"]


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def f(x, n=2):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, (int, float)) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    lines = []

    logs, evals, cos = {}, {}, {}
    for s in STRATS:
        d = load(root / s / "training_log.json")
        if not d:
            continue
        logs[s] = d
        last = d[-1]["concept"]
        e = load(root / s / f"eval_thru_{last}" / "metrics" / "summary.json") if len(d) == 12 else None
        evals[s] = e or {}
        c = load(root / s / "update_vector_correlation.json")
        if c:
            m = c["cosine_similarity_matrix"]; n = len(m)
            off = [m[i][j] for i in range(n) for j in range(n) if i != j]
            cos[s] = sum(off) / len(off)

    lines += ["## Final comparison (object domain, step 12)", "",
              "| Strategy | steps done | UA | RA-I | RA-C | final drift | total updates | concepts at 99 | distinct anchors | mean update cosine |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for s, d in logs.items():
        e = evals[s]
        hit = sum(1 for r in d if r.get("early_stopped"))
        anchors = {r["anchor"] for r in d}
        lines.append(f"| {s} | {len(d)}/12 | {f(e.get('UA'))} | {f(e.get('IRA'))} | {f(e.get('CRA'))} | "
                     f"{f(d[-1]['cumulative_drift_relative'], 5)} | {sum(r.get('updates_used') or 0 for r in d)} | "
                     f"{hit}/{len(d)} | {len(anchors)} | {f(cos.get(s), 4)} |")

    lines += ["", "## Cumulative relative drift after each step", "",
              "| step | concept | " + " | ".join(logs) + " |", "|---|---|" + "---|" * len(logs)]
    for i in range(12):
        row = [str(i + 1), next((d[i]["concept"] for d in logs.values() if len(d) > i), "-")]
        for d in logs.values():
            row.append(f(d[i]["cumulative_drift_relative"], 5) if len(d) > i else "-")
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Per-concept detail (anchor, updates used, UA at stop)", ""]
    for s, d in logs.items():
        lines += [f"### {s}", "", "| step | concept | anchor | updates | reached 99 | UA at stop |", "|---|---|---|---|---|---|"]
        for r in d:
            ua = (r.get("ua_history") or [[None, None]])[-1][1]
            lines.append(f"| {r['step']} | {r['concept']} | {r['anchor']} | {r.get('updates_used')} | "
                         f"{r.get('early_stopped')} | {f(ua, 1)} |")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    out = Path(a.out) if a.out else root / "task2_object_report.md"
    out.write_text(text + "\n")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
