"""Summarize cnn_v2 runs and compare them with the paper's CNN and matched SVM.

    PYTHONPATH=src python -m foodpref.cnn_v2_report --k 6 \
        --runs outputs/cnn_v2/runs/<run_a> outputs/cnn_v2/runs/<run_b> \
        [--ensemble final_5seeds=<run_c>,<run_d>,...] [--out outputs/cnn_v2/reports/k06]

For every run (and every ensemble, whose logits are averaged per sample) it reports
the participant-mean balanced accuracy (BA) +/- SD and AUC, and paired participant
differences against the paper CNN and the matched SVM at the same k (mean difference,
participants improved, two-sided sign-flip p with 100,000 flips). The paper reference
values are recomputed from results/reference/ and printed as a check.

Every configuration in configs/cnn_v2/ was fixed before running; report them all.
Needs only numpy (no torch).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np



def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """Same definition as foodpref.cnn_v2 (kept here so this script needs only numpy)."""
    recalls = [float(np.mean(pred[y == c] == c)) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(recalls)) if recalls else float("nan")


def auc_score(y: np.ndarray, score: np.ndarray) -> float:
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.empty(len(score))
    order = np.argsort(score, kind="mergesort")
    ranks[order] = np.arange(1, len(score) + 1)
    for value in np.unique(score):
        tie = score == value
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

PAPER_CNN = "results/reference/decoding/cnn/oof_predictions_k136.csv"
PAPER_SVM = "results/reference/decoding/svm/k{k:02d}/oof_predictions.csv"


def read_csv(path: Path) -> List[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sample_key(path: str) -> str:
    text = str(path).replace("\\", "/")
    return text.rsplit("/models/", 1)[-1] if "/models/" in text else text


def per_participant(subjects: Sequence[str], y: np.ndarray, score: np.ndarray) -> Dict[str, Tuple[float, float]]:
    out = {}
    subjects = np.asarray(subjects)
    for s in sorted(set(subjects)):
        m = subjects == s
        out[s] = (balanced_accuracy(y[m], (score[m] >= 0).astype(int)), auc_score(y[m], score[m]))
    return out


def load_run(run_dir: Path) -> Dict[str, Tuple[str, int, float]]:
    rows = read_csv(run_dir / "oof_predictions.csv")
    return {sample_key(r["sample_path"]): (r["subject_id"], int(r["target"]), float(r["logit"])) for r in rows}


def load_paper(k: int) -> Tuple[Dict[str, Tuple[str, int, float]], Dict[str, Tuple[str, int, float]]]:
    cnn = {
        sample_key(r["sample_path"]): (r["subject_id"], int(r["true_target"]), float(r["logit_rating4"]))
        for r in read_csv(Path(PAPER_CNN)) if int(r["k"]) == k
    }
    svm = {
        sample_key(r["sample_path"]): (r["subject_id"], int(r["target"]), float(r["decision_score"]))
        for r in read_csv(Path(PAPER_SVM.format(k=k)))
    }
    return cnn, svm


def to_metrics(pred: Dict[str, Tuple[str, int, float]]) -> Dict[str, Tuple[float, float]]:
    keys = sorted(pred)
    subjects = [pred[k][0] for k in keys]
    y = np.array([pred[k][1] for k in keys])
    score = np.array([pred[k][2] for k in keys])
    return per_participant(subjects, y, score)


def sign_flip_p(diff: np.ndarray, n_flips: int = 100_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    observed = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_flips, len(diff)))
    null = np.abs((signs * diff).mean(axis=1))
    return float((np.sum(null >= observed - 1e-12) + 1) / (n_flips + 1))


def compare(a: Dict[str, Tuple[float, float]], b: Dict[str, Tuple[float, float]]) -> dict:
    subjects = sorted(set(a) & set(b))
    diff = np.array([a[s][0] - b[s][0] for s in subjects])
    return {
        "n": len(subjects),
        "mean_diff_pp": float(100 * diff.mean()),
        "improved": int(np.sum(diff > 0)),
        "sign_flip_p": sign_flip_p(diff),
    }


def summarize(name: str, m: Dict[str, Tuple[float, float]]) -> dict:
    ba = np.array([v[0] for v in m.values()])
    auc = np.array([v[1] for v in m.values()])
    return {
        "name": name,
        "participants": len(m),
        "ba_mean": float(100 * np.nanmean(ba)),
        "ba_sd": float(100 * np.nanstd(ba, ddof=1)),
        "auc_mean": float(100 * np.nanmean(auc)),
        "above_50": int(np.sum(ba > 0.5)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--ensemble", action="append", default=[], help="NAME=run_dir1,run_dir2,...")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    paper_cnn, paper_svm = load_paper(args.k)
    ref = {"paper CNN": to_metrics(paper_cnn), "paper SVM": to_metrics(paper_svm)}
    entries: List[Tuple[str, Dict[str, Tuple[str, int, float]]]] = []
    for run in args.runs:
        run_dir = Path(run)
        config = json.loads((run_dir / "run_config.json").read_text())
        entries.append((config.get("run_name", run_dir.name), load_run(run_dir)))
    for spec in args.ensemble:
        name, dirs = spec.split("=", 1)
        members = [load_run(Path(d)) for d in dirs.split(",") if d.strip()]
        common = set.intersection(*(set(m) for m in members))
        entries.append((name, {k: (members[0][k][0], members[0][k][1], float(np.mean([m[k][2] for m in members])))
                               for k in common}))

    rows = [summarize(n, m) for n, m in ref.items()]
    for name, pred in entries:
        missing = len(set(paper_cnn) - set(pred))
        m = to_metrics(pred)
        row = summarize(name, m)
        row["samples"] = len(pred)
        row["missing_vs_paper"] = missing
        row["vs_paper_cnn"] = compare(m, ref["paper CNN"])
        row["vs_paper_svm"] = compare(m, ref["paper SVM"])
        rows.append(row)

    header = f"{'name':34s} {'BA mean±SD':>14s} {'AUC':>6s} {'>50%':>5s} {'Δ vs CNN (p)':>17s} {'Δ vs SVM (p)':>17s}"
    print(f"k={args.k}\n{header}")
    for r in rows:
        line = f"{r['name']:34s} {r['ba_mean']:6.2f}±{r['ba_sd']:5.2f} {r['auc_mean']:6.2f} {r['above_50']:2d}/{r['participants']:<2d}"
        if "vs_paper_cnn" in r:
            c, s = r["vs_paper_cnn"], r["vs_paper_svm"]
            line += f" {c['mean_diff_pp']:+6.2f} ({c['sign_flip_p']:.3f})  {s['mean_diff_pp']:+6.2f} ({s['sign_flip_p']:.3f})"
            if r["missing_vs_paper"]:
                line += f"  [incomplete: {r['missing_vs_paper']} paper samples missing]"
        print(line)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        print(f"\nreport: {out / 'report.json'}")


if __name__ == "__main__":
    main()
