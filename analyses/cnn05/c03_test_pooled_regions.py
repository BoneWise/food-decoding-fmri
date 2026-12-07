# Source: outputs/svm-forward-participant-20261118/code/cloud/c03_test_pooled_regions.py. Select input Layer-CAM table and local c01 script; use the requested output directory for c01 initialization.
"""c03: a23 regional comparison for the TEST-SET POOLED forward pattern (30 held-out participants' test inputs pooled,
each scored by the fold that held it out; Haufe pattern over all pooled inputs; per grouping 42-46, each z-scored,
averaged, z-scored, as a23). Exact FSL atlas. Writes regions_match_k6_testpooled.csv/.json.
Usage: python c03_test_pooled_regions.py <upload_root> <out_dir> <fsl atlases dir>"""
import sys, json, csv
from pathlib import Path
import numpy as np
from scipy import stats
UP, OUT, FSL = sys.argv[1], Path(sys.argv[2]), sys.argv[3]; OUT.mkdir(parents=True, exist_ok=True)
sys.argv = ["c01", UP, str(OUT), FSL]
src = Path(__file__).with_name("c01_regions_testset.py").read_text().split("# validation")[0]
ns = {"__file__": str(Path(__file__).with_name("c01_regions_testset.py"))}; exec(src, ns)
table, SF, z, AG = ns["table"], ns["SF"], ns["z"], ns["AG"]
paper = {r["roi"]: r for r in csv.DictReader(open(AG / "results_summary/regions_match_k6.csv"))}
res = {}
for key in ("total", "within", "between"):
    rows = table(z(np.load(SF / f"test_pooled_{key}_x5.npy").astype(np.float64)))
    for r in rows:
        r["category"] = "both" if r["rank_svm"] <= 20 and r["rank_cam"] <= 20 else "svm" if r["rank_svm"] <= 20 else "cnn" if r["rank_cam"] <= 20 else ""
    a = np.array([r["absz"] for r in rows]); l = np.array([r["lc_mean"] for r in rows]); pa = np.array([float(paper[r["roi"]]["absz"]) for r in rows])
    both = sorted([r for r in rows if r["category"] == "both"], key=lambda r: r["rank_svm"] + r["rank_cam"])
    res[key] = dict(spearman_layercam=float(stats.spearmanr(a, l).correlation), top20_overlap=len(both),
                    p_hypergeom=float(stats.hypergeom.sf(len(both) - 1, len(rows), 20, 20)),
                    spearman_with_paper_ranking=float(stats.spearmanr(a, pa).correlation),
                    occipital_in_top20=sum(r["group"] == "Occipital" for r in rows if r["rank_svm"] <= 20),
                    shared=[(r["roi"], r["rank_svm"], r["rank_cam"]) for r in both],
                    forward_only=[(r["roi"], r["rank_svm"], round(r["z"], 2)) for r in sorted(rows, key=lambda r: r["rank_svm"]) if r["category"] == "svm"])
    if key == "total":
        with open(OUT / "regions_match_k6_testpooled.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        tot_rows = rows
        res[key]["whole_brain_mean_absz"] = float(np.abs(z(np.load(SF / "test_pooled_total_x5.npy").astype(np.float64))).mean())
json.dump(res, open(OUT / "regions_match_k6_testpooled.json", "w"), indent=1)
for k, v in res.items():
    print(f"{k:8s} rho {v['spearman_layercam']:.3f}  shared {v['top20_overlap']} (P {v['p_hypergeom']:.3g})  occipital in top20 {v['occipital_in_top20']}  rho with paper ranking {v['spearman_with_paper_ranking']:.3f}")
print("\nshared (total):", res["total"]["shared"])
print("\nforward only (total):", res["total"]["forward_only"])
print("\npaper shared set vs pooled shared set:", sorted(set(n for n, *_ in res['total']['shared']) ^ set(n for n, r in paper.items() if int(r['rank_svm']) <= 20 and int(r['rank_cam']) <= 20)))
print("\nsigned z (total) vs paper z:")
for n in ["Right Parahippocampal Gyrus, posterior division", "Right Cingulate Gyrus, posterior division", "Left Cingulate Gyrus, posterior division", "Left Precuneous Cortex",
          "Left Left Accumbens", "Right Right Accumbens", "Left Left Caudate", "Right Right Caudate", "Left Cingulate Gyrus, anterior division", "Left Left Thalamus",
          "Left Intracalcarine Cortex", "Right Intracalcarine Cortex", "Left Supracalcarine Cortex", "Right Supracalcarine Cortex", "Left Cuneal Cortex", "Right Cuneal Cortex",
          "Left Lingual Gyrus", "Right Lingual Gyrus", "Left Occipital Pole", "Right Occipital Pole", "Left Frontal Medial Cortex", "Right Frontal Medial Cortex",
          "Left Paracingulate Gyrus", "Right Paracingulate Gyrus", "Right Right Pallidum", "Right Right Putamen", "Right Insular Cortex", "Right Right Thalamus", "Right Precuneous Cortex"]:
    r = next(r for r in tot_rows if r["roi"] == n)
    print(f"  {n[:46]:46s} z {r['z']:+.2f} (paper {float(paper[n]['z']):+.2f})  rank {r['rank_svm']:3d} (paper {int(paper[n]['rank_svm']):3d})  cam {r['rank_cam']:3d}")
