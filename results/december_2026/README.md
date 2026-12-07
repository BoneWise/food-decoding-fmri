# December 2026 results

Compact result tables behind the December 2026 manuscript draft
(PDF to be added to `paper/`). They replace the CNN
numbers and the Figure 4 attribution analysis of the October 2026 preprint
(`paper/main.pdf`); the superseded November draft still used the earlier CNN
and attribution analysis. The October 2026 preprint bundle in
`results/reference/` is unchanged; the SVM, granularity, GLM and searchlight
results there are still the ones the December draft reports.

What changed relative to the October 2026 preprint:

- **CNN.** The earlier CNN (`paper_cnn` or "paper CNN" in these tables) is
  replaced by the pre-specified `05` configuration of `foodpref.cnn_v2`
  (`configs/cnn_v2/k06_05_ABDEF_wide.json`), trained separately at k = 1, 3 and 6
  on the same inputs and participant folds.
- **Zero-shot transfer.** New relative to the October preprint (the November
  draft first reported it with the earlier CNN): frozen SVM and `05` CNN decoders
  score the independent OpenNeuro ds007693 dataset without retraining.
- **Layer-CAM.** Recomputed from the `05` k = 6 model (correctly classified held-out
  inputs, group-first normalization, 112 Harvard-Oxford ROIs). Figure 4A-B shows
  the highest 20% of participant-consistency t values. A TFCE-FWE run is kept as
  supplementary material; it is not reported in the manuscript.
- **Forward pattern.** The SVM forward pattern is now the participant-level Haufe
  pattern (computed within each held-out participant's test inputs), replacing the
  training-set pattern of the October preprint.

No beta images, masks, model weights, feature matrices, per-trial predictions,
per-image ratings or stimulus identities are included. Every file is a summary
table copied from the analysis outputs, except `zero_shot/endpoint_counts.csv`
(per-participant label counts derived for this update) and `readme_values.csv`
(an index of the numbers in the top-level READMEs);
`docs/december-2026-provenance.csv` records the source path and source SHA-256
of each copied file. Only `layercam/tfce_summary.json` was modified
(machine-specific paths removed from two command strings). How to rerun the
analyses is described in `docs/december-2026-update.md`.

Conventions: training dataset = OpenNeuro ds007267 (30 participants in decoding,
`sub-016` excluded); independent dataset = OpenNeuro ds007693 (52 participants,
single trials, quartile labels). BA = balanced accuracy, computed within each
participant and then averaged over participants; SD is the sample SD across
participants. "Low" = rating 1 / class 0, "high" = rating 4 / class 1.

## Files

| File | Manuscript | Content | Produced by |
|---|---|---|---|
| `table1/primary_metrics.csv` | Table 1 (training rows); Results "Cross-participant decoding performance" | Participant-mean BA, SD, bootstrap 95% CI (100,000 resamples), one-sided t test against 50%, pooled BA, mean AUC, for `svm`, `05_cnn` and the earlier CNN of the October preprint (`paper_cnn`), k = 1, 3, 6 | `analyses/cnn05/table1_trained05.py` |
| `table1/primary_paired.csv` | Results, SVM minus CNN | Paired SVM minus CNN differences (t test and sign-flip p) | same |
| `table1/primary_cross_k.csv` | Results, CNN across k | Paired CNN differences between k (Holm over three contrasts) | same |
| `table1/participant_metrics.csv` | Table 1 (per participant) | Per-participant BA and AUC with low/high input counts; models `svm`, `05_cnn`, `paper_cnn`; cohorts `primary` and `sensitivity` | same |
| `table1/sensitivity_*.csv` | not in the manuscript (supplementary) | Same tables after excluding participants with two or fewer test inputs in a class (`sensitivity_exclusions.csv` lists them) | same |
| `table1/v5_replay_check.json` | (check) | Replay check: the script reproduces the earlier CNN numbers of the October preprint before writing | same |
| `zero_shot/four_tests_holm.csv` | Table 1 (independent-dataset rows); Results, zero-shot transfer | Group BA, two-sided t test against 0.5, AUC, fraction predicted high, Spearman with bids, Holm over the four tests reported in the manuscript (SVM k = 1, SVM k = 6 seed 42, `05` CNN k = 1 and k = 6; see Notes) | `analyses/cnn05/zero_shot_summary.py` (three models) and a Holm step over four models (see docs) |
| `zero_shot/participant_metrics_svm_k1.csv` | Table 1, independent k = 1, SVM | Per-participant BA, AUC, fraction predicted high, Spearman with bids | `analyses/cnn05/zero_shot_summary.py` from `analyses/external_zero_shot/` scores |
| `zero_shot/participant_metrics_svm_k6_s42.csv` | Table 1, independent k = 6, SVM | Same, SVM trained at k = 6 (grouping seed 42, fixed k = 1 partition) | same |
| `zero_shot/participant_metrics_cnn05_k1.csv`, `group_metrics_cnn05_k1.csv` | Table 1, independent k = 1, CNN | Same, `05` CNN trained at k = 1 (10-fold ensemble) | `analyses/cnn05/zero_shot_trained05.py` |
| `zero_shot/participant_metrics_cnn05_k6.csv`, `group_metrics_cnn05_k6.csv` | Table 1, independent k = 6, CNN | Same, `05` CNN trained at k = 6 | `analyses/cnn05/zero_shot_v2.py score --k 6` |
| `zero_shot/endpoint_counts.csv` | Table 1, independent-dataset low/high and input counts | Per participant: single trials labelled low and high (bottom and top quartiles of run-demeaned bids). Counts only; no foods or bids | Derived for this update by counting the k = 1 rows per class in the per-participant zero-shot score files (not distributed); totals 1,440/1,437 equal the endpoint-count check in `analyses/cnn05/verify_zero_trained05.py` |
| `zero_shot/*_cnn05_k3_supplementary.csv` | not in the manuscript | `05` CNN trained at k = 3; supplementary, outside the Holm family | `analyses/cnn05/zero_shot_trained05.py` |
| `layercam/layercam_all_rois.csv` | Figure 4C-D (Layer-CAM axis); Table 2 values | Mean Layer-CAM per ROI and class (whole-brain mean = 1), 112 ROIs x 2 classes | `analyses/cnn05/layercam_v2.py`, `analyses.layercam.regional_means`, `analyses/cnn05/region_tables.py` |
| `layercam/layercam_macroregions.csv` | Results "Layer-CAM attribution across regions"; Table 2 | Five macroregions, voxel-weighted | same |
| `layercam/layercam_top5_rois.csv`, `layercam_whole_brain_means.csv` | Results; normalization | Top five ROIs per macroregion and class; whole-brain denominators | same |
| `layercam/group_summary.json` | Results, Layer-CAM | Correct inputs and contributing participants per class; correlation of the two class maps | `analyses/cnn05/region_tables.py` |
| `layercam/participant_tests_vs_whole_brain_mean.csv` | Methods/Results, participant-level tests | Each class against 1 (two-sided sign flips, 100,000 flips, Holm within family) | `analyses/cnn05/s4_participant_tests_v2.py` |
| `layercam/participant_tests_high_minus_low.csv` | Table 2 (parenthesized class differences); Results | Paired high minus low, 25 participants. `family` keeps the older labels: "Figure 4" = five macroregions, "Figure 5" = ten selected ROIs | same |
| `layercam/participant_tests_run_info.json` | (check) | Seeds, flip counts, contributor counts, ROI validation | same |
| `layercam/tfce_summary.json` | Figure 4A-B display range only; the TFCE-FWE result is supplementary | FSL randomise TFCE-FWE summary per class (5,000 permutations, seed 42), masked t range and the top-20% display threshold used in Figure 4A-B. Every mask voxel (222,479) passed in both classes, so the manuscript does not report this test | `analyses/cnn05/run_tfce.py` |
| `agreement/regions_participant_x_05.csv` | Figure 4C-D; Results "Comparison with the SVM forward pattern" | 112 ROIs: participant-level forward pattern mean \|z\| (`absz`) and signed mean z (`z`, + = higher BOLD for higher value), `05` Layer-CAM low/high/mean, ranks and top-20 category | `analyses/haufe_participant/prep_fig4cd_participant_05.py` |
| `agreement/summary.json` | Figure 4C-D; Results | Spearman rho and p, top-20 overlap, hypergeometric P, category lists, per-ROI surface vertex counts used for the Figure 4C labels | same |
| `agreement/forward_pattern_participant_group_summary.json` | Methods, forward patterns (supporting) | Voxel-wise one-sample t of the participant-level patterns, FWE thresholds, correlations with the training-set pattern of the October preprint (`fig4d`) | `analyses/haufe_participant/b02_group.py` |
| `agreement/testpooled_variant_summary.json` | not in the manuscript | Alternative variant: forward pattern from test inputs pooled across participants, compared with the same `05` Layer-CAM. The docstrings of `c03` and `c04` predate the December decision; their "final" and "paper" wording refers to the superseded choice of 18 November 2026 | `analyses/cnn05/c03_test_pooled_regions.py`, `c04_final_summary.py`, `agreement_summary.py` |
| `cnn_configurations/k06_configuration_report.json` | Methods, CNN (supporting) | All completed pre-specified k = 6 configurations of `configs/cnn_v2/` (stage G: seeds 42–44 of the planned 42–46; see Notes) with participant BA and paired comparisons against the earlier CNN ("paper CNN") and the SVM | `foodpref.cnn_v2_report` |
| `readme_values.csv` | (index) | Every number in the top-level `README.md` and `README.zh-CN.md`: value as written, meaning, source file and selector | Written for this update |

## Notes

- `zero_shot/four_tests_holm.csv` contains the SVM k = 6 decoder fitted on the
  fixed k = 1 participant partition (grouping seed 42). The k = 6 SVM of Table 1
  (k = 6 partition) has no saved weights, so the independent-dataset row uses
  this fit.
- The forward-pattern columns of `agreement/regions_participant_x_05.csv` come
  from `regions_match_k6_testset.csv` (`analyses/cnn05/c01_regions_testset.py`
  applied to the participant-level mean pattern from
  `analyses/haufe_participant/b02_group.py`). The Layer-CAM columns equal
  `layercam/layercam_all_rois.csv` exactly (checked: maximum absolute difference 0).
- `agreement/testpooled_variant_summary.json` gives the same agreement statistics
  for an alternative forward-pattern definition (test inputs pooled across
  participants). The manuscript uses the participant-level pattern.
- `zero_shot/four_tests_holm.csv` holds the four single-trial tests reported in
  the manuscript, with Holm correction across these four.
- Stage G (`k06_07_full_G_tta`) was pre-specified with seeds 42–46. Seeds 42–44
  completed and are reported, with their ensemble `G_3seeds_42-44`; seed 45
  stopped after five of ten folds and seed 46 was not run. Stage G is not the
  manuscript's CNN, which is `k06_05_ABDEF_wide` (and its k = 1 and k = 3
  counterparts).
- The k = 6 SVM of Table 1 (63.33%) and the k = 6 SVM refitted on the k = 1
  participant partition (grouping seed 42; 63.77% in
  `results/reference/granularity/svm_k_by_seed.csv`) are different fits with
  different folds.
