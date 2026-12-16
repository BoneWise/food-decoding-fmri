# December 2026 update: 05 CNN, zero-shot transfer and participant-level attribution

The December 2026 manuscript draft (`paper/preprint_2026-12.pdf`)
changes three analyses relative to the October 2026 preprint (`paper/main.pdf`,
reference bundle `results/reference/`). The superseded November draft still used
the earlier CNN and attribution analysis of the preprint.

1. **CNN.** The 3D CNN of Table 1 is the pre-specified `05` configuration of
   `foodpref.cnn_v2` (`configs/cnn_v2/k06_05_ABDEF_wide.json`): channels 16/32/64,
   1x1x1 convolution to four channels before a single logit, AdamW (lr 3e-4,
   weight decay 0.05, one warmup epoch then cosine decay to 10%), label smoothing
   0.1, Dropout3d 0.2, gradient clipping 1, 20 fixed epochs with weight averaging
   over epochs 11-20, participant x class balanced sampling (cap 5), the SVM
   common mask, and shift / smoothing / noise / same-participant same-rating mixing
   augmentation, seed 42. It is trained separately at k = 1, 3 and 6 with the
   fixed participant folds of `configs/decoding/`.
2. **Zero-shot transfer.** The frozen k = 1 and k = 6 models (SVM and `05` CNN)
   score the independent OpenNeuro ds007693 food-bidding dataset without retraining.
   This is new relative to the October preprint; the November draft first reported
   it with the earlier CNN.
3. **Attribution.** Layer-CAM is recomputed from the `05` k = 6 model, and the SVM
   forward pattern is now computed within each held-out participant
   (participant-level Haufe pattern) before averaging.

The SVM, averaging-granularity, GLM and searchlight analyses are unchanged; see
`docs/analysis-entrypoints.md`. The resulting summary tables are in
`results/december_2026/` (see its README for the mapping to the manuscript).
`docs/december-2026-provenance.csv` lists the source and SHA-256 of every file
added in this update.

## Code

| Location | Role |
|---|---|
| `src/foodpref/cnn_v2.py` | CNN trainer with switchable model and recipe (`FMRIConvNetV2`); no inner validation, no checkpoint selection |
| `src/foodpref/cnn_v2_report.py` | Run acceptance and participant metrics; configuration comparison |
| `configs/cnn_v2/` | The pre-specified k = 6 configurations (`k06_00`-`k06_07`) and the `05` configuration at k = 1 and 3 |
| `scripts/*cnn_v2*.sh` | Batch runners for the configurations (retry once, then skip) |
| `tests/test_cnn_v2.py` | Unit tests of the trainer (need torch) |
| `analyses/cnn05/` | Analyses of the `05` runs: Table 1 statistics, zero-shot scoring, Layer-CAM, regional tables, participant-level Layer-CAM tests, TFCE, ROI comparison with the forward pattern |
| `analyses/external_zero_shot/` | Frozen-model scoring of ds007693 (NumPy CNN re-implementation, SVM scoring, quartile labels, groupings) and its summaries |
| `analyses/haufe_participant/` | Participant-level SVM forward patterns, group summary, test-pooled variant, Figure 4C-D table, number check |

Scripts in `analyses/cnn05/` and `analyses/external_zero_shot/` import their
neighbours by file name, so run them as files (`python analyses/cnn05/<script>.py`)
from the repository root with `PYTHONPATH=src:.`.

## Environment

| Variable | Default | Used by |
|---|---|---|
| `FOODPREF_CNN05_ROOT` | `outputs/cnn_v2/pipeline_05` | The `analyses/cnn05/` scripts that define the result root `P` (`table1_*`, `zero_shot_*`, `verify_zero_*`, `region_tables.py`, `agreement_summary.py`). `run_tfce.py`, `c01`, `c03` and `c04` take a root argument and fix the paths below it |
| `FOODPREF_DS007693_BETA_PREFIX` | none (required for scoring) | Prefix of `beta_file` recorded in the ds007693 `beta_index.csv`; it is replaced by the local export directory |
| `FOODPREF_DS007693_EXPORT` | `data/ds007693_lsa_export` | `analyses/external_zero_shot/run_subject.py` (the `analyses/cnn05/zero_shot_*` scripts use `data/ds007693_lsa_export`) |
| `FOODPREF_DS007693_ZERO_SHOT_ROOT` | `outputs/ds007693_zero_shot/zero_shot_20261102` | `analyses/external_zero_shot/run_subject.py`, `analyses/external_zero_shot/summarize.py` |
| `FOODPREF_DS007693_SVM_K6_ROOT` | `outputs/ds007693_zero_shot_svm_k6_20261118` | `analyses/external_zero_shot/common_k6.py` |
| `FOODPREF_PROJECT_ROOT` | `.` | `analyses/external_zero_shot/` scripts that read training-dataset runs |
| `FOODPREF_SVM_FORWARD_ROOT` | `outputs/svm-forward-participant-20261118` | `analyses/haufe_participant/b01_participant_haufe.py`, `b02_group.py`, `b04_test_pooled.py` |
| `FOODPREF_GRANULARITY_ROOT` | `$FOODPREF_ANALYSIS_OUTPUT_ROOT/granularity` in `analyses/granularity/common.py`; `outputs/analyses/granularity` in `b02_group.py` | `analyses/granularity/common.py` (and through it `analyses/haufe_participant/b01_participant_haufe.py` and `b04_test_pooled.py`), `analyses/haufe_participant/b02_group.py` |
| `FSLDIR`, `FOODPREF_ATLAS_ROOT` | see `docs/analysis-entrypoints.md` | randomise and Harvard-Oxford atlases; `analyses/cnn05/env.sh` sets `ATLAS` from them |

The environment variables relocate only part of each chain:

- Set `FOODPREF_GRANULARITY_ROOT=outputs/averaging-granularity-20261020` (or link
  one directory to the other). `b01`, `b02` and `b04` then read the same
  granularity outputs as `analyses/cnn05/c01_regions_testset.py`, `c03` and `c04`,
  `analyses/external_zero_shot/run_subject.py`, `validate_cnn.py`,
  `validate_svm.py` and `common_k6.py`, which fix
  `outputs/averaging-granularity-20261020/`.
- The ds007693 and `pipeline_05` roots are only partly configurable.
  `analyses/external_zero_shot/common_k6.py` and the `FROZEN` path of the
  `analyses/cnn05/` zero-shot scripts fix
  `outputs/ds007693_zero_shot/zero_shot_20261102/`, and `run_tfce.py` fixes
  `outputs/cnn_v2/pipeline_05/layercam_k06/`. Keep the default locations.

`analyses/cnn05/env.sh` (source it from the repository root) sets the variables
used during the original runs, including the run-directory names `RUN6`
(05 k = 6) and `PAPER6` (earlier CNN of the October preprint). Replace them with
your own run directories. `ATLAS` is `$FOODPREF_ATLAS_ROOT`, else
`$FSLDIR/data/atlases`; the original runs used an undistributed copy of the same
FSL atlases. A few scripts keep relative paths of the original working directory
(`outputs/averaging-granularity-20261020/`,
`outputs/svm-forward-participant-20261118/`,
`outputs/ds007693_zero_shot/zero_shot_20261102/`,
`outputs/cnn_v2/runs/20261122_141916_k06_05_ABDEF_wide/`, the earlier CNN runs
under `experiments/`); create these directories or links when rerunning.

## Inputs that are not distributed

- Single-trial and merged beta maps of the training dataset, the individual brain
  masks and `beta_index.csv` files (`data/derived/...`; see `docs/data.md`).
- The ds007693 single-trial LSA export (fMRIPrep 25.2.3 and the original LSA
  script, TR 1.5 s; 52 participants, 5,765 image-period single trials).
- All CNN checkpoints (`final.pt`), SVM weights, feature caches and kernels.
- Per-trial zero-shot scores (`per_subject/*.csv`), which list foods and bids.
- Harvard-Oxford atlases (from FSL) and fsLR 32k surfaces (Connectome Workbench).

## Run order

All commands run from the repository root.

```bash
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
source analyses/cnn05/env.sh      # P, PY, RUN6, PAPER6, ATLAS; edit run names first
```

### 1. Train the 05 CNN (torch)

```bash
PYTHONPATH=src python -m foodpref.cnn_v2 --config configs/cnn_v2/k06_05_ABDEF_wide.json
PYTHONPATH=src python -m foodpref.cnn_v2 --config configs/cnn_v2/k03_05_ABDEF_wide.json
PYTHONPATH=src python -m foodpref.cnn_v2 --config configs/cnn_v2/k01_05_ABDEF_wide.json
# or: PY=python bash scripts/run_cnn_v2_k03_k01_05.sh
PYTHONPATH=src python -m foodpref.cnn_v2_report --k 6 --runs outputs/cnn_v2/runs/<k06 run> --out $P/reports/k06
```

Each run writes `outputs/cnn_v2/runs/<timestamp>_<name>/` with ten folds,
`oof_predictions.csv` and `summary.json`. The original runs used Apple MPS, so
reruns on other back ends are not bit-identical. Each fold reseeds
(`seed + 1000 * fold`). The k = 1 run was interrupted after fold 5; folds 6-10
were rerun with the same trainer function, configuration and seeds, and the run's
`summary.json` records the source of every fold. The resume orchestration was
machine-specific and is not distributed.

The pre-specified k = 6 configurations are run with
`scripts/run_cnn_v2_k06_overnight.sh` (see `configs/cnn_v2/README.md`); their
comparison is `results/december_2026/cnn_configurations/k06_configuration_report.json`.
Stage G (`k06_07_full_G_tta`) was planned with seeds 42-46; seeds 42-44 completed
and are reported, seed 45 stopped after five folds and seed 46 was not run.

### 2. Table 1, training dataset

```bash
$PY analyses/cnn05/table1_trained05.py --out $P/stats/trained05 \
  --run 6 $RUN6 --run 3 <k03 run> --run 1 <k01 run>
```

Reads the earlier CNN and the SVM out-of-fold predictions from
`results/reference/decoding/`, checks that the earlier CNN numbers of the October
preprint are reproduced (`v5.json`), and writes the primary and sensitivity tables
(`results/december_2026/table1/`). The sensitivity tables are supplementary and
not reported in the manuscript.

### 3. Independent dataset (ds007693), zero-shot

Frozen package (labels, groupings, SVM k = 1 and the earlier CNN scores):

```bash
python analyses/external_zero_shot/validate_cnn.py
python analyses/external_zero_shot/validate_svm.py
python analyses/external_zero_shot/run_subject.py sub-02 sub-03 ...   # 52 participants
python analyses/external_zero_shot/summarize.py
```

SVM trained at k = 6 (fixed k = 1 partition, grouping seeds 42-46; seed 42 is the
model reported in the manuscript). This SVM was added after the original
zero-shot design:

```bash
python analyses/external_zero_shot/validate_svm_k6.py
python analyses/external_zero_shot/score_svm_k6.py <export dir> sub-02 sub-03 ...
python analyses/external_zero_shot/summarize_svm_k6.py
```

`05` CNN (torch, CPU):

```bash
$PY analyses/cnn05/zero_shot_v2.py validate          # replays the earlier CNN scores; writes the gate v6.json
$PY analyses/cnn05/verify_zero_outputs.py v6
$PY analyses/cnn05/zero_shot_v2.py score --k 6 --run $RUN6
$PY analyses/cnn05/verify_zero_outputs.py 05_k06
$PY analyses/cnn05/zero_shot_trained05.py score --k 1 --run <k01 run> --out $P/zero_shot/trained05/k01
$PY analyses/cnn05/verify_zero_trained05.py 05_k01
$PY analyses/cnn05/zero_shot_summary.py
```

Labels are quartiles of run-demeaned bids within each participant (bottom 25% low,
top 25% high); only single trials are scored. Each model's ten fold models are
averaged (CNN: mean probability, threshold 0.5; SVM: mean decision value,
threshold 0). `zero_shot_summary.py` writes the SVM participant metrics and a
three-model table; the Holm correction over the four tests reported in the
manuscript (SVM k = 1, SVM k = 6 seed 42, `05` CNN k = 1 and k = 6) was applied to
the four `ba_p` values with `holm()` from `table1_stats.py` by an orchestration
script that is not distributed. Its output is
`results/december_2026/zero_shot/four_tests_holm.csv`. The original zero-shot
design fixed a different Holm family of nine tests (SVM k = 1 and the earlier CNN
at k = 1 and 6, each at test k = 1, 3 and 6); the four-test family was defined
afterwards (see `results/december_2026/README.md`).

`analyses/external_zero_shot/npcnn.py` reads `final.pt` checkpoints without torch.
Its `load_pt` uses a restricted unpickler that still resolves every Python builtin,
so it is not safe for untrusted files: load only checkpoints you trained yourself.

### 4. Layer-CAM, regional tables, participant tests and TFCE (k = 6)

```bash
$PY analyses/cnn05/layercam_v2.py --run-dir $RUN6 --output-dir $P/layercam_k06 \
  --fold-assignments configs/decoding/fold_assignments_k06.json \
  --beta-index-csv data/derived/merged/k06_seed42/beta_index.csv \
  --models-root data/derived/merged/k06_seed42/models \
  --brain-mask-root data/derived/cache/masks \
  --fsl-atlas-root $ATLAS --device cpu --skip-randomise
$PY -m analyses.layercam.regional_means --layercam-dir $P/layercam_k06 --output-dir $P/regions
$PY analyses/cnn05/region_tables.py
mkdir -p $P/regions/participant_tests_trained05
S4_OUTPUT=$P/regions/participant_tests_trained05 S4_LAYER_CAM=$P/layercam_k06 \
S4_LAYER_CAM_TABLE=$P/regions/tables/layercam_all_rois.csv \
  $PY analyses/cnn05/s4_participant_tests_v2.py --atlas-root $ATLAS --expect 27 28 25
$PY analyses/cnn05/run_tfce.py . "$FSLDIR" 5000
```

The `layercam_v2.py` options are reconstructed from the saved run summary
(CPU, batch size 4, `final.pt`, k = 6 merged inputs, fold assignments of
`configs/decoding/`, randomise skipped because TFCE was run separately by
`run_tfce.py`); the original command line was not saved. `--expect` holds the
numbers of participants with correct low, high and both-class inputs (27, 28, 25).
`region_tables.py` writes the tables in the schema of
`results/reference/tables/` and checks the held-out predictions against the run's
`oof_predictions.csv`. The TFCE-FWE result of `run_tfce.py` is supplementary
(every mask voxel passed in both classes); the manuscript uses only the top-20%
display threshold of its t maps for Figure 4A-B.

### 5. Participant-level SVM forward pattern and Figure 4C-D

Requires the averaging-granularity outputs (`analyses/granularity/`: cache,
`results/k06_seed{42..46}/fit_k01/` with predictions, weights and `haufe_mean.npy`,
`results/k06_seed42/fit_k06/`, and `results_summary/regions_match_k6.csv`), with
`FOODPREF_GRANULARITY_ROOT` set as described under Environment. The steps run in
the order 5a, section 6 (which writes the Layer-CAM join table), 5b, 5c.

#### 5a. Participant-level pattern and its ROI table

```bash
for s in 42 43 44 45 46; do python analyses/haufe_participant/b01_participant_haufe.py fit_k01 $s; done
python analyses/haufe_participant/b01_participant_haufe.py fit_k06 42
python analyses/haufe_participant/b02_group.py
LAYER_CAM_TABLE=$P/regions/tables/layercam_all_rois.csv \
  python analyses/cnn05/c01_regions_testset.py . outputs/svm-forward-participant-20261118/results $ATLAS
```

`b01` computes, for each held-out participant p, the Haufe pattern
a_p = X_p^T (s_p - mean s_p) / sum (s_p - mean s_p)^2 on p's own k = 6 test inputs
with the decision scores of the fold that held p out (all test inputs, correct and
incorrect). `b02` averages each participant's pattern over the five groupings and
the participants equally (`mean_pattern_k01x5.npy`); `c01` z-scores it and
summarizes it in 112 Harvard-Oxford ROIs (FSL maxprob thr25 2 mm, split at x = 0,
at least 30 feature voxels), writing `regions_match_k6_testset.csv`. Pass the FSL
atlas directory as the third argument; the fallback atlas copies are not
distributed. `c01` expects `outputs/averaging-granularity-20261020/` under its
first argument (`cache/feature_mask.npy`, `inputs/group_mask_intersection.nii.gz`,
which has the grid of `results/reference/decoding/masks/svm_common_mask.nii.gz`,
and `results_summary/regions_match_k6.csv`).

#### 5b. Layer-CAM join table (`$P/agreement/roi_comparison.csv`)

`prep_fig4cd_participant_05.py` takes its Layer-CAM columns from
`$P/agreement/roi_comparison.csv`. `analyses/cnn05/agreement_summary.py` writes this
file at the end of the test-pooled chain, so run section 6 before 5c.
`agreement_summary.py` also reads, and asserts against,
`outputs/svm-forward-participant-20261118/results/regions_match_k6_testpooled.csv`.
That file is a frozen output of an earlier `c03` run against the Layer-CAM table of
the earlier CNN (the `old_lc_*` columns of `roi_comparison.csv`); it is not
distributed, and no step documented here produces it.

Without it, build `roi_comparison.csv` directly. `prep_fig4cd_participant_05.py`
uses only its columns `roi`, `group`, `voxels`, `lc_low`, `lc_high` and `lc_mean`:

- `roi`, `group` and `voxels` from `regions_match_k6_testset.csv` (5a; the script
  asserts that both tables agree on them);
- `lc_low` and `lc_high` from `mean_layercam_whole_brain_1` of
  `layercam_all_rois.csv` (step 4; join on `roi_name`, rating 1 and rating 4), and
  `lc_mean` as their mean.

These values equal those of the original file: the Layer-CAM columns of
`results/december_2026/agreement/regions_participant_x_05.csv` match
`results/december_2026/layercam/layercam_all_rois.csv`.

#### 5c. Figure 4C-D table and number check

```bash
python analyses/haufe_participant/prep_fig4cd_participant_05.py . outputs/fig3_fig4_workbench_20261128/fig4CD
python analyses/haufe_participant/verify_numbers_20261201.py
```

`prep_fig4cd_participant_05.py` writes `regions_participant_x_05.csv` first and
`summary.json` only after the surface-label step. That step reads two fixed paths
under the first argument, neither of which is distributed:

- the FSL atlases at `outputs/svm-forward-participant-20261118/inputs/fsl_atlases/`
  (the layout of `$FSLDIR/data/atlases`; link that directory there);
- the fsLR 32k midthickness surfaces
  `tpl-fsLR_den-32k_hemi-{L,R}_midthickness.surf.gii` in
  `experiments/searchlight_mvpa1/WORKBENCH/searchlight_rating4_vs_rating1_ses3fold_n30_cluster_p001_cluster_fwe/surfaces/`.

`verify_numbers_20261201.py` recomputes the Spearman correlation, the top-20
overlap and the hypergeometric P from
`outputs/fig3_fig4_workbench_20261128/fig4CD/regions_participant_x_05.csv`
(relative to the repository root). To check the distributed table without other
inputs, copy or link `results/december_2026/agreement/regions_participant_x_05.csv`
to that path; the script then prints rho 0.3485, 8 shared ROIs and P 0.0086. Its
last block needs the per-participant patterns written by `b01` (not distributed);
without them it prints `participants 0` and NaN instead of failing.

### 6. Test-pooled forward pattern (superseded variant; writes the Layer-CAM join table)

```bash
for s in 42 43 44 45 46; do python analyses/haufe_participant/b04_test_pooled.py $s; done
# test_pooled_{total,within,between}_x5.npy = z(mean over seeds of z(test_pooled_seed<s>.npz[key]))
LAYER_CAM_TABLE=$P/regions/tables/layercam_all_rois.csv \
  python analyses/cnn05/c03_test_pooled_regions.py . $P/agreement $ATLAS
python analyses/cnn05/c04_final_summary.py . $P/agreement
python analyses/cnn05/agreement_summary.py    # needs the frozen regions_match_k6_testpooled.csv (see 5b)
```

The step that combined the five seeds into the `_x5` arrays was not saved as a
script. The definition above reproduces the saved arrays to within 5e-7
(float32 rounding).

The December draft uses the participant-level pattern of section 5. The
test-pooled variant is kept as `results/december_2026/agreement/testpooled_variant_summary.json`.

## Not distributed

- One-off orchestration and recovery scripts with machine-specific paths or
  non-English report text: the batch follow-up and report builders, the k = 1
  resume, input staging, an MPS probe, and replay checks against the earlier CNN
  runs of the October preprint.
- An analysis that trains only at k = 6 and tests at k = 1/3/6 (not in the
  December draft).
- Cloud rendering scripts for surface previews, the supplementary forward-pattern
  variants (training-score, correct-only, split-half) and ds007693 speed tests.
- Analysis notes, logs and run receipts.
