# cnn_v2: pre-specified k=6 ablation

Code: `src/foodpref/cnn_v2.py` (training), `src/foodpref/cnn_v2_report.py` (summary and
comparison). The diagnosis notes behind these switches are not distributed.

Fixed for every configuration: the paper's k=6 inputs (1,147 maps, 30 participants), labels
and ten participant folds (`configs/decoding/fold_assignments_k06.json`). There is no inner
validation and no checkpoint or epoch selection; each run trains for its fixed number of
epochs and scores the held-out participants once. All configurations below were written
before any of them was run, and every completed run is reported. Stage G was planned with
seeds 42–46; seeds 42–44 completed, seed 45 stopped after five folds and seed 46 was not run.

| Config | Change (cumulative unless noted) |
|---|---|
| `k06_00_paper` | Paper configuration re-run on this machine (MPS baseline) |
| `k06_01_A_readout` | A: 1×1×1 conv to 4 channels + single linear readout |
| `k06_02_AB_recipe` | B: AdamW lr 3e-4, wd 0.05; warmup 1 epoch + cosine to 10%; label smoothing 0.1; Dropout3d 0.2; grad clip 1; 20 epochs; SWA over epochs 11–20 |
| `k06_03_ABD_subject` | D: participant × class balanced sampling (cap 5); SVM common mask |
| `k06_04_ABDE_aug` | E: shift ≤ 2 voxels, smoothing σ ~ U(0, 1) voxel, noise SD 0.1, same-participant same-rating mixing (p = 0.5) |
| `k06_05_ABDEF_wide` | F: channels 16/32/64 — pre-specified final configuration |
| `k06_06_ABDE_groupnorm` | Side branch (not cumulative): `k06_04` with GroupNorm |
| `k06_07_full_G_tta` | G: `k06_05` + test-time ±1-voxel shift averaging; seeds 42–46, logits averaged |

Commands (repository root; `PY` = a Python with torch, nibabel, numpy):

```bash
# unattended: smoke -> k06_00..06 -> stage G; failed configs are retried once, then skipped
mkdir -p outputs/cnn_v2/logs
nohup caffeinate -ims env PY=... bash scripts/run_cnn_v2_k06_overnight.sh \
    > outputs/cnn_v2/logs/overnight_master.log 2>&1 &
cat outputs/cnn_v2/logs/status.tsv               # per-config result and log path

PY=... bash scripts/smoke_cnn_v2.sh              # fold 1, 2 epochs per config (outputs/cnn_v2/smoke/)
PY=... bash scripts/run_cnn_v2_k06_ablation.sh   # k06_00–06 (START=03 resumes from k06_03)
PY=... bash scripts/run_cnn_v2_k06_G.sh          # stage G, seeds 42–46
PYTHONPATH=src $PY -m foodpref.cnn_v2_report --k 6 --runs outputs/cnn_v2/runs/<run> ... \
    --ensemble G=<seed42_run>,<seed43_run>,... --out outputs/cnn_v2/reports/k06
PYTHONPATH=src $PY -m pytest -q tests/test_cnn_v2.py
```

With default arguments `FMRIConvNetV2` has the same layers, parameter names and shapes as
the paper's `FMRIConvNet`, so paper checkpoints load into it. `feature_extractor` still ends
with ReLU (+ Dropout3d), so Layer-CAM can hook the same layer; the readout change (A) lives
in `classifier`.
