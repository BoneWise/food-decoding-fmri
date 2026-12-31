# Whole-brain fMRI decoding of subjective food value

English | [Simplified Chinese](README.zh-CN.md)

Code, compact result tables and manuscripts for

> **Whole-Brain fMRI Decoding of Subjective Food Value: Cross-Participant Generalization and Spatial Attribution.** Preprint, revised January 2027.

- **[Latest preprint (January 2027)](paper/preprint_2027-01.pdf)**, not peer reviewed.
- This README and `results/december_2026/` describe the [December 2026 version](paper/preprint_2026-12.pdf).
- **Original preprint:** [October 2026](paper/main.pdf). Its CNN results and its attribution findings are superseded by the December results.
- The author draft of 15 November 2026 predates these results and has been removed from the current tree.

Imaging data are not redistributed here. The analyses use two public datasets: [OpenNeuro ds007267](https://openneuro.org/datasets/ds007267) (Sugawara et al., 2026, *Scientific Data*) for training and testing, and [OpenNeuro ds007693](https://openneuro.org/datasets/ds007693) (Hutelin et al., 2026, *Nature Metabolism*) as an independent test set.

## Summary

Most studies that predict food value from brain activity train and test within the same people, or restrict the analysis to predefined valuation regions. We asked which whole-brain patterns carry subjective food value across individuals. Using a densely sampled food-valuation fMRI dataset (30 participants in decoding), we decoded high versus low desire-to-eat ratings from anatomically aligned whole-brain activity of participants held out from training. Inputs were single trials or averages of a few trials with the same rating. A linear support vector machine (SVM) and a three-dimensional convolutional neural network (CNN) reached balanced accuracies of up to 63.8% and 59.9%. Without retraining, both models also decoded value above chance in an independent food-bidding (willingness-to-pay) dataset (N = 52). Without predefined regions of interest, participant-level SVM forward patterns and CNN Layer-CAM attribution maps converged on posterior-medial, cingulate and left inferior frontal cortices. In the signed forward pattern, high value went with higher activity in medial valuation, posterior-medial and parahippocampal regions. Low value went with higher activity in bilateral inferior frontal and right middle frontal cortex. Cross-participant decoding of food value thus draws on opposing medial valuation–memory and lateral prefrontal networks, beyond focal valuation regions.

## Table 1. Cross-participant decoding

| k | Low/high | Inputs | CNN BA (%) | SVM BA (%) |
|---|---:|---:|---:|---:|
| ***Training dataset*** | | | | |
| 1 | 3,426/3,612 | 7,038 | 54.94 ± 7.28 | 57.87 ± 5.96 |
| 3 | 1,133/1,193 | 2,326 | 59.87 ± 11.26 | 63.80 ± 10.33 |
| 6 | 559/588 | 1,147 | 59.58 ± 15.36 | 63.33 ± 15.76 |
| ***Independent dataset*** | | | | |
| 1 | 1,440/1,437 | 2,877 | 55.27 ± 8.84 | 53.33 ± 7.56 |
| 6 | 1,440/1,437 | 2,877 | 54.58 ± 7.88 | 54.94 ± 7.34 |

BA, participant-mean balanced accuracy ± sample SD. Training dataset (ds007267): models trained and tested at the same k (seed-42 groupings; 30 held-out participants; ten-fold participant-held-out cross-validation). Independent dataset (ds007693): models trained at k applied to single trials without retraining (52 participants; high and low value are the top and bottom quartiles of each participant's run-demeaned bids). k is the number of same-rating trials averaged into one input. Details of each decoder are in [results/december_2026/README.md](results/december_2026/README.md).

## Findings

1. **Decoding generalizes across people and datasets.** In the training dataset, both decoders classified high versus low value above chance in held-out participants at every averaging level, and the SVM was more accurate than the CNN at each level. Applied without retraining to single trials of the independent dataset, all four tested decoders were above chance (53.33%–55.27%; Holm p ≤ .003).
2. **Averaging helps mainly at test time.** For the linear SVM, crossing the averaging level of training and test inputs showed that averaging same-rating trials raised cross-participant accuracy mainly by making the held-out test inputs more reliable. Training on averaged inputs changed accuracy little, and decoders trained at different averaging levels learned similar weights. This SVM analysis is unchanged from the October preprint; its tables are in `results/reference/granularity/`.
3. **Two methods converge on posterior-medial, cingulate and left inferior frontal cortex.** Across 112 Harvard-Oxford regions, the participant-level SVM forward pattern and the CNN Layer-CAM shared 8 of their top 20 regions (3.6 expected by chance; one-sided hypergeometric P = .009): bilateral posterior cingulate, bilateral precuneus, bilateral paracingulate, left anterior cingulate and left inferior frontal gyrus (pars opercularis). The signed forward pattern linked high value to medial valuation, posterior-medial and parahippocampal regions, and low value to bilateral inferior frontal and right middle frontal cortex. Layer-CAM measures positive evidence for each class rather than the sign of activity; it drew class-specific evidence from both systems and from striatal nuclei.

Limitations stated in the draft: only the rating endpoints (1 versus 4) were decoded; the CNN used a single architecture and seed, and its recipe was developed on this dataset's k = 6 inputs; inference used saved out-of-fold predictions rather than permutation tests with full retraining; Layer-CAM was computed for correctly classified inputs only.

## Reproduce

### October 2026 preprint: reference bundle

`results/reference/` holds the saved predictions and summary tables behind the original October 2026 preprint (`paper/main.pdf`). Its CNN, Layer-CAM and Figure 4C-D tables come from the earlier CNN and the earlier SVM forward pattern; they are not the December results. Its SVM, averaging-granularity, GLM and searchlight results are the ones the December draft still reports. The commands below rebuild these tables, statistics and figures without imaging data:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[train,spatial,dev]'
make tables validate stats   # tables, hash/arithmetic checks, k comparisons
make fonts figures           # Figure 2 and the October Figure 4C-D (needs TeX Live + fonttools)
make test
```

Outputs are written to the ignored `outputs/` directory; the reference bundle is never overwritten. See [docs/results.md](docs/results.md) for what is recomputed and what is distributed as saved.

### December 2026 draft

`results/december_2026/` holds the summary tables behind the December draft: Table 1 statistics (`table1/`), zero-shot transfer (`zero_shot/`), Layer-CAM of the final CNN (`layercam/`), the comparison with the SVM forward pattern (`agreement/`) and all completed pre-specified k = 6 CNN configurations (`cnn_configurations/`; stage G: seeds 42–44 of the planned 42–46). [Its README](results/december_2026/README.md) maps each file to the manuscript. [readme_values.csv](results/december_2026/readme_values.csv) gives the source file and column of every result value and count in this README.

The new analyses start from these entry points:

| Step | Entry point | Tables |
|---|---|---|
| Train the final CNN (configuration `05`) at k = 1, 3, 6 | `python -m foodpref.cnn_v2 --config configs/cnn_v2/k06_05_ABDEF_wide.json` (and the `k03_`, `k01_` files) | – |
| Pre-specified k = 6 CNN configurations | `scripts/run_cnn_v2_k06_overnight.sh`, `python -m foodpref.cnn_v2_report` | `cnn_configurations/` |
| Table 1, training dataset | `analyses/cnn05/table1_trained05.py` | `table1/` |
| Zero-shot transfer to ds007693 | `analyses/external_zero_shot/` (SVM); `analyses/cnn05/zero_shot_v2.py`, `zero_shot_trained05.py`, `zero_shot_summary.py` (CNN) | `zero_shot/` |
| Layer-CAM, regional tables, participant-level tests, TFCE (supplementary) | `analyses/cnn05/layercam_v2.py`, `region_tables.py`, `s4_participant_tests_v2.py`, `run_tfce.py` | `layercam/` |
| Participant-level SVM forward pattern and Figure 4C-D table | `analyses/haufe_participant/b01_participant_haufe.py`, `b02_group.py`; `analyses/cnn05/c01_regions_testset.py`; the Layer-CAM join table from `analyses/haufe_participant/b04_test_pooled.py`, `analyses/cnn05/c03_test_pooled_regions.py`, `c04_final_summary.py`, `agreement_summary.py`; then `analyses/haufe_participant/prep_fig4cd_participant_05.py` (order and prerequisites in the docs, section 5) | `agreement/` |

The run order, environment variables and the few steps that were not saved as scripts are described in [docs/december-2026-update.md](docs/december-2026-update.md); [docs/december-2026-provenance.csv](docs/december-2026-provenance.csv) records the source of every added file. These analyses need the beta images of both datasets and the trained weights. None of these inputs or weights are distributed, so the December tables cannot be recomputed from this repository alone. The plotting and surface-rendering scripts of the December figures are not included.

### Full pipeline from fMRIPrep derivatives

Starting from the fMRIPrep derivatives of ds007267:

1. Single-trial and session-wise betas: `preprocessing/` (MATLAB, SPM25); see [docs/data.md](docs/data.md).
2. Same-rating averaging, the matched SVM and the original CNN: `src/foodpref/` with the frozen folds in `configs/decoding/`. The final CNN of the December draft is `src/foodpref/cnn_v2.py` (see above).
3. Averaging granularity (SVM, k = 1–6, five groupings): `analyses/granularity/`.
4. GLM, searchlight and within-participant decoding: `analyses/glm/`, `analyses/searchlight/`, `analyses/decoding/`.
5. Attribution analyses of the October preprint (Layer-CAM of the earlier CNN, input replacement, earlier SVM forward patterns): `analyses/layercam/`, `analyses/input_replacement/`, `analyses/haufe/`, `analyses/haufe_comparison/`. The December Layer-CAM reuses `analyses.layercam.regional_means`.
6. Remaining manuscript statistics and data figures: `analyses/paper_stats/`, `analyses/figures/`.
7. December additions: `analyses/cnn05/`, `analyses/external_zero_shot/`, `analyses/haufe_participant/` (see above).

The ordered commands, environment variables and external software (SPM25, FSL, Harvard-Oxford atlases) are in [docs/analysis-entrypoints.md](docs/analysis-entrypoints.md). Trained weights, feature matrices and beta images are not distributed.

## Layout

| Directory | Contents |
|---|---|
| `paper/` | Preprint PDFs for [January 2027](paper/preprint_2027-01.pdf), [December 2026](paper/preprint_2026-12.pdf) and [October 2026](paper/main.pdf) |
| `src/foodpref/` | Data handling, CNNs (`cnn_v2.py` trains the final CNN), training, matched SVM, same-rating averaging |
| `preprocessing/` | Single-trial (LSA) and session-wise beta estimation |
| `analyses/` | Post-hoc analyses, manuscript statistics and data figures; December additions in `cnn05/`, `external_zero_shot/`, `haufe_participant/` |
| `configs/` | Frozen participant folds, analysis settings, pre-specified CNN configurations (`cnn_v2/`) |
| `results/december_2026/` | Summary tables behind the December 2026 draft |
| `results/reference/` | Saved predictions, summary tables and provenance hashes behind the October 2026 preprint |
| `scripts/`, `tests/` | Table reproduction, validation, CNN batch runners and tests |
| `docs/` | Data preparation, analysis entry points, result definitions, December update and provenance |

## Citation and license

Please cite the manuscript and the datasets:

- Sugawara, M., et al. (2026). A densely sampled fMRI dataset for investigating food valuation. *Scientific Data*, 13, 957. doi:[10.1038/s41597-026-07323-y](https://doi.org/10.1038/s41597-026-07323-y) (OpenNeuro ds007267).
- Hutelin, Z., et al. (2026). Metabolic and neural responses to ultraprocessed foods: a randomized, controlled, crossover study. *Nature Metabolism*, 8, 2152–2164. doi:[10.1038/s42255-026-01619-4](https://doi.org/10.1038/s42255-026-01619-4) (OpenNeuro ds007693).

The code and the result tables in `results/reference/` and `results/december_2026/` are released under the [MIT License](LICENSE). The manuscripts in `paper/` are not covered by this license; their copyright remains with the authors. The source datasets (OpenNeuro ds007267 and ds007693) are released under CC0; FSL, SPM, the Harvard-Oxford atlases and other third-party resources keep their own licenses.
