# Source from the repository root for CPU inference and the statistical analyses.
export P=outputs/cnn_v2/pipeline_05
export PY="${PY:-python}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. FOODPREF_RUNS_ROOT=experiments FOODPREF_DATA_ROOT=data
export MPLCONFIGDIR="$PWD/$P/.cache/matplotlib"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=3
export PAPER6=experiments/20260503_200532_fmri_rating14_mergedk06_seed42_fixed5
export RUN6=outputs/cnn_v2/runs/20261122_141916_k06_05_ABDEF_wide
# FSL Harvard-Oxford atlases (layout of $FSLDIR/data/atlases). The original runs used an undistributed copy at
# outputs/svm-forward-participant-20261118/inputs/fsl_atlases, which prep_fig4cd_participant_05.py still expects;
# link the FSL atlas directory there before running it.
export ATLAS="${FOODPREF_ATLAS_ROOT:-${FSLDIR:-/usr/local/fsl}/data/atlases}"
