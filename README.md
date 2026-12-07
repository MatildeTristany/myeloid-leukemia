# Myeloid Leukemia Risk Prediction

This project predicts patient risk in a myeloid leukemia survival challenge.

## Challenge

The project uses clinical features, molecular features and overall-survival outcomes. It produces patient risk scores in the range from 0 to 1.

Challenge information:

- [Challenge Data: Myeloid Leukemia](https://challengedata.ens.fr/participants/challenges/162/)

## Methods

- Clean clinical and molecular training data.
- Merge patient records by patient identifier.
- Handle missing values and outliers.
- Apply feature scaling and feature selection.
- Tune a survival model with cross-validation.
- Compare and combine:
  - Cox elastic-net survival analysis.
  - Random survival forest.
  - Gradient boosting for survival analysis.
- Calculate an IPCW concordance index.
- Map final risk scores to the interval from 0 to 1.

## Main files

- `main.py` - Main training and prediction pipeline.
- `main_test.py` - Reduced test of the main pipeline.
- `models.py` - Survival models, tuning and ensemble methods.
- `data_preprocessing.py` - Data loading and preprocessing.
- `ensemble/main_ensemble.py` - Enhanced ensemble pipeline.
- `ensemble/main_ensemble_test.py` - Quick ensemble test.
- `ensemble/` - Feature engineering, feature selection and tuning modules.
- `submission.csv` - Submission file produced by the pipeline (generated locally, not bundled as a source artifact).

## Run

Create a Python environment and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the quick main pipeline test:

```bash
python main_test.py
```

Run the quick ensemble test:

```bash
python ensemble/main_ensemble_test.py
```

Run the complete main pipeline:

```bash
python main.py
```

## Outputs

The pipelines generate their submissions and model artifacts locally. These directories
and files are not included in the repository:

- `submission.csv` or `test_submission.csv` - Risk-score submissions.
- `artifacts/` or `test_artifacts/` - Validation predictions, tuning history, metrics
  and fitted preprocessing/model objects.
- `ensemble_output/`, `ensemble_test_output/` or a custom `--output_dir` - Ensemble
  submissions, per-model results and serialized artifacts.

Re-running the code recreates these outputs. They may contain large fitted models or
challenge predictions, so they should remain untracked and should be deleted when no
longer needed. Results may also vary with data, package versions and random settings.

## Data

Challenge data is not included in this repository. Download it from the
[Myeloid Leukemia challenge](https://challengedata.ens.fr/participants/challenges/162/)
and place the extracted files in a local `data/` directory at the repository root:

```text
data/
├── target_train.csv
├── X_train/
│   ├── clinical_train.csv
│   └── molecular_train.csv
└── X_test/
    ├── clinical_test.csv
    └── molecular_test.csv
```

The downloaded archive may contain ZIP files and may use challenge-specific filenames.
Extract or rename the files as shown above before running the pipelines. The required
inputs are:

- `target_train.csv` — patient survival targets for training.
- `X_train/clinical_train.csv` — clinical features for training patients.
- `X_train/molecular_train.csv` — molecular features for training patients.
- `X_test/clinical_test.csv` — clinical features for test patients.
- `X_test/molecular_test.csv` — molecular features for test patients.

The scripts use `data/` by default. A different location can be selected with
`--data_dir`, for example:

```bash
python main.py --data_dir /path/to/local/data
python ensemble/main_ensemble.py --data_dir /path/to/local/data
```

Challenge data is subject to the challenge terms and licence; do not redistribute
it unless those terms permit it.

## Package status

The source uses Python 3, NumPy, pandas, scikit-learn, scikit-survival and category encoders. The generated artifacts use joblib.
