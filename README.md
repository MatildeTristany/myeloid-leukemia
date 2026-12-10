# Myeloid Leukemia Survival Prediction

This code was written for the [Challenge Data myeloid leukemia challenge](https://challengedata.ens.fr/participants/challenges/162/). It uses clinical and molecular features to rank patients by overall-survival risk. The challenge pipeline produces one risk score in the interval from 0 to 1 per patient.

## Challenge submission workflow

`main.py` is the challenge submission workflow. It uses both clinical and molecular features to train Cox elastic net, random survival forest, and gradient boosting for survival. Their weighted ensemble is the final submission.

1. Use an internal validation split and cross-validation to select model settings, estimate ensemble weights, and record a validation score.
2. Refit the preprocessor and all three selected models on **all eligible labeled training patients** from `X_train` and `target_train.csv`, including the internal validation patients.
3. Apply the fitted pipeline to the official clinical and molecular `X_test` files. Write the ensemble risk scores for the challenge test IDs to `submission.csv`.

`data_preprocessing.py` builds patient-level features from the clinical and molecular records. `models.py` implements training and weighting. `main_test.py` runs a reduced-budget check of the submission workflow.

Install the dependencies in a Python environment.

```bash
python -m pip install -r requirements.txt
```

Place the extracted challenge files in a local `data/` directory, or pass its location with `--data_dir`.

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

Run the challenge workflow from the project root.

```bash
python main.py
```

The pipeline writes the weighted submission to `submission.csv`, per-method predictions to `results/`, and fitted objects and validation results to `artifacts/`.

## Project figure on a 70/30 mock test split

![Four survival prediction methods compared by seven-year IPCW concordance on a shared mock test set](docs/performance_comparison.png)

`docs/create_performance_plot.py` runs a separate, reduced-budget experiment to give a rough comparison of the three models and their weighted ensemble. It uses only the challenge's provided **labeled training data**. The 30% mock test set supplies the four scores in the chart. The official `X_test` files are used only by the submission workflow.

- Split eligible patients by ID using seed 42, with survival event status as the stratification variable. The development set contains 70% of the patients and the mock test set contains the remaining 30%.
- Fit preprocessing on the development set and use five-fold cross-validation within that set to tune model settings and estimate ensemble weights. The illustration uses three tuning candidates. As in the challenge code, the folds reuse the preprocessing fitted on the development set.
- Fit the selected models on the development data and score each method on the same held-out patients using the inverse probability of censoring weighted (IPCW) concordance index at seven years. The censoring distribution is estimated from the development set. Higher concordance indicates better survival-risk ordering.

Regenerate the chart with `target_train.csv` and the two `X_train/` files. The script saves the PNG and prints the four local mock test scores.

```bash
python docs/create_performance_plot.py --data_dir /path/to/data
```
