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

![Mock test scores for Cox elastic net, random survival forest, gradient boosting, and their weighted ensemble](docs/mock_test_performance.png)

The chart shows the four seven-year IPCW C-index scores for the training configuration selected by the development experiment below. Omitting supervised feature selection gave the weighted ensemble a score of **0.7163** on the mock test.

The chart uses only the challenge's provided labeled data. Preprocessing and the models are fitted on the **70% development set** of 2,221 patients. Two folds within development estimate the ensemble weights. The **30% mock test set** of 952 patients supplies the four scores. The official clinical and molecular `X_test` files are used by the submission workflow.

Regenerate the figure using `target_train.csv` and the two `X_train/` files. The script reads the selected configuration from `docs/training_comparison.json`.

```bash
python docs/create_performance_plot.py --data_dir /path/to/data
```

## Training-data experiments

`docs/compare_training.py` compares six preprocessing configurations using the
same Cox elastic net, random survival forest, gradient boosting, and ensemble
weighting rule. The experiment keeps model settings fixed so the comparison
focuses on preprocessing. All variants use the same training-fold feature
scaling and clipping for numerical stability.

- The baseline selects 20 features using observed follow-up time. The alternatives use a univariate Cox score with both event
  status and follow-up time or omit supervised feature selection.
- The missingness option adds indicators for a molecular record, missing variant
  allele fraction (VAF), and blank cytogenetics. A missing molecular record
  indicates absence of a row in the supplied files.
- The pooling option gives genes seen in fewer than five patients in the current
  training fold effect-level counts in place of individual gene columns. The
  experiment tests each change separately and also tests the combined option.

The 70% development set is evaluated with three stratified folds repeated twice.
Preprocessing is fitted within each training fold, and each outer training fold
uses two internal folds to estimate ensemble weights. A variant advances if it
improves the mean over baseline and beats it in a majority of the six
development folds. The development results select the configuration for the
project figure. All six configurations are then scored on the same 30% mock
test set for comparison.

```bash
python docs/compare_training.py --data_dir /path/to/data --jobs 4
```

The run writes aggregate scores and model settings to
[`docs/training_comparison.json`](docs/training_comparison.json). The figure uses the experiment's selected configuration and model settings. The
challenge submission workflow is available through `main.py`.

### Results

| Training configuration | Mean development ensemble C-index | Mock test ensemble C-index |
| --- | ---: | ---: |
| Observed-time selection | 0.6905 | 0.6944 |
| Cox feature selection | 0.6936 | 0.7056 |
| No supervised selection | 0.7100 | 0.7163 |
| Missingness indicators | 0.6916 | 0.6958 |
| Rare-gene pooling | 0.6881 | 0.6958 |
| Combined Cox, missingness and pooling | 0.6978 | 0.7050 |

Omitting supervised feature selection improved the ensemble on all six development folds. On the 952-patient mock test, its ensemble scored 0.7163 and Cox alone scored 0.6946. The baseline ensemble scored 0.6944 and baseline Cox scored 0.6928. The original submission entry point already defaults to no supervised feature selection.
