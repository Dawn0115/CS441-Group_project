# Abalone Age Prediction — CS 441 Final Project (Fall 2026)

Estimating the age of an abalone usually means cutting the shell, staining it and counting growth rings under a
microscope. This project predicts age (shell rings) from simple physical measurements instead, and tests whether a
model trained on one population still works on farmed abalone of known age.

- **Input:** shell length, diameter, height, four weight measurements and sex (or only length, width and whole weight
  for the transfer models)
- **Output:** predicted number of shell rings (age in years ≈ rings + 1.5)
- **Models:** Linear Regression (baseline), Neural Network (PyTorch MLP), Random Forest, XGBoost

## Data

| Dataset                                                                                               | Role                                          | Source                                                                                                                |
| ----------------------------------------------------------------------------------------------------- | --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Kaggle Playground Series S4E4 (`train.csv`, 90,615 specimens)                                         | Training, model selection, internal test      | https://www.kaggle.com/competitions/playground-series-s4e4                                                            |
| Korean farmed abalone (_Haliotis discus hannai_), 94 specimens at ages 1, 2 and 3 years (282 records) | **Independent evaluation set, curated by us** | Supplementary Table S1 of Kho et al. (2023), _Int. J. Mol. Sci._ 24(17): 13388, https://doi.org/10.3390/ijms241713388 |



`shared/prepare_data.py` builds the datasets used by every notebook:

- `data/processed/kaggle.csv` — raw Kaggle data with a shared `split` column (train 64% / validation 16% / test 20%,
  seed 42). Only rows with a physically impossible height of 0 are removed (6 rows); no outlier filtering, because the
  specimens flagged by an IQR filter are mostly real very young or very old animals (see `notebooks/EDA.ipynb`).
- `data/processed/split.csv` — the shared split (`id`, `split`), so every model uses exactly the same test set.
- `data/processed/korea.csv` — the Korean records extracted from Table S1 and converted to Kaggle units
  (mm and g divided by 200; shell width is used as `Diameter`).

## Repository structure

```
data/
  raw/                 korea_supplementary.xlsx (+ train.csv from Kaggle, not committed)
  processed/           outputs of shared/prepare_data.py
shared/
  prepare_data.py      shared split and Korean data extraction
  features.py          feature sets used by the neural network
notebooks/
  EDA.ipynb                  exploratory analysis (training split only) and Kaggle vs Korea comparison
  linear_regression.ipynb    baseline
  NeuralNetwork.ipynb        PyTorch MLP, design comparison with 5-fold cross-validation
  random_forest.ipynb        Random Forest, tuned on the validation split
  xgboost.ipynb              XGBoost, tuned on the validation split with early stopping
  korea_adaptation.ipynb     zero-shot transfer, Korea-only, calibration and fine-tuning on the Korean data
  comparison.ipynb           comparison table and paired significance tests on the shared test set
results/               per-specimen predictions, metric tables and plots
figures/               EDA and training figures
```

Every model notebook writes two files to `results/` in the same format:
`<model>_kaggle_test.csv` (`id, y_true, y_pred` for the 18,122 shared test specimens) and
`<model>_korea.csv` (`sample, age, pred_rings` from a model that uses only length, diameter and whole weight).

## Main results

**Kaggle shared test set (18,122 specimens)**

| Model                       | MAE (rings) | RMSE      | R²        | RMSLE     |
| --------------------------- | ----------- | --------- | --------- | --------- |
| XGBoost                     | **1.225**   | **1.818** | **0.678** | **0.149** |
| Random Forest               | 1.237       | 1.834     | 0.672     | 0.150     |
| Neural Network              | 1.275       | 1.934     | 0.636     | 0.155     |
| Linear Regression           | 1.369       | 1.973     | 0.621     | 0.162     |
| Baseline (predict the mean) | 2.349       | 3.205     | 0.000     | 0.291     |

All pairwise differences are statistically significant (paired t-test on per-specimen absolute errors,
Bonferroni-corrected p < 0.001). The XGBoost vs Random Forest gap is small in practice (0.012 rings, 95% CI 0.007–0.017).

**Korean farmed abalone (independent evaluation, MAE in years)**

| Model             | Zero-shot | Calibration, 2 per age | Korea-only, 2 per age | Calibration, 40 per age | Korea-only, 40 per age |
| ----------------- | --------- | ---------------------- | --------------------- | ----------------------- | ---------------------- |
| Linear Regression | 5.47      | 0.48                   | 1.01                  | 0.45                    | 0.35                   |
| Random Forest     | 5.77      | 0.39                   | 0.34                  | 0.36                    | 0.18                   |
| XGBoost           | 5.68      | 0.39                   | 0.39                  | 0.35                    | 0.20                   |

Models trained on wild Kaggle abalone over-estimate the age of fast-growing farmed abalone by more than 5 years, but
they rank them correctly: a linear calibration on only 6 Korean specimens removes over 90% of the error. On this simple
three-age, single-farm dataset, models trained on the same few local specimens alone are equally good or better.
The neural network was evaluated zero-shot only (5.4 years).

## Team contributions

| Member(NetID) | Contributions                                                                                                                                                                                                                                    |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| chengy5       | Curated the independent Korean evaluation set; built the shared data pipeline and feature module; Wrote the EDA; built the neural network; wrote the model comparison and significance tests; coordinated the shared data format and repository. |
| jc222          | Implemented, tuned and evaluated the Random Forest and XGBoost models, including their transfer models for the Korean data. Designed and ran the Korean adaptation experiment (Tables C and D). Helped with the model comparison and the shared repository. Made the presentation slides and recorded the video.                                                                                                                                                                                                            |
|Haopeng Liu         |Implemented the original Random Forest regression model, conducted hyperparameter tuning, evaluated model performance, and performed feature importance analysis. Prepared the Random Forest notebook, experimental results, visualizations, and supporting documentation.                                                                                                                                                             |
|Liwei Liu       |Implemented the Linear Model baseline, including feature preprocessing and model fitting; conducted hyperparameter tuning and evaluated model performance; compared the Linear Model against the tree-based and neural network models; contributed to the model comparison and significance tests; helped maintain the shared repository and documentation. 

                                                                                                                                                                                                                                      |

## Acknowledgements

- Korean abalone measurements: Kho et al. (2023), _Int. J. Mol. Sci._ 24(17): 13388.
- We used Claude (Anthropic) as an AI assistant to discuss the project direction and outline, and for help with code structure, idea generation, syntax for image plotting.
