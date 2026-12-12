# nasa-cmapss-rul-prediction
Predicting Remaining Useful Life (RUL) of NASA Turbofan Engines (FD001) using 15 Supervised ML Models.
# NASA C-MAPSS Turbofan Engine RUL Prediction (FD001)

Predicting the **Remaining Useful Life (RUL)** of aircraft turbofan engines using sensor time-series data from the NASA C-MAPSS (`FD001`) benchmark dataset.

## Project Highlights
- **Leak-Free Splitting:** Split train/validation sets by `Engine_ID` (80 train / 20 validation) instead of random rows so no engine's cycles leak across sets.
- **Leak-Free Cross-Validation:** Used 5-fold `GroupKFold` grouped by `Engine_ID` with `StandardScaler` wrapped inside scikit-learn `Pipeline`s.
- **15 Models Benchmarked:** Compared linear models, distance-based models, trees, SVR, boosting (XGBoost, CatBoost, Gradient Boosting, AdaBoost), Stacking, and Voting.

## Model Comparison (FD001)

| Model | Train MAE | Train RMSE | Train R² | Val MAE | Val RMSE | Val R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVR (GridSearchCV - RBF)** | **24.05** | **38.27** | **0.6980** | **21.94** | **29.12** | **0.8033** |
| XGBoost Regressor (Base) | 25.31 | 36.15 | 0.7306 | 22.70 | 29.73 | 0.7949 |
| Random Forest (RandomizedSearch) | 23.90 | 34.42 | 0.7557 | 22.78 | 29.77 | 0.7943 |
| CatBoost (RandomizedSearch) | 25.07 | 38.65 | 0.6919 | 23.20 | 30.47 | 0.7846 |
| Gradient Boosting Regressor | 22.79 | 32.31 | 0.7848 | 23.55 | 30.99 | 0.7771 |
| Linear Regression | 32.51 | 42.33 | 0.6305 | 25.16 | 31.66 | 0.7675 |

> **Note on Validation vs. Training Scores:** Validation scores outperform training scores across most models because the 20 randomly sampled validation engines (`random_state=42`) contain fewer extreme long-life engines (RUL > 250–361) than the 80 training engines. The 5-fold `GroupKFold` CV scores provide a more conservative generalization estimate.

## Repository Structure
- `01_data_preparation.ipynb` — Data loading, missing/duplicate cycle checks, sensor variance analysis, and RUL target generation.
- `02_model_benchmarking.ipynb` — Engine-level splitting, scaling pipelines, hyperparameter tuning, and 15-model evaluation.

## Dataset
This project uses the **FD001** subset from the official **NASA PCoE Turbofan Engine Degradation Simulation (C-MAPSS)** dataset, available on [Zenodo](https://zenodo.org/records/15346912) (CC BY 4.0).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15346912.svg)](https://doi.org/10.5281/zenodo.15346912)

> **Citation:** National Aeronautics and Space Administration. (2008). *PCoE Turbofan Engine Degradation Simulation* [Dataset]. NASA Diagnostics and Prognostics Group. https://doi.org/10.5281/zenodo.15346912
> 
> ## Future Work
- Experiment with piecewise linear RUL capping (e.g., capping RUL at 125 cycles).
- Evaluate the final tuned pipeline on the official `test_FD001.txt` and `RUL_FD001.txt` benchmark files.
## Tech Stack
Python · Pandas · NumPy · Scikit-learn · XGBoost · CatBoost · Matplotlib · Seaborn
