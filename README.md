# El Niño Artificial Intelligence Forecasting

**Machine Learning and Deep Learning models for forecasting El Niño–La Niña using Niño 3.4 anomalies.**

This repository presents a complete Artificial Intelligence workflow for forecasting the El Niño–Southern Oscillation (ENSO), focusing on the Niño 3.4 anomaly index. The project compares classical statistical models, machine learning algorithms, tree-based models, and deep learning architectures using a long historical monthly dataset from 1870 to 2026.

---

## Repository Name

Recommended GitHub repository name:

```text
el-nino-artificial-intelligence-forecasting
```

Suggested short GitHub description:

```text
Artificial Intelligence models for forecasting El Niño–La Niña using ARIMA, MLP, tree-based models, XGBoost, LightGBM, and LSTM networks.
```

---

## Project Overview

El Niño and La Niña are climate phenomena associated with abnormal warming or cooling of the tropical Pacific Ocean. These events can influence rainfall, droughts, agriculture, ecosystems, and global climate variability.

The main goal of this project is to evaluate how different Artificial Intelligence and statistical forecasting models perform when predicting the Niño 3.4 anomaly at multiple forecast horizons.

Target variable:

```text
nino34_anom
```

Forecast horizons:

```text
1, 3, 6, and 12 months ahead
```

---

## Main Objectives

- Build a clean historical ENSO dataset.
- Use the Niño 3.4 anomaly as the main prediction target.
- Compare statistical forecasting and Artificial Intelligence models.
- Evaluate short-term and medium-term prediction horizons.
- Compare univariate and multivariate approaches.
- Analyze whether machine learning and deep learning improve over persistence.
- Generate reproducible notebooks, metrics, plots, and model outputs.

---

## Models Included

| Model Family | Models |
|---|---|
| Statistical models | ARIMA, SARIMA, ARIMAX |
| Neural networks | MLP univariate, MLP multivariate |
| Tree-based models | Random Forest, ExtraTrees, XGBoost, LightGBM |
| Deep learning | LSTM univariate, LSTM multivariate |
| Baseline | Persistence model |

---

## Data

The project uses monthly ENSO-related indices, especially the Niño 3.4 region.

Main target:

```text
nino34_anom
```

Core multivariate features:

```text
nino12_anom
nino3_anom
nino34_anom
nino4_anom
```

Approximate historical coverage used in the project:

```text
1870-01-01 to 2026-04-01
~1876 monthly observations
```

The workflow includes cleaning missing codes such as `-9999`, building monthly anomalies, checking temporal coverage, and preparing model-ready datasets.

---

## Forecasting Strategies

### Single-Step Prediction

Predicts one step ahead:

```text
X(t) → y(t+1)
```

### Multi-Step Direct Prediction

Trains one model per forecast horizon:

```text
Model h=1  → y(t+1)
Model h=3  → y(t+3)
Model h=6  → y(t+6)
Model h=12 → y(t+12)
```

The direct multi-step approach avoids recursively feeding model predictions back into the model.

---

## Project Structure

```text
el-nino-artificial-intelligence-forecasting/
│
├── notebooks/
│   ├── 00_verificacion_datos_enso_v3_limpieza_missing.ipynb
│   ├── 00B_preparacion_datasets_lstm_enso.ipynb
│   ├── 01_intro_enso_nino_nina.ipynb
│   ├── 02_ARIMA_SARIMA_ARIMAX_enso_nino34.ipynb
│   ├── 03_MLP_estatico_didactico_univariante.ipynb
│   ├── 04_MLP_univariante_Optuna_GA.ipynb
│   ├── 05_MLP_multivariante_Optuna.ipynb
│   ├── 06_Arboles_LGBM_XGB_RF_multivariable_Optuna.ipynb
│   ├── 07_LSTM_univariado_Optuna.ipynb
│   ├── 08_LSTM_multivariado_Optuna.ipynb
│   └── 09_comparacion_final_modelos.ipynb
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── model_ready/
│
├── results/
├── reports/
│   ├── figures/
│   └── summary/
├── models/
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Notebook Description

| Notebook | Description |
|---|---|
| `00_verificacion_datos_enso_v3_limpieza_missing.ipynb` | Downloads, verifies, cleans, and joins ENSO historical indices. |
| `00B_preparacion_datasets_lstm_enso.ipynb` | Prepares long univariate and multivariate datasets for LSTM models. |
| `01_intro_enso_nino_nina.ipynb` | Introduces ENSO, Niño 3.4, anomalies, correlations, and prediction strategies. |
| `02_ARIMA_SARIMA_ARIMAX_enso_nino34.ipynb` | Implements ARIMA, SARIMA, and ARIMAX baselines. |
| `03_MLP_estatico_didactico_univariante.ipynb` | Builds a static univariate MLP baseline. |
| `04_MLP_univariante_Optuna_GA.ipynb` | Optimizes univariate MLP hyperparameters using Optuna and optional genetic algorithm. |
| `05_MLP_multivariante_Optuna.ipynb` | Optimizes a multivariate MLP using ENSO core variables. |
| `06_Arboles_LGBM_XGB_RF_multivariable_Optuna.ipynb` | Compares Random Forest, ExtraTrees, XGBoost, and LightGBM. |
| `07_LSTM_univariado_Optuna.ipynb` | Trains and optimizes a univariate LSTM. |
| `08_LSTM_multivariado_Optuna.ipynb` | Trains and optimizes a multivariate LSTM. |
| `09_comparacion_final_modelos.ipynb` | Consolidates final metrics, rankings, plots, and model comparisons. |

---

## Evaluation Metrics

The models are evaluated using:

```text
RMSE
MAE
ACC
Skill vs Persistence
```

Where:

- **RMSE** penalizes large errors.
- **MAE** measures average absolute error.
- **ACC** measures linear association between prediction and observation.
- **Skill vs Persistence** evaluates whether the model improves over the persistence baseline.

Persistence baseline:

```text
prediction(t+h) = observed value at time t
```

---

## Installation

Create a Python environment:

```bash
conda create -n enso_ai python=3.10 -y
conda activate enso_ai
```

Install core dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn statsmodels optuna jupyter ipykernel
```

Optional packages:

```bash
pip install xgboost lightgbm tensorflow
```

Register the Jupyter kernel:

```bash
python -m ipykernel install --user --name enso_ai --display-name "Python (enso_ai)"
```

For TensorFlow GPU on Linux, an alternative installation is:

```bash
pip install "tensorflow[and-cuda]"
```

---

## Running the Project

Recommended order:

```text
00 → 00B → 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09
```

The final comparison notebook is:

```text
09_comparacion_final_modelos.ipynb
```

It automatically loads available results from:

```text
results/
```

and generates final comparison tables and plots.

---

## Main Outputs

Important final files:

```text
results/09_comparacion_metricas_todos_modelos.csv
results/09_mejor_modelo_por_horizonte.csv
results/09_ranking_promedio_modelos.csv
results/09_tabla_articulo_rmse.csv
reports/summary/09_resumen_comparacion_final.md
```

---

## Scientific and Technical Motivation

Forecasting El Niño and La Niña is challenging because ENSO is a nonlinear and time-dependent climate phenomenon. Traditional statistical models such as ARIMA provide strong baselines, while Artificial Intelligence methods can learn nonlinear temporal patterns from historical data.

This project explores whether Artificial Intelligence models can improve ENSO prediction across multiple time horizons, especially when using long historical records and multivariate climate indices.

---

## Keywords

```text
Artificial Intelligence
Machine Learning
Deep Learning
Climate Forecasting
El Niño
La Niña
ENSO
Niño 3.4
Time Series Forecasting
ARIMA
SARIMA
ARIMAX
MLP
Random Forest
XGBoost
LightGBM
LSTM
Optuna
```

---

## Suggested Citation

```text
León, L. El Niño Artificial Intelligence Forecasting: Machine Learning and Deep Learning models for ENSO prediction using Niño 3.4 anomalies.
```

---

## Author

**Luis León**

Project focused on Artificial Intelligence, climate time series forecasting, and ENSO prediction.

---

## License

This project is intended for academic and research purposes. Add a license file such as MIT, Apache 2.0, or GPL depending on how you want others to use the code.
