# Fractal-GRU

**Forecasting Daily Electricity Load using Machine Learning Approaches: Case Study in Indonesia**

Jangkung Raharjo · Syamsul Rizal · Rifki Rahman Nur Ikhsan · Suyanto Suyanto · Ardiansyah Ramadhan

*International Journal on Informatics Visualization (JOIV), 11(3), May 2027, accepted*

No DOI assigned yet.

Leakage-free fractal-guided GRU architecture selection for daily load forecasting, compared with ARIMA, XGBoost, LSTM and a standard GRU on a 92-day held-out window.

## Abstract

Accurate electricity load forecasting is critical for maintaining the reliability, stability, and efficiency of modern power systems. Reliable forecasts enable utility providers to optimize power generation, improve resource utilization, reduce operational costs, and facilitate long-term planning. This study evaluates 5 time series forecasting models for daily electricity load prediction in Indonesia: Autoregressive Integrated Moving Average (ARIMA), Extreme Gradient Boosting (XGBoost), Long Short-Term Memory (LSTM), Gated Recurrent Unit (GRU), and a GRU whose depth and width are selected by a leakage-free fractal-guided decision rule (GRU + Fractal) that estimates the Hurst exponent and the Higuchi fractal dimension from the training window only. All neural models are trained repeatedly with 10 random seeds and evaluated on a chronologically held-out 92-day test set; metrics are reported as mean ± standard deviation with 95% confidence intervals. GRU + Fractal achieved the lowest mean absolute error (MAE = 440.35 ± 20.69), the lowest root mean square error (RMSE = 600.56 ± 17.16), the lowest mean absolute percentage error (MAPE = 1.87 ± 0.08%), and the highest coefficient of determination (R² = 0.803 ± 0.011) on the test set, improving MAE and RMSE over the standard GRU by 17.38% and 15.21%, respectively. Inference time is fastest for XGBoost (0.0014 s); among the recurrent deep-learning models GRU is the fastest (0.157 s) and GRU + Fractal is the slowest (0.253 s) due to its deeper stacked architecture. Friedman, Nemenyi, and Diebold–Mariano tests are reported together with the raw pairwise p-values. The results indicate that fractal-informed, leakage-free model selection consistently improves recurrent-network accuracy for daily load forecasting, while the statistical tests quantify where the improvements are and are not significant, making GRU + Fractal a practical option for precision-critical power-system applications.

## Proposed method

Let the daily series be $D=\{x_1,\dots,x_n\}$, split chronologically into training and test windows. The published experiment used $n=365$, $N_{\mathrm{tr}}=273$, $N_{\mathrm{te}}=92$, and lag $L=10$. Every test day reuses preceding observations as context, yielding exactly 92 forecasts. The Hurst exponent and Higuchi fractal dimension come from the training window only and drive the stacked-GRU depth and width; no test observation enters scaling, architecture choice, or tuning.

### Notation

Rescaled-range Hurst estimate over subseries length $n$:

$$Y(t)=\sum_{i=1}^{t}\left(X(i)-\bar x\right),\qquad R(n)=\max_{1\le t\le n}Y(t)-\min_{1\le t\le n}Y(t)$$

$$S(n)=\sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(X(i)-\bar x\right)^2},\qquad \left(R/S\right)(n)=\frac{R(n)}{S(n)}$$

$$\log\left(\left(R/S\right)(n)\right)=H\log n+c$$

$H<0.5$ is anti-persistent, $H=0.5$ uncorrelated, $H>0.5$ persistent. The corrected Higuchi estimator with $k_{\max}=10$ is

$$L(k)\sim k^{1-FD}\quad\Rightarrow\quad FD=1-\operatorname{slope}\left(\log L(k),\log k\right)$$

with $FD\in[1,2]$ for time series. The architecture rule, applied from training-window descriptors only, is

| Condition | Stacked GRU widths $U$ |
|---|---|
| $H>0.7$ or $FD>1.6$ | $(256,128,64)$ |
| $H>0.6$ | $(128,64)$ |
| $H<0.4$ | $(32)$ |
| otherwise | $(64)$ |

Published training-window values were $H=0.7873$ and $FD=1.9330$, selecting $(256,128,64)$. Legacy full-series values, disclosed but not used, were $H=0.7399$ and $FD=1.9537$. The contribution is fractal-informed model selection, not a new GRU cell:

$$r_t=\sigma\left(W_r\left[X_t,H_{t-1}\right]+b_r\right),\qquad z_t=\sigma\left(W_z\left[X_t,H_{t-1}\right]+b_z\right)$$

$$\tilde h_t=\tanh\left(W_h\left[X_t,r_t\odot H_{t-1}\right]+b_h\right),\qquad H_t=\left(1-z_t\right)\odot H_{t-1}+z_t\odot\tilde h_t$$

Forecast metrics over $n$ test points:

$$\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}\left|y_i-\hat y_i\right|,\qquad \mathrm{MAPE}=\frac{100\%}{n}\sum_{i=1}^{n}\left|\frac{y_i-\hat y_i}{y_i}\right|$$

$$\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(y_i-\hat y_i\right)^2},\qquad R^2=1-\frac{\sum_i\left(y_i-\hat y_i\right)^2}{\sum_i\left(y_i-\bar y\right)^2}$$

Leakage controls: sequential 75/25 split; fractal descriptors fitted on the training window before scaling; $\log(1+x)$ followed by per-channel min–max scaling fitted on training rows only; 7-day rolling mean and standard deviation shifted so only past information is used; day-of-week as sine/cosine; `TimeSeriesSplit` with 5 folds for the tree model and 3 for neural models; chronological 15% validation tail with early stopping and restored best weights; test window touched once. Neural base channels are `value`, `dow_sin`, `dow_cos`, `roll7_mean`, `roll7_std`, `t_dow_sin`, `t_dow_cos`; the proposed model adds constant training-derived $H$ and $FD$ channels.

### Implementation note

Python with TensorFlow/Keras; stages `data`, `tune`, `tune_nn`, `final`, `stats`, `figures`, `all`. Full tuning and 10-seed training are expensive, and neural stages import TensorFlow lazily so `data` and `stats` still run without it. Selected configurations: ARIMA (8,0,4) by minimum training AIC; XGBoost depth 3, 300 trees, learning rate 0.03, subsample 0.8, column subsample 0.8; LSTM 50 units ReLU, dropout 0.2, patience 45; GRU 64 units tanh, dropout 0, patience 80; GRU + Fractal 256–128–64 tanh with H/FD channels, dropout 0, patience 25; learning rate 0.001, batch 32, lag search `7, 10, 14, 21` selecting 10.

### Reported result

GRU + Fractal test MAE `440.35 ± 20.69`, MAPE `1.87 ± 0.08%`, RMSE `600.56 ± 17.16`, `R² = 0.8035 ± 0.0114`, improving MAE and RMSE over the standard GRU by `17.38%` and `15.21%`. Diebold–Mariano favors it over GRU; Nemenyi's family-wise correction does not separate that pair.

## Contents

```text
run_forecasting.py            full pipeline: validation, features, tuning, models, stats
tests/test_run_forecasting.py input validation, split, fractal and architecture checks
requirements.txt              Python dependencies
outputs/                      generated results and figures (not versioned)
```

## Data

Input data **not included**; the original load series cannot be redistributed. Supply a complete, chronologically sorted daily series as CSV, XLSX, or XLS.

| Column | Type | Meaning |
|---|---|---|
| date column (`--date-column`) | date | unique daily timestamps, ascending, no gaps |
| target column (`--target-column`) | numeric | finite, positive daily mean load |

Names are explicit CLI arguments and are normalized internally to `recdate` and `average_daily`. Minimum accepted length is 40 days; the published case used 365 daily means of the 48 half-hourly readings per day.

## Results

Mean ± SD over runs; ARIMA and XGBoost are deterministic with one run.

| Model | Runs | MAE | MAPE (%) | RMSE | R² | Inference (s) |
|---|---:|---:|---:|---:|---:|---:|
| ARIMA | 1 | 1254.97 | 5.23 | 1474.13 | −0.1831 | 0.0071 |
| XGBoost | 1 | 539.73 | 2.27 | 756.67 | 0.6883 | 0.0014 |
| LSTM | 10 | 534.75 ± 61.60 | 2.28 ± 0.25 | 750.33 ± 102.53 | 0.6883 ± 0.0882 | 0.1625 |
| GRU | 10 | 532.98 ± 66.31 | 2.25 ± 0.28 | 708.32 ± 80.83 | 0.7236 ± 0.0646 | 0.1573 |
| GRU + Fractal | 10 | 440.35 ± 20.69 | 1.87 ± 0.08 | 600.56 ± 17.16 | 0.8035 ± 0.0114 | 0.2528 |

95% t-based intervals for repeated runs:

| Model | MAE | MAPE (%) | RMSE | R² |
|---|---:|---:|---:|---:|
| LSTM | [490.69, 578.82] | [2.10, 2.45] | [676.98, 823.68] | [0.6252, 0.7514] |
| GRU | [485.54, 580.41] | [2.05, 2.45] | [650.50, 766.14] | [0.6774, 0.7699] |
| GRU + Fractal | [425.54, 455.15] | [1.82, 1.93] | [588.28, 612.84] | [0.7954, 0.8116] |

Averaging predictions across seeds before scoring gives MAE 490.91 (LSTM), 507.91 (GRU), 431.23 (GRU + Fractal) and RMSE 695.67, 674.17, 586.59.

### Ablation

| Variant | Runs | MAE | RMSE | MAPE (%) | R² |
|---|---:|---:|---:|---:|---:|
| A: lag-only GRU (64) | 3 | 1011.41 ± 355.11 | 1256.08 ± 361.30 | 4.40 ± 1.59 | 0.0936 ± 0.4532 |
| B: + engineered features | 3 | 518.97 ± 42.40 | 696.88 ± 67.14 | 2.19 ± 0.18 | 0.7340 ± 0.0519 |
| C: + H/FD channels | 3 | 456.22 ± 31.22 | 617.00 ± 22.77 | 1.93 ± 0.13 | 0.7925 ± 0.0154 |
| D: + fractal-guided architecture | 3 | 457.99 ± 19.11 | 609.13 ± 22.01 | 1.95 ± 0.07 | 0.7978 ± 0.0147 |

A→B isolates engineered features, B→C the fractal channels, C→D the architecture rule.

### Peak-load days

Above the 90th percentile of test load (24,866.92), 10 days:

| Model | Peak MAE | Peak RMSE |
|---|---:|---:|
| ARIMA | 2046.48 | 2191.73 |
| XGBoost | 896.50 | 933.32 |
| LSTM | 682.87 | 735.12 |
| GRU | 739.12 | 856.93 |
| GRU + Fractal | 620.75 | 695.75 |

GRU + Fractal has the lowest average peak error but is not best on every peak day: the standard GRU wins on 5 of 10 days and LSTM on 3.

### Statistical tests

Friedman over $n=92$ daily absolute-error blocks and $k=5$ models:

$$\chi^2_F=\frac{12}{nk(k+1)}\sum_{j=1}^{k}\left(R_j-\frac{n(k+1)}{2}\right)^2,\qquad \mathrm{CD}=q_{\alpha}\sqrt{\frac{k(k+1)}{6n}}$$

Result: $\chi^2 = 86.1739$, $p = 8.548\times10^{-18}$; Nemenyi critical distance at $\alpha = 0.05$ is $0.8993$. Mean ranks: ARIMA 4.337, XGBoost 2.793, GRU 2.837, LSTM 2.609, GRU + Fractal 2.424.

Nemenyi separates ARIMA from all four other models. GRU versus GRU + Fractal gives mean ranks `2.837` versus `2.424` with `p = 0.7202`, so that pair is not significant after family-wise correction; the same holds for the remaining pairs among XGBoost, LSTM, GRU, and GRU + Fractal.

Diebold–Mariano: $\;\mathrm{DM}=\bar d/\sqrt{\hat\sigma^2_{\mathrm{HAC}}/n}$ with $d_t$ the per-day loss differential. GRU versus GRU + Fractal gives absolute-error statistic `2.8353`, `p = 0.0046`, and squared-error statistic `2.3018`, `p = 0.0213`. Ljung–Box at lag 10: ARIMA `< 0.0001` and LSTM `0.0005` retain autocorrelation, while XGBoost `0.5267`, GRU `0.2786` and GRU + Fractal `0.4570` are consistent with white noise. DM separates GRU + Fractal from GRU, Nemenyi does not, so the claim is consistent numerical improvement on this window rather than universal superiority.

### Result workbooks

Result tables, predictions and figures are written under `--output-dir` (default `outputs/`) and are not versioned. Tables above match the accepted manuscript.

## Requirements

Python 3.11+. `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `xgboost`, `matplotlib`, plus `openpyxl` for Excel input and `tensorflow` for neural stages.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_forecasting.py \
  --input /path/to/daily_load.csv \
  --date-column date \
  --target-column load_mw \
  --output-dir outputs \
  --stage all
python -m unittest discover -s tests -v
```

For Excel, add `--sheet Sheet2` or a zero-based index.

## Citation

```bibtex
@article{Raharjo_FractalGRU_JOIV,
  title   = {Forecasting Daily Electricity Load using Machine Learning Approaches: Case Study in Indonesia},
  author  = {Raharjo, Jangkung and Rizal, Syamsul and Ikhsan, Rifki Rahman Nur and Suyanto and Ramadhan, Ardiansyah},
  journal = {International Journal on Informatics Visualization (JOIV)},
  year    = {2027},
  volume  = {11},
  number  = {3},
  note    = {Accepted; DOI not yet assigned}
}
```

## License

[![CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](LICENSE)

Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). **Attribution is required**: any use of this code, results, or figures, including in publications, must cite:

> Jangkung Raharjo; Syamsul Rizal; Rifki Rahman Nur Ikhsan; Suyanto Suyanto; Ardiansyah Ramadhan (2027). Forecasting Daily Electricity Load using Machine Learning Approaches: Case Study in Indonesia. *International Journal on Informatics Visualization (JOIV)*, 11(3), accepted. DOI not yet assigned.
