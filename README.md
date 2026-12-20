# Forecasting Daily Electricity Load using Machine Learning Approaches: Case Study in Indonesia

Code accompanying work by **Jangkung Raharjo; Syamsul Rizal; Rifki Rahman Nur Ikhsan; Suyanto Suyanto; Ardiansyah Ramadhan**.

**Venue:** JOIV, accepted; scheduled Vol. 11 No. 3, May 2027. No DOI has been assigned.

## Abstract

Accurate electricity load forecasting is critical for maintaining the reliability, stability, and efficiency of modern power systems. Reliable forecasts enable utility providers to optimize power generation, improve resource utilization, reduce operational costs, and facilitate long-term planning. This study evaluates 5 time series forecasting models for daily electricity load prediction in Indonesia: Autoregressive Integrated Moving Average (ARIMA), Extreme Gradient Boosting (XGBoost), Long Short-Term Memory (LSTM), Gated Recurrent Unit (GRU), and a GRU whose depth and width are selected by a leakage-free fractal-guided decision rule (GRU + Fractal) that estimates the Hurst exponent and the Higuchi fractal dimension from the training window only. All neural models are trained repeatedly with 10 random seeds and evaluated on a chronologically held-out 92-day test set; metrics are reported as mean ± standard deviation with 95% confidence intervals. GRU + Fractal achieved the lowest mean absolute error (MAE = 440.35 ± 20.69), the lowest root mean square error (RMSE = 600.56 ± 17.16), the lowest mean absolute percentage error (MAPE = 1.87 ± 0.08%), and the highest coefficient of determination (R² = 0.803 ± 0.011) on the test set, improving MAE and RMSE over the standard GRU by 17.38% and 15.21%, respectively. Inference time is fastest for XGBoost (0.0014 s); among the recurrent deep-learning models GRU is the fastest (0.157 s) and GRU + Fractal is the slowest (0.253 s) due to its deeper stacked architecture. Friedman, Nemenyi, and Diebold–Mariano tests are reported together with the raw pairwise p-values. The results indicate that fractal-informed, leakage-free model selection consistently improves recurrent-network accuracy for daily load forecasting, while the statistical tests quantify where the improvements are and are not significant, making GRU + Fractal a practical option for precision-critical power-system applications.

## Repository scope

Repository contains code only. Original electricity-load data cannot be redistributed. Supply your own complete, chronologically sorted daily series as CSV, XLSX, or XLS.

Required input columns:

- date column: unique daily timestamps, no gaps, ascending order;
- target column: finite, positive daily electricity load values.

Names are explicit CLI arguments. Internally, code normalizes them to canonical `recdate` and `average_daily` fields. Minimum accepted series length is 40 days; published case study used 365 daily observations from 2021.

## Run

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
```

For Excel, add `--sheet Sheet2` or a zero-based sheet index. Stages: `data`, `tune`, `tune_nn`, `final`, `stats`, `figures`, `all`. Full tuning and 10-seed neural training are computationally expensive. Neural stages import TensorFlow lazily; `data` and `stats` run without it.

Quick self-check:

```bash
python -m unittest discover -s tests -v
```

## Method and notation

Let daily series be \(D = \{x_1,\ldots,x_n\}\), split chronologically into training and test windows. Published experiment used \(n=365\), \(N_{tr}=273\), \(N_{te}=92\), and lag \(L=10\). Every test day reuses preceding observations as context, yielding exactly 92 forecasts.

### Fractal descriptors

For subseries length \(n\), cumulative mean-centered deviation is

\[
Y(t)=\sum_{i=1}^{t}(X(i)-\bar{x}).
\]

Range and standard deviation are

\[
R(n)=\max(Y(1),\ldots,Y(n))-\min(Y(1),\ldots,Y(n)),
\]

\[
S(n)=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(x(i)-\bar{x})^2}.
\]

Rescaled range obeys

\[
(R/S)(n)=R(n)/S(n),\qquad \log((R/S)(n))=H\log(n)+c,
\]

where slope \(H\) is Hurst exponent. Classical interpretation: \(H<0.5\) anti-persistent, \(H=0.5\) uncorrelated, \(H>0.5\) persistent.

Corrected Higuchi estimator uses

\[
L(k)=\sum_{m=1}^{k}\frac{N-1}{k^2 n_m}\sum_i|x_{m+ik}-x_{m+(i-1)k}|,
\]

with \(L(k)\sim k^{1-FD}\), hence \(FD=1-\text{slope}(\log L,\log k)\). Code uses `kmax=10`.

Architecture rule, computed from training series only:

1. \(H>0.7\) or \(FD>1.6\): stacked GRU 256–128–64.
2. Else if \(H>0.6\): stacked GRU 128–64.
3. Else if \(H<0.4\): single GRU 32.
4. Otherwise: single GRU 64.

Published training-window values were \(H=0.7873\) and \(FD=1.9330\), selecting 256–128–64. Legacy full-series values, disclosed but not used, were \(H=0.7399\) and \(FD=1.9537\).

### Forecast metrics

For observations \(y_i\), forecasts \(\hat y_i\), and \(n\) test points:

\[
MAE=\frac{1}{n}\sum_i|y_i-\hat y_i|,
\]

\[
MAPE=\frac{100\%}{n}\sum_i\left|\frac{y_i-\hat y_i}{y_i}\right|,
\]

\[
RMSE=\sqrt{\frac{1}{n}\sum_i(y_i-\hat y_i)^2},
\qquad R^2=1-\frac{RSS}{TSS}.
\]

## Leakage-safe protocol

- Sequential 75%/25% split; no shuffling across train/test boundary.
- Hurst exponent and Higuchi FD computed on training window before scaling or test inspection.
- `log1p` transform followed by per-channel min–max scaling fitted on training rows only.
- Rolling 7-day mean and standard deviation use information available no later than preceding day.
- Day-of-week encoded by sine/cosine terms; target-day calendar terms are known ex ante.
- Lag, architecture, ARIMA order, XGBoost settings, neural learning rate, dropout, and patience selected without test data.
- `TimeSeriesSplit`: 5 folds for tree model, 3 folds for neural models.
- Final neural models use chronological 15% validation tail, early stopping, restored best weights, maximum 600 epochs.
- Test window touched once for final evaluation. Neural results use 10 seeds; inference is mean of five calls after warm-up.

Neural base input channels: `value`, `dow_sin`, `dow_cos`, `roll7_mean`, `roll7_std`, `t_dow_sin`, `t_dow_cos`. Proposed model adds constant training-derived `hurst` and `fd` channels.

## Selected configurations

- ARIMA: order (8, 0, 4), chosen by minimum training-window AIC over 10 candidates.
- XGBoost: depth 3, 300 trees, learning rate 0.03, subsample 0.8, column subsample 0.8.
- LSTM: one 50-unit ReLU layer, dropout 0.2, learning rate 0.001, patience 45, dense linear output.
- GRU: one 64-unit tanh layer, dropout 0, learning rate 0.001, patience 80, dense linear output.
- GRU + Fractal: tanh GRU 256–128–64, H/FD channels, dropout 0, learning rate 0.001, patience 25, dense linear output.
- Lag search: 7, 10, 14, 21; selected 10 by mean CV-RMSE rank of XGBoost and GRU + Fractal.

## Published results

Mean ± SD; deterministic ARIMA and XGBoost each have one run.

| Model | Runs | MAE | MAPE (%) | RMSE | R² | Inference (s) |
|---|---:|---:|---:|---:|---:|---:|
| ARIMA | 1 | 1254.97 ± 0.00 | 5.23 ± 0.00 | 1474.13 ± 0.00 | -0.1831 ± 0.0000 | 0.0071 |
| XGBoost | 1 | 539.73 ± 0.00 | 2.27 ± 0.00 | 756.67 ± 0.00 | 0.6883 ± 0.0000 | 0.0014 |
| LSTM | 10 | 534.75 ± 61.60 | 2.28 ± 0.25 | 750.33 ± 102.53 | 0.6883 ± 0.0882 | 0.1625 |
| GRU | 10 | 532.98 ± 66.31 | 2.25 ± 0.28 | 708.32 ± 80.83 | 0.7236 ± 0.0646 | 0.1573 |
| GRU + Fractal | 10 | 440.35 ± 20.69 | 1.87 ± 0.08 | 600.56 ± 17.16 | 0.8035 ± 0.0114 | 0.2528 |

95% t-based confidence intervals:

| Model | MAE | MAPE (%) | RMSE | R² |
|---|---:|---:|---:|---:|
| LSTM | [490.69, 578.82] | [2.10, 2.45] | [676.98, 823.68] | [0.6252, 0.7514] |
| GRU | [485.54, 580.41] | [2.05, 2.45] | [650.50, 766.14] | [0.6774, 0.7699] |
| GRU + Fractal | [425.54, 455.15] | [1.82, 1.93] | [588.28, 612.84] | [0.7954, 0.8116] |

### Ablation

| Variant | Runs | MAE | RMSE | MAPE (%) | R² |
|---|---:|---:|---:|---:|---:|
| A: GRU lag-only (64 units) | 3 | 1011.41 ± 355.11 | 1256.08 ± 361.30 | 4.40 ± 1.59 | 0.0936 ± 0.4532 |
| B: GRU + engineered features | 3 | 518.97 ± 42.40 | 696.88 ± 67.14 | 2.19 ± 0.18 | 0.7340 ± 0.0519 |
| C: B + fractal features | 3 | 456.22 ± 31.22 | 617.00 ± 22.77 | 1.93 ± 0.13 | 0.7925 ± 0.0154 |
| D: C + fractal-guided architecture | 3 | 457.99 ± 19.11 | 609.13 ± 22.01 | 1.95 ± 0.07 | 0.7978 ± 0.0147 |

A→B isolates engineered features, B→C fractal input channels, C→D fractal-guided architecture.

## Statistical tests

Friedman test over 92 daily absolute-error blocks and five models: χ² = 86.1739, p = 8.548×10⁻18. Nemenyi critical difference at α = 0.05: 0.8993. Mean ranks: ARIMA 4.337, LSTM 2.609, XGBoost 2.793, GRU 2.837, GRU + Fractal 2.424.

Nemenyi pairwise p-values:

| Pair | p | Significant at 0.05 |
|---|---:|:---:|
| ARIMA–LSTM | 1.579×10⁻6 | yes |
| ARIMA–XGBoost | 2.804×10⁻5 | yes |
| ARIMA–GRU | 5.273×10⁻5 | yes |
| ARIMA–GRU + Fractal | 6.520×10⁻8 | yes |
| LSTM–XGBoost | 0.9807 | no |
| LSTM–GRU | 0.9582 | no |
| LSTM–GRU + Fractal | 0.9807 | no |
| XGBoost–GRU | 0.9999 | no |
| XGBoost–GRU + Fractal | 0.7955 | no |
| GRU–GRU + Fractal | 0.7202 | no |

Diebold–Mariano, GRU versus GRU + Fractal: absolute-error loss statistic 2.8353, p = 0.0046; squared-error loss statistic 2.3018, p = 0.0213. Ljung–Box lag 10 p-values: ARIMA < 0.0001 and LSTM 0.0005 retain autocorrelation; XGBoost 0.5267, GRU 0.2786, and GRU + Fractal 0.4570 are consistent with white noise.

Nemenyi does not distinguish GRU + Fractal from standard GRU, while paired DM tests do. Claims therefore concern consistent numerical improvement on this evaluation window, not universal superiority.

## Limitations

Case study covers one year and one Indonesian load series. No weather, economic, holiday, or multi-year covariates are included. Extreme-demand days remain difficult; published 90th-percentile analysis found GRU + Fractal peak-load MAE 620.75 and RMSE 695.75. Runtime depends on hardware and software versions.

## License and citation

Code and documentation are licensed under [CC BY 4.0](LICENSE). Cite metadata in [`CITATION.cff`](CITATION.cff). Dataset rights remain with its provider and are not granted by this repository.
