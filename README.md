# Explaining Sentencing Disparities in Nigeria: A Statistical, Causal ML, and Deep Tabular Analysis

[![R](https://img.shields.io/badge/R-%3E%3D%204.3.0-276DC3?logo=r&logoColor=white)](https://www.r-project.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-LibTorch%20via%20torch-EE4C2C?logo=pytorch&logoColor=white)](https://torch.mlverse.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**Author:** Dr. O. J. Obulezi

## Overview

This repository contains the complete, reproducible R analytical pipeline accompanying the study *"Explaining Sentencing Disparities in Nigeria: A Statistical Analysis of Offence Characteristics, Case Outcomes and Judicial Decisions."* 

Using a high-dimensional Nigerian judicial dataset ($N = 15,000$ criminal adjudications spanning 2012–2025) enriched with longitudinal World Bank macro-governance surveillance indicators (2008–2025), this framework separates legitimate statutory sentencing drivers (offence gravity, criminal history, aggravating evidence) from unwarranted extra-legal and institutional asymmetries (legal representation tier, geopolitical zone, trial court hierarchy, pre-trial detention, plea mode, and defendant sex).

---

## Analytical Architecture

The pipeline (`R script for sentencing disparities_2.R`) executes an 8-stage workflow with a fixed random seed (`2026`) across all R and LibTorch engines:

1. **Macro-Governance API & Judicial Corpus Ingestion:**
   * Queries live World Bank Governance & Labor Indicators (`RL.EST`, `CC.EST`, `GE.EST`, `SL.UEM.1524.ZS`) for Nigeria (2008–2025) with automatic fallback imputation.
   * Automatically ingests the Mendeley Supreme Court of Nigeria dataset (`appeal_cases.csv`) if placed in `data/02_nga_judicial_sentencing_corpus/`, or generates the $N = 15,000$ benchmark judicial corpus (`nga_sentencing_big_data_15k.csv`).
   * Applies a stratified **70% / 15% / 15%** Train / Calibration / Held-Out Test partition.
2. **Orthogonal Causal Inference (`DoubleML` + `mlr3`):**
   * Estimates $5$-fold cross-fitted Partially Linear Regression (**PLR**) and Interactive Regression Model (**IRM**) Average Treatment Effects (ATE) using `ranger` nuisance learners.
3. **Heterogeneous Treatment Effects (`grf`):**
   * Trains a $1,000$-tree **Honest Causal Forest** to estimate case-level Conditional Average Treatment Effects ($\hat{\tau}(X_i)$) and runs omnibus Best Linear Predictor (BLP) calibration diagnostics.
4. **Gradient Boosting & Game-Theoretic Explainability (`lightgbm` + `shapviz`):**
   * Trains LightGBM classifiers and regressors and computes exact **TreeSHAP** global attributions, beeswarm distributions, and bivariate interaction dependencies.
5. **Deep Tabular Learning (`torch`):**
   * Implements a custom **Deep Tabular Residual Network (`TabularResNet`)** with `LayerNorm`, `SiLU` activations, residual skip connections, `Dropout(0.25)`, and `AdamW` optimization.
6. **Bayesian Nonparametric Regression (`dbarts`):**
   * Fits **Bayesian Additive Regression Trees (BART)** ($M = 100$ trees, $400$ post-burn-in MCMC draws) for posterior variable inclusion counts and $90\%$ Bayesian credible intervals.
7. **Distribution-Free Uncertainty Quantification (Split Conformal Prediction):**
   * Calibrates finite-sample $90\%$ prediction intervals ($\alpha = 0.10$) on the held-out calibration split to flag anomalously harsh and lenient sentencing outliers.
8. **Publication Export Engine:**
   * Automatically generates **28 summary/audit CSV tables** and **28 publication-ready 300 DPI figures** (including a 6-panel master synthesis dashboard).

---

## Repository Structure

```text
├── R script for sentencing disparities_2.R          # Main end-to-end R script
├── data/
│   ├── 01_nga_justice_macro_surveillance/           # World Bank governance indicators CSV
│   └── 02_nga_judicial_sentencing_corpus/           # Judicial corpus CSV (place appeal_cases.csv here if using Mendeley SCN data)
└── nga_sentencing_mldl_outputs/
    ├── tables/                                      # Table_01 to Table_28 (.csv)
    └── figures/                                     # Fig_01 to Fig_28 (.png, 300 DPI)
