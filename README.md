# Revisiting the Framingham Heart Study: R code for an end-to-end machine learning pipeline for cardiovascular disease prediction
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25367359.svg)](https://doi.org/10.5281/zenodo.25367359)

## Overview

This repository contains the R analysis code and reproducibility outputs accompanying the manuscript **“Revisiting the Framingham Heart Study: An R Programming-Based End-to-End Machine Learning Pipeline for Cardiovascular Disease Prediction.”**

The workflow evaluates nine supervised machine-learning models and a logistic-regression stacking ensemble using baseline data from a secondary Kaggle redistribution of Framingham Heart Study data. The analysis includes dataset provenance checks, baseline cohort construction, leakage-aware preprocessing, fold-specific SMOTENC, out-of-fold stacking, independent test-set evaluation, threshold analysis, calibration, complete-case sensitivity analysis, statistical comparisons, and SHAP-based model interpretation.

The interactive Shiny deployment is a companion implementation and is **not included in this software archive**. The live research/educational dashboard is available at:

https://frederick-vaz.shinyapps.io/CVD-Prediction-Framingham/

The dashboard is not a validated 10-year cardiovascular risk calculator, diagnostic tool, or clinical decision-support system.

## Data source and outcome

The source dataset is a secondary redistribution of Framingham Heart Study data obtained from Kaggle:

https://www.kaggle.com/datasets/shreyjain601/framingham-heart-study

The dataset was accessed on **15 June 2026** and is listed by Kaggle under the **CC0: Public Domain** licence. The analysis uses 4,434 unique participants at the PERIOD 1 baseline examination. The binary outcome indicates whether a cardiovascular disease event was recorded during the available follow-up. It should **not** be interpreted as a fixed 10-year risk outcome.

Because the dataset is a secondary redistribution rather than direct access to the original Framingham Heart Study research database, its complete provenance, preprocessing history, completeness, and fidelity to the original database cannot be independently verified.

## Repository structure

```text
.
├── R/          # Sequential analysis scripts (01–12) and flowchart code
├── data/       # Source and derived analysis datasets
├── tables/     # Audit, model-performance and publication tables
├── figures/    # Manuscript and supplementary figures
├── logs/       # Analysis reports and session information
├── README.md
├── LICENSE
├── CITATION.cff
└── Framingham-CVD-ML-R.Rproj
```

Generated `.rds` intermediate objects are intentionally omitted from this archive. They are recreated by the numbered scripts during sequential execution.

## Analysis workflow

Run the scripts from the project root in numerical order:

1. `R/01_dataset_provenance_and_structure.R`
2. `R/02_baseline_cohort_and_missingness.R`
3. `R/03_final_predictor_specification_and_split.R`
4. `R/04_preprocessing_and_resampling_framework.R`
5. `R/05_base_model_training_and_oof.R`
6. `R/06_stacking_and_final_model_fitting.R`
7. `R/07_independent_test_evaluation.R`
8. `R/08_oof_threshold_optimization.R`
9. `R/09_calibration_and_publication_figures.R`
10. `R/10_complete_case_sensitivity_analysis_final.R`
11. `R/11_final_statistical_comparisons_and_metric_CIs.R`
12. `R/12_Logistic_XGBoost_SHAP.R`

`R/flowchart_parallel.R` generates the manuscript workflow figure and can be run separately.

Scripts use project-relative paths through `here::here()`. Open `Framingham-CVD-ML-R.Rproj` or otherwise run R from the repository root.

## Modelling framework

The primary analysis uses 13 baseline predictors and a stratified 70:30 training/test split. Preprocessing parameters are estimated using training data only. During five-fold cross-validation, imputation, scaling where required, and SMOTENC are estimated within each analysis fold and applied to its corresponding assessment fold. The independent test set is not oversampled and is not used for model fitting, meta-learner fitting, or threshold selection.

The nine base models are:

- Logistic Regression
- Random Forest
- Decision Tree
- XGBoost
- Support Vector Machine
- Neural Network
- k-Nearest Neighbours
- AdaBoost
- Naïve Bayes

Out-of-fold probabilities from the nine base learners are used to fit a prespecified logistic-regression meta-learner. Final base models are then refitted on the complete training set and evaluated on the independent test set.

## Main R packages

The workflow uses the following packages across the numbered scripts:

`here`, `readr`, `dplyr`, `tibble`, `tidyr`, `purrr`, `stringr`, `recipes`, `themis`, `caret`, `randomForest`, `rpart`, `xgboost`, `e1071`, `nnet`, `class`, `ada`, `pROC`, `PRROC`, `ggplot2`, `scales`, `patchwork`, `shapviz`, `DiagrammeR`, `DiagrammeRsvg`, `rsvg`, and `magick`.

Exact package and R-version information generated during the analysis is available in `logs/sessionInfo_script*.txt`.

## Key outputs

The `tables/` directory contains the audit trail and principal numerical outputs, including:

- baseline cohort and missingness summaries;
- train/test split and leakage checks;
- preprocessing and SMOTENC audits;
- model hyperparameters and out-of-fold diagnostics;
- independent test-set performance;
- AUROC confidence intervals and DeLong comparisons;
- threshold-performance analyses;
- calibration summaries;
- complete-case sensitivity analysis; and
- SHAP importance and explainability audit outputs.

The `figures/` directory contains the principal ROC, calibration, SHAP, threshold, and workflow figures used in or prepared for the manuscript.

## Reproducibility note

Random splitting and cross-validation specifications are fixed within the analysis scripts and the corresponding audit outputs are included. The frozen train/test identifiers and derived datasets are retained under `data/` to permit verification of the reported analysis.

## Licence

The **R code in this repository** is released under the MIT License; see `LICENSE`.

The included Framingham dataset is a secondary Kaggle redistribution listed under **CC0: Public Domain**. The MIT licence applies to the software/code authored for this project and does not replace the dataset's CC0 status or the rights associated with the original Framingham Heart Study.


## Citation and archival

This repository is permanently archived on Zenodo.

- Manuscript reproducibility release (v1.0.2):
  https://doi.org/10.5281/zenodo.25367360
- All versions (concept DOI):
  https://doi.org/10.5281/zenodo.25367359

For reproducibility of the analyses reported in the associated
manuscript, please cite the version-specific DOI.

## Author

**Frederick Vaz**  
Department of Community Medicine  
Goa Medical College, Goa, India

## Disclaimer

This repository is provided for research and educational purposes. The models have not undergone external, temporal, or prospective validation and must not be used for patient management or clinical decision-making.
