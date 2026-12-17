# Suggested Zenodo record metadata

## Upload type
Software

## Title
Revisiting the Framingham Heart Study: R code for an end-to-end machine learning pipeline for cardiovascular disease prediction

## Version
1.0.0

## Creator
Frederick Vaz  
Department of Community Medicine, Goa Medical College, Goa, India

## Description
R code and reproducibility outputs accompanying the manuscript “Revisiting the Framingham Heart Study: An R Programming-Based End-to-End Machine Learning Pipeline for Cardiovascular Disease Prediction.” The archive contains a sequential R workflow for dataset provenance assessment, baseline cohort construction, leakage-aware preprocessing, fold-specific SMOTENC, nine supervised machine-learning models, out-of-fold logistic stacking, independent test-set evaluation, threshold analysis, calibration, complete-case sensitivity analysis, statistical comparisons, SHAP-based model interpretation, and publication figures/tables. The analysis uses a secondary CC0 redistribution of Framingham Heart Study data obtained from Kaggle. The software and outputs are intended for research and educational use and are not validated for clinical decision-making.

## Licence
MIT License — applies to the analysis software/code.

The included Kaggle dataset is separately identified in `DATA_LICENSE_AND_PROVENANCE.md` as CC0: Public Domain.

## Suggested keywords
- cardiovascular disease
- Framingham Heart Study
- machine learning
- R programming
- stacking ensemble
- calibration
- threshold analysis
- SHAP
- reproducible research

## Related resource
Live companion research/educational dashboard:
https://frederick-vaz.shinyapps.io/CVD-Prediction-Framingham/

The Shiny `app.R` source is intentionally not part of this Zenodo software archive.

## After Zenodo assigns a DOI
1. Add the Zenodo DOI/badge to `README.md` if maintaining a GitHub repository.
2. Add the DOI to `CITATION.cff` as `doi: "10.xxxx/zenodo.xxxxx"` in the next repository release if desired.
3. Add the DOI to the manuscript Code Availability statement.
