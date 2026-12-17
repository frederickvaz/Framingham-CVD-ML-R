# ============================================================
# 12_logistic_xgboost_SHAP.R
# Framingham CVD ML Study - Peer Review Revision
#
# MAIN MANUSCRIPT
# Figure 4: Two-panel SHAP beeswarm
#           A. Logistic regression
#           B. XGBoost
#
# SUPPLEMENTARY
# Figure S4: Two-panel mean absolute SHAP
#            A. Logistic regression
#            B. XGBoost
#
# Both analyses:
#   - Final fitted models from Script 06
#   - Same 1,330 independent-test participants
#   - Original 13 clinical predictors
#   - SHAP contributions on LOG-ODDS scale
#
# NO model retraining
# NO recipe refitting
# NO test-set optimization
# NO threshold modification
# ============================================================


# ============================================================
# 0. PACKAGES
# ============================================================

required_packages <- c(
  "here",
  "dplyr",
  "readr",
  "tibble",
  "recipes",
  "themis",
  "xgboost",
  "shapviz",
  "ggplot2",
  "patchwork"
)

missing_packages <- required_packages[
  !vapply(
    required_packages,
    requireNamespace,
    logical(1),
    quietly = TRUE
  )
]

if (length(missing_packages) > 0) {
  install.packages(
    missing_packages,
    repos = "https://cloud.r-project.org"
  )
}

invisible(
  lapply(
    required_packages,
    library,
    character.only = TRUE
  )
)

set.seed(42)

for (folder in c(
  "figures",
  "artifacts",
  "tables",
  "logs"
)) {
  dir.create(
    here::here(folder),
    showWarnings = FALSE,
    recursive = TRUE
  )
}


# ============================================================
# 1. LOAD SAVED SCRIPT 06 ARTIFACTS
# ============================================================

load_artifact <- function(filename) {
  
  path <- here::here(
    "artifacts",
    filename
  )
  
  if (!file.exists(path)) {
    stop(
      "Missing artifact: ",
      path,
      "\nRun Script 06 first.",
      call. = FALSE
    )
  }
  
  readRDS(path)
}


models <- load_artifact(
  "final_base_models.rds"
)

recipe_fit <- load_artifact(
  "final_recipe_unscaled.rds"
)

train_raw <- load_artifact(
  "train_raw_frozen.rds"
)

test_raw <- load_artifact(
  "test_raw_frozen.rds"
)

test_probs <- load_artifact(
  "final_test_probabilities.rds"
)

feature_definitions <- load_artifact(
  "matrix_feature_definitions.rds"
)

model_bundle <- load_artifact(
  "revision_model_bundle.rds"
)


logistic_model <- models$Logistic

xgb_model <- models$XGBoost

predictors <- model_bundle$final_predictors


# ============================================================
# 2. INITIAL VALIDATION
# ============================================================

stopifnot(
  inherits(logistic_model, "glm"),
  inherits(xgb_model, "xgb.Booster"),
  
  nrow(test_raw) == 1330,
  nrow(test_probs) == 1330,
  
  length(predictors) == 13,
  
  !anyDuplicated(test_raw$RANDID),
  !anyDuplicated(test_probs$RANDID),
  
  identical(
    as.character(test_raw$RANDID),
    as.character(test_probs$RANDID)
  )
)

cat(
  "\nSaved models and test participants validated.\n"
)


# ============================================================
# 3. APPLY EXISTING FITTED PREPROCESSING
# ============================================================

# IMPORTANT:
# bake() uses training-derived preprocessing parameters.
#
# SMOTENC is skipped during bake because the original
# recipe was constructed with skip = TRUE.
#
# This preserves the original participants.
#
# Do NOT use prep() again.
# Do NOT use juice() for the background distribution.


train_processed <- recipes::bake(
  recipe_fit,
  new_data = dplyr::select(
    train_raw,
    -RANDID
  )
)

test_processed <- recipes::bake(
  recipe_fit,
  new_data = dplyr::select(
    test_raw,
    -RANDID
  )
)


stopifnot(
  nrow(train_processed) == nrow(train_raw),
  
  nrow(test_processed) == nrow(test_raw),
  
  all(predictors %in% names(train_processed)),
  
  all(predictors %in% names(test_processed)),
  
  !anyNA(train_processed[predictors]),
  
  !anyNA(test_processed[predictors])
)


cat(
  "\nTraining-derived preprocessing successfully applied.\n"
)


# ============================================================
# 4. VALIDATION HELPER
# ============================================================

check_predictions <- function(
    actual,
    expected,
    tolerance,
    label
) {
  
  stopifnot(
    length(actual) == length(expected)
  )
  
  difference <- max(
    abs(
      as.numeric(actual) -
        as.numeric(expected)
    )
  )
  
  if (
    !is.finite(difference) ||
    difference > tolerance
  ) {
    
    stop(
      label,
      " FAILED. Maximum absolute difference = ",
      difference,
      call. = FALSE
    )
  }
  
  cat(
    label,
    " PASSED. Maximum difference = ",
    signif(difference, 6),
    "\n",
    sep = ""
  )
  
  invisible(difference)
}


# ============================================================
# 5. HELPER: AGGREGATE ENCODED SHAP CONTRIBUTIONS
# ============================================================

# For example:
#   SEX1 and SEX2 -> SEX
#
# Grouping is based on model.matrix()'s assign attribute.
# This is safer than guessing variable names from prefixes.


aggregate_shap <- function(
    shap_matrix,
    assignment,
    term_labels,
    original_predictors
) {
  
  stopifnot(
    is.matrix(shap_matrix),
    
    ncol(shap_matrix) ==
      length(assignment)
  )
  
  if (
    anyNA(assignment) ||
    any(assignment < 1) ||
    any(assignment > length(term_labels))
  ) {
    
    stop(
      "Invalid model-matrix assignment.",
      call. = FALSE
    )
  }
  
  original_term <- term_labels[
    assignment
  ]
  
  if (
    !setequal(
      unique(original_term),
      original_predictors
    )
  ) {
    
    stop(
      "Encoded predictors do not match original predictors.",
      call. = FALSE
    )
  }
  
  result <- sapply(
    original_predictors,
    
    function(variable) {
      
      rowSums(
        shap_matrix[
          ,
          original_term == variable,
          drop = FALSE
        ]
      )
    }
  )
  
  result <- as.matrix(result)
  
  colnames(result) <- original_predictors
  
  result
}


# ============================================================
# 6. LOGISTIC REGRESSION: DESIGN MATRICES
# ============================================================

# For a linear logistic model:
#
# SHAP_j = beta_j * (x_j - reference_mean_j)
#
# Contributions are on the log-odds scale.
#
# The reference distribution is the original training
# cohort after imputation, WITHOUT synthetic SMOTENC data.


logistic_terms <- stats::delete.response(
  stats::terms(logistic_model)
)


make_logistic_matrix <- function(data) {
  
  stats::model.matrix(
    logistic_terms,
    
    data = data,
    
    contrasts.arg =
      logistic_model$contrasts,
    
    xlev =
      logistic_model$xlevels
  )
}


logistic_background <- make_logistic_matrix(
  train_processed
)

logistic_test <- make_logistic_matrix(
  test_processed
)


if (
  !identical(
    colnames(logistic_background),
    colnames(logistic_test)
  )
) {
  
  stop(
    "Logistic design matrices are not aligned.",
    call. = FALSE
  )
}


# ============================================================
# 7. LOGISTIC REGRESSION: EXACT SHAP
# ============================================================

coefficients_logistic <- stats::coef(
  logistic_model
)


if (
  anyNA(coefficients_logistic) ||
  !setequal(
    names(coefficients_logistic),
    colnames(logistic_test)
  )
) {
  
  stop(
    "Logistic coefficients are missing or misaligned.",
    call. = FALSE
  )
}


coefficients_logistic <-
  coefficients_logistic[
    colnames(logistic_test)
  ]


intercept_position <- which(
  colnames(logistic_test) ==
    "(Intercept)"
)


if (length(intercept_position) != 1) {
  
  stop(
    "Expected exactly one logistic intercept.",
    call. = FALSE
  )
}


predictor_positions <- setdiff(
  seq_len(ncol(logistic_test)),
  intercept_position
)


logistic_test_x <- logistic_test[
  ,
  predictor_positions,
  drop = FALSE
]


logistic_background_x <- logistic_background[
  ,
  predictor_positions,
  drop = FALSE
]


beta <- coefficients_logistic[
  predictor_positions
]


reference_means <- colMeans(
  logistic_background_x
)


# Exact linear-model contributions

logistic_shap_encoded <- sweep(
  logistic_test_x,
  2,
  reference_means,
  FUN = "-"
)


logistic_shap_encoded <- sweep(
  logistic_shap_encoded,
  2,
  beta,
  FUN = "*"
)


# Reference prediction on log-odds scale

logistic_baseline <- unname(
  coefficients_logistic[intercept_position] +
    sum(
      reference_means * beta
    )
)


# Map encoded terms to original variables

logistic_assignment <- attr(
  logistic_test,
  "assign"
)[
  predictor_positions
]


logistic_term_labels <- attr(
  logistic_terms,
  "term.labels"
)


logistic_shap <- aggregate_shap(
  shap_matrix = logistic_shap_encoded,
  
  assignment = logistic_assignment,
  
  term_labels = logistic_term_labels,
  
  original_predictors = predictors
)


# ============================================================
# 8. VERIFY LOGISTIC SHAP RECONSTRUCTION
# ============================================================

logistic_probability_from_shap <- stats::plogis(
  logistic_baseline +
    rowSums(logistic_shap)
)


logistic_probability_direct <- as.numeric(
  stats::predict(
    logistic_model,
    
    newdata = test_processed,
    
    type = "response"
  )
)


check_predictions(
  logistic_probability_from_shap,
  
  logistic_probability_direct,
  
  tolerance = 1e-8,
  
  label = "Logistic SHAP reconstruction"
)


check_predictions(
  logistic_probability_direct,
  
  test_probs$Logistic,
  
  tolerance = 1e-6,
  
  label = "Logistic frozen predictions"
)


# ============================================================
# 9. XGBOOST: RECONSTRUCT EXACT TEST MATRIX
# ============================================================

xgb_test_df <- dplyr::select(
  test_processed,
  
  dplyr::all_of(predictors)
)


xgb_terms <- stats::terms(
  ~ . - 1,
  
  data = xgb_test_df
)


xgb_matrix <- stats::model.matrix(
  xgb_terms,
  
  data = xgb_test_df
)


# Capture original-variable assignment before reordering.

xgb_original_assignment <- attr(
  xgb_matrix,
  "assign"
)


xgb_term_labels <- attr(
  xgb_terms,
  "term.labels"
)


xgb_variable_mapping <- stats::setNames(
  xgb_term_labels[
    xgb_original_assignment
  ],
  
  colnames(xgb_matrix)
)


# Use the exact feature order saved by Script 06.

expected_xgb_features <-
  feature_definitions$xgboost


if (
  !setequal(
    colnames(xgb_matrix),
    expected_xgb_features
  )
) {
  
  stop(
    "XGBoost feature mismatch with Script 06.",
    call. = FALSE
  )
}


xgb_matrix <- xgb_matrix[
  ,
  expected_xgb_features,
  drop = FALSE
]


xgb_assignment <- match(
  xgb_variable_mapping[
    expected_xgb_features
  ],
  
  xgb_term_labels
)


# ============================================================
# 10. VERIFY XGBOOST PREDICTIONS
# ============================================================

xgb_probability <- as.numeric(
  stats::predict(
    xgb_model,
    
    newdata = xgb_matrix
  )
)


check_predictions(
  xgb_probability,
  
  test_probs$XGBoost,
  
  tolerance = 1e-5,
  
  label = "XGBoost frozen predictions"
)


# ============================================================
# 11. CALCULATE NATIVE XGBOOST SHAP
# ============================================================

# predcontrib = TRUE calculates native TreeSHAP.
#
# approxcontrib = FALSE avoids approximate contributions.
#
# For binary:logistic, contributions are on log-odds scale.


xgb_margin <- as.numeric(
  stats::predict(
    xgb_model,
    
    newdata = xgb_matrix,
    
    outputmargin = TRUE
  )
)


xgb_contributions <- stats::predict(
  xgb_model,
  
  newdata = xgb_matrix,
  
  predcontrib = TRUE,
  
  approxcontrib = FALSE
)


if (
  !is.matrix(xgb_contributions) ||
  nrow(xgb_contributions) != nrow(test_raw) ||
  ncol(xgb_contributions) !=
  ncol(xgb_matrix) + 1
) {
  
  stop(
    "Unexpected XGBoost SHAP dimensions.",
    call. = FALSE
  )
}


# Final column is baseline / BIAS.

xgb_shap_encoded <- xgb_contributions[
  ,
  seq_len(ncol(xgb_matrix)),
  drop = FALSE
]


colnames(xgb_shap_encoded) <-
  colnames(xgb_matrix)


xgb_bias <- xgb_contributions[
  ,
  ncol(xgb_contributions)
]


# ============================================================
# 12. VERIFY NATIVE XGBOOST SHAP
# ============================================================

check_predictions(
  rowSums(xgb_shap_encoded) + xgb_bias,
  
  xgb_margin,
  
  tolerance = 1e-4,
  
  label = "XGBoost SHAP margin reconstruction"
)


if (
  max(abs(xgb_bias - xgb_bias[1])) > 1e-5
) {
  
  stop(
    "XGBoost baseline varies unexpectedly.",
    call. = FALSE
  )
}


xgb_baseline <- as.numeric(
  xgb_bias[1]
)


# ============================================================
# 13. AGGREGATE XGBOOST SHAP TO ORIGINAL PREDICTORS
# ============================================================

xgb_shap <- aggregate_shap(
  shap_matrix = xgb_shap_encoded,
  
  assignment = xgb_assignment,
  
  term_labels = xgb_term_labels,
  
  original_predictors = predictors
)


check_predictions(
  stats::plogis(
    xgb_baseline +
      rowSums(xgb_shap)
  ),
  
  xgb_probability,
  
  tolerance = 1e-5,
  
  label = "Grouped XGBoost SHAP reconstruction"
)


cat(
  "\nBoth SHAP calculations validated successfully.\n"
)


# ============================================================
# 14. CLINICAL PREDICTOR LABELS
# ============================================================

pretty_labels <- c(
  
  AGE = "Age",
  
  TOTCHOL = "Total cholesterol",
  
  SYSBP = "Systolic BP",
  
  DIABP = "Diastolic BP",
  
  BMI = "BMI",
  
  HEARTRTE = "Heart rate",
  
  GLUCOSE = "Glucose",
  
  CIGPDAY = "Cigarettes/day",
  
  SEX = "Sex",
  
  CURSMOKE = "Current smoking",
  
  DIABETES = "Diabetes",
  
  BPMEDS = "BP medication",
  
  PREVHYP = "Previous hypertension"
  
)


if (
  !setequal(
    names(pretty_labels),
    predictors
  )
) {
  
  stop(
    "Clinical labels do not match predictors.",
    call. = FALSE
  )
}


# ============================================================
# 15. PREPARE FEATURE VALUES FOR BEESWARM COLOURS
# ============================================================

plot_features <- as.data.frame(
  test_processed[
    predictors
  ]
)


colnames(plot_features) <- unname(
  pretty_labels[predictors]
)


colnames(logistic_shap) <- unname(
  pretty_labels[predictors]
)


colnames(xgb_shap) <- unname(
  pretty_labels[predictors]
)


# Record factor coding for correct interpretation.

factor_codebook <- dplyr::bind_rows(
  lapply(
    predictors,
    
    function(variable) {
      
      x <- test_processed[[variable]]
      
      if (!is.factor(x)) {
        return(NULL)
      }
      
      tibble::tibble(
        Predictor = variable,
        
        Label =
          unname(pretty_labels[variable]),
        
        Colour_Code =
          seq_along(levels(x)),
        
        Factor_Level =
          levels(x)
      )
    }
  )
)


readr::write_csv(
  factor_codebook,
  
  here::here(
    "tables",
    "script12_categorical_colour_codebook.csv"
  )
)


# ============================================================
# 16. CREATE SHAPVIZ OBJECTS
# ============================================================

sv_logistic <- shapviz::shapviz(
  logistic_shap,
  
  X = plot_features,
  
  baseline = logistic_baseline
)


sv_xgb <- shapviz::shapviz(
  xgb_shap,
  
  X = plot_features,
  
  baseline = xgb_baseline
)


# ============================================================
# 17. COMMON FIGURE THEME
# ============================================================

publication_theme <- ggplot2::theme_minimal(
  base_size = 11,
  base_family = "sans"
) +
  
  ggplot2::theme(
    
    panel.grid.minor =
      ggplot2::element_blank(),
    
    panel.grid.major.y =
      ggplot2::element_blank(),
    
    plot.title =
      ggplot2::element_text(
        face = "bold",
        size = 12
      ),
    
    axis.title =
      ggplot2::element_text(
        face = "bold"
      ),
    
    axis.text.y =
      ggplot2::element_text(
        size = 9,
        colour = "black"
      ),
    
    legend.position = "bottom"
  )


# ============================================================
# 18. BEESWARM PLOTTING FUNCTION
# ============================================================

beeswarm_panel <- function(
    shap_object,
    panel_title
) {
  
  shapviz::sv_importance(
    shap_object,
    kind = "beeswarm",
    max_display = 13,
    bee_width = 0.33,
    bee_adjust = 0.6,
    color_bar_title = "Feature value",
    size = 0.85,
    alpha = 0.65
  ) +
    
    ggplot2::geom_vline(
      xintercept = 0,
      linetype = "dashed",
      colour = "grey45",
      linewidth = 0.4
    ) +
    
    ggplot2::labs(
      title = panel_title,
      x = "SHAP contribution to CVD log-odds",
      y = NULL
    ) +
    
    ggplot2::guides(
      colour = ggplot2::guide_colourbar(
        direction = "horizontal",
        title.position = "top",
        title.hjust = 0.5,
        barwidth = grid::unit(5, "cm"),
        barheight = grid::unit(0.35, "cm"),
        label.position = "bottom"
      ),
      fill = ggplot2::guide_colourbar(
        direction = "horizontal",
        title.position = "top",
        title.hjust = 0.5,
        barwidth = grid::unit(5, "cm"),
        barheight = grid::unit(0.35, "cm"),
        label.position = "bottom"
      )
    ) +
    
    publication_theme +
    
    ggplot2::theme(
      legend.position = "bottom",
      legend.direction = "horizontal",
      legend.title = ggplot2::element_text(
        size = 10,
        face = "bold"
      ),
      legend.text = ggplot2::element_text(
        size = 9
      ),
      legend.box.margin = ggplot2::margin(
        t = 2,
        b = 2
      )
    )
}

# ============================================================
# 19. CREATE MAIN MANUSCRIPT FIGURE
# ============================================================

beeswarm_logistic <- beeswarm_panel(
  sv_logistic,
  "A  Logistic regression"
)

beeswarm_xgb <- beeswarm_panel(
  sv_xgb,
  "B  XGBoost"
)

beeswarm_composite <-
  (
    beeswarm_logistic +
      beeswarm_xgb +
      patchwork::plot_layout(
        ncol = 2,
        guides = "collect"
      )
  ) &
  ggplot2::theme(
    legend.position = "bottom",
    legend.direction = "horizontal"
  )

# ============================================================
# 20. EXPORT MAIN FIGURE
# ============================================================

ggplot2::ggsave(
  filename = here::here(
    "figures",
    "Figure_4_SHAP_beeswarm_Logistic_XGBoost.jpg"
  ),
  plot = beeswarm_composite,
  device = "jpeg",
  width = 14.5,
  height = 6.2,
  units = "in",
  dpi = 300,
  quality = 100,
  bg = "white"
)

saveRDS(
  beeswarm_composite,
  here::here(
    "artifacts",
    "Figure_4_SHAP_beeswarm_plot.rds"
  )
)

# ============================================================
# 21. CALCULATE MEAN ABSOLUTE SHAP
# ============================================================

logistic_importance <- colMeans(
  abs(logistic_shap)
)


xgb_importance <- colMeans(
  abs(xgb_shap)
)


importance_table <- dplyr::bind_rows(
  
  tibble::tibble(
    
    Model = "Logistic regression",
    
    Predictor =
      names(logistic_importance),
    
    Mean_Absolute_SHAP =
      unname(logistic_importance)
    
  ),
  
  tibble::tibble(
    
    Model = "XGBoost",
    
    Predictor =
      names(xgb_importance),
    
    Mean_Absolute_SHAP =
      unname(xgb_importance)
    
  )
  
) |>
  
  dplyr::group_by(Model) |>
  
  dplyr::mutate(
    
    Within_Model_Rank =
      dplyr::min_rank(
        dplyr::desc(
          Mean_Absolute_SHAP
        )
      )
    
  ) |>
  
  dplyr::ungroup() |>
  
  dplyr::arrange(
    Model,
    Within_Model_Rank
  )


readr::write_csv(
  
  importance_table,
  
  here::here(
    "tables",
    
    "script12_mean_absolute_SHAP.csv"
  )
  
)


# ============================================================
# 22. MEAN ABSOLUTE SHAP BAR-PLOT FUNCTION
# ============================================================

bar_panel <- function(
    shap_object,
    panel_title,
    bar_colour
) {
  
  shapviz::sv_importance(
    
    shap_object,
    
    kind = "bar",
    
    max_display = 13,
    
    fill = bar_colour,
    
    show_numbers = TRUE,
    
    format_fun = function(x) {
      sprintf("%.3f", x)
    },
    
    number_size = 3
    
  ) +
    
    ggplot2::labs(
      
      title = panel_title,
      
      x = "Mean absolute SHAP (log-odds)",
      
      y = NULL
      
    ) +
    
    publication_theme +
    
    ggplot2::theme(
      legend.position = "none"
    ) +
    
    ggplot2::scale_x_continuous(
      
      expand = ggplot2::expansion(
        mult = c(0, 0.22)
      )
      
    )
}


# ============================================================
# 23. CREATE SUPPLEMENTARY MEAN SHAP FIGURE
# ============================================================

bar_logistic <- bar_panel(
  
  sv_logistic,
  
  "A  Logistic regression",
  
  "#0072B2"
  
)


bar_xgb <- bar_panel(
  
  sv_xgb,
  
  "B  XGBoost",
  
  "#D55E00"
  
)


bar_composite <- (
  
  bar_logistic +
    bar_xgb +
    
    patchwork::plot_layout(
      ncol = 2
    )
  
)


# ============================================================
# 24. EXPORT SUPPLEMENTARY FIGURE
# ============================================================

ggplot2::ggsave(
  
  filename = here::here(
    "figures",
    
    "Supplementary_Figure_S4_Mean_SHAP_Logistic_XGBoost.jpg"
  ),
  
  plot = bar_composite,
  
  device = "jpeg",
  
  width = 14.5,
  
  height = 7.6,
  
  units = "in",
  
  dpi = 300,
  
  quality = 100,
  
  bg = "white"
  
)


saveRDS(
  
  bar_composite,
  
  here::here(
    "artifacts",
    
    "Supplementary_Figure_S4_Mean_SHAP_plot.rds"
  )
  
)


cat(
  "\nSupplementary mean absolute SHAP figure saved.\n"
)


# ============================================================
# 25. SAVE SHAP OBJECTS
# ============================================================

saveRDS(
  
  list(
    
    Logistic = sv_logistic,
    
    XGBoost = sv_xgb
    
  ),
  
  here::here(
    "artifacts",
    
    "script12_SHAP_objects.rds"
  )
  
)


# ============================================================
# 26. EXPLAINABILITY AUDIT
# ============================================================

shap_audit <- tibble::tibble(
  
  Model = c(
    "Logistic regression",
    "XGBoost"
  ),
  
  Test_N = nrow(test_raw),
  
  Predictors = length(predictors),
  
  Baseline_Log_Odds = c(
    logistic_baseline,
    xgb_baseline
  ),
  
  Baseline_Probability = stats::plogis(
    c(
      logistic_baseline,
      xgb_baseline
    )
  ),
  
  SHAP_Scale = "CVD log-odds",
  
  Reference = c(
    
    "Original training cohort after imputation",
    
    "Native XGBoost tree reference"
    
  )
  
)


readr::write_csv(
  
  shap_audit,
  
  here::here(
    "tables",
    
    "script12_explainability_audit.csv"
  )
  
)


print(shap_audit)


# ============================================================
# 27. SESSION INFORMATION
# ============================================================

writeLines(
  
  capture.output(
    sessionInfo()
  ),
  
  here::here(
    "logs",
    
    "sessionInfo_script12.txt"
  )
  
)


# ============================================================
# 28. FINAL SUMMARY
# ============================================================

cat(
  
  "\n============================================\n",
  
  "SCRIPT 12 COMPLETE\n",
  
  "============================================\n\n",
  
  "MAIN MANUSCRIPT:\n",
  
  "Figure_4_SHAP_beeswarm_Logistic_XGBoost.jpg\n\n",
  
  "SUPPLEMENTARY:\n",
  
  "Supplementary_Figure_S4_Mean_SHAP_Logistic_XGBoost.jpg\n\n",
  
  "TABLE:\n",
  
  "script12_mean_absolute_SHAP.csv\n\n",
  
  "No models retrained.\n",
  
  "No thresholds modified.\n",
  
  "No test outcomes used in SHAP calculation.\n",
  
  sep = ""
  
)

##Final Check#####
library(readr)
library(dplyr)

codebook <- read_csv(
  here::here(
    "tables",
    "script12_categorical_colour_codebook.csv"
  ),
  show_col_types = FALSE
)

codebook |>
  filter(
    Predictor %in% c(
      "SEX",
      "CURSMOKE",
      "DIABETES",
      "BPMEDS",
      "PREVHYP"
    )
  ) |>
  print(n = Inf)


# ============================================================
# FINAL SHAP VERIFICATION
# ============================================================

library(here)
library(readr)

# 1. Load saved objects
shap_objects <- readRDS(
  here("artifacts", "script12_SHAP_objects.rds")
)

models <- readRDS(
  here("artifacts", "final_base_models.rds")
)

test_probs <- readRDS(
  here("artifacts", "final_test_probabilities.rds")
)

importance <- read_csv(
  here("tables", "script12_mean_absolute_SHAP.csv"),
  show_col_types = FALSE
)

# ============================================================
# 2. Verify SHAP prediction reconstruction
# ============================================================

check_shap <- function(object, expected_prob, model_name) {
  
  shap_values <- object$S
  baseline <- object$baseline
  
  reconstructed_prob <- plogis(
    baseline + rowSums(shap_values)
  )
  
  max_difference <- max(
    abs(reconstructed_prob - expected_prob)
  )
  
  cat(
    "\n", model_name,
    "\nMaximum absolute difference: ",
    format(max_difference, scientific = TRUE),
    "\n",
    sep = ""
  )
  
  if (!is.finite(max_difference) ||
      max_difference > 1e-5) {
    stop(model_name, ": SHAP reconstruction FAILED")
  }
  
  cat("SHAP reconstruction: PASSED\n")
}

check_shap(
  shap_objects$Logistic,
  test_probs$Logistic,
  "Logistic regression"
)

check_shap(
  shap_objects$XGBoost,
  test_probs$XGBoost,
  "XGBoost"
)

# ============================================================
# 3. Check unrounded cigarettes/day SHAP importance
# ============================================================

cat("\nCIGARETTES/DAY: UNROUNDED SHAP IMPORTANCE\n")

print(
  importance[
    importance$Predictor == "Cigarettes/day",
  ],
  n = Inf,
  width = Inf
)

# ============================================================
# 4. Examine fitted logistic coefficient
# ============================================================

cat("\nLOGISTIC REGRESSION COEFFICIENT\n")

print(
  coef(models$Logistic)[
    grepl(
      "CIGPDAY",
      names(coef(models$Logistic))
    )
  ],
  digits = 12
)

# ============================================================
# 5. Examine actual SHAP values
# ============================================================

cig_shap <- shap_objects$Logistic$S[
  , "Cigarettes/day"
]

cat("\nCIGARETTES/DAY SHAP DISTRIBUTION\n")

print(
  summary(cig_shap),
  digits = 12
)

cat(
  "\nMean absolute SHAP:",
  format(
    mean(abs(cig_shap)),
    digits = 12,
    scientific = TRUE
  ),
  "\n"
)

cat(
  "Number of non-zero SHAP values:",
  sum(cig_shap != 0),
  "\n"
)

