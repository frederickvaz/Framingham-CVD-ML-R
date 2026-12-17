# ============================================================
# 09_calibration_and_publication_figures.R
# Framingham CVD ML Study - Peer Review Revision
#
# Purpose:
#   Generate publication-quality figures from FINAL,
#   previously generated analytical outputs.
#
# MAIN MANUSCRIPT FIGURES
#   Figure 2:
#     ROC curves for all 10 models
#
#   Figure 3:
#     Calibration plots for selected models
#     Logistic Regression, Stacked Ensemble, AdaBoost
#
# SUPPLEMENTARY FIGURES
#   Supplementary Figure S1:
#     Precision-Recall curves for all 10 models
#
#   Supplementary Figure S2:
#     Calibration plots for all 10 models
#
#   Supplementary Figure S3:
#     Stacked-model threshold comparison
#
# IMPORTANT:
#   - NO model fitting
#   - NO threshold derivation
#   - NO recalibration
#   - NO test-set optimization
#   - NO modification of deployed Shiny application
#
# Export:
#   JPEG
#   300 dpi
#   quality = 100
# ============================================================


# ============================================================
# 0. SETUP
# ============================================================

required_packages <- c(
  "here",
  "dplyr",
  "tidyr",
  "readr",
  "tibble",
  "ggplot2",
  "scales"
)

missing_packages <- required_packages[
  !sapply(
    required_packages,
    requireNamespace,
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

options(
  dplyr.summarise.inform = FALSE,
  scipen = 999
)

cat("\n============================================\n")
cat("PUBLICATION FIGURE GENERATION\n")
cat("============================================\n\n")


# ============================================================
# 1. OUTPUT DIRECTORIES
# ============================================================

dir.create(
  here::here("figures"),
  showWarnings = FALSE
)

dir.create(
  here::here("artifacts"),
  showWarnings = FALSE
)

dir.create(
  here::here("tables"),
  showWarnings = FALSE
)

dir.create(
  here::here("logs"),
  showWarnings = FALSE
)


# ============================================================
# 2. MODEL ORDER
# ============================================================

model_order <- c(
  "Logistic",
  "AdaBoost",
  "Stacked",
  "SVM",
  "RandomForest",
  "NaiveBayes",
  "XGBoost",
  "NeuralNet",
  "DecisionTree",
  "kNN"
)


# ============================================================
# 3. CONSISTENT MODEL COLOUR PALETTE
# ============================================================
#
# Same model always receives the same colour across figures.
#
# The palette combines readily distinguishable colours and
# remains interpretable when printed at journal scale.

model_colors <- c(
  
  "Logistic" =
    "#0072B2",
  
  "AdaBoost" =
    "#D55E00",
  
  "Stacked" =
    "#009E73",
  
  "SVM" =
    "#CC79A7",
  
  "RandomForest" =
    "#E69F00",
  
  "NaiveBayes" =
    "#56B4E9",
  
  "XGBoost" =
    "#7B3294",
  
  "NeuralNet" =
    "#1B9E77",
  
  "DecisionTree" =
    "#A6761D",
  
  "kNN" =
    "#666666"
)


# ============================================================
# 4. SELECTED CALIBRATION COLOURS
# ============================================================

selected_calibration_colors <- c(
  
  "Logistic" =
    model_colors["Logistic"],
  
  "Stacked" =
    model_colors["Stacked"],
  
  "AdaBoost" =
    model_colors["AdaBoost"]
)


# ============================================================
# 5. THRESHOLD METRIC COLOURS
# ============================================================

threshold_colors <- c(
  
  "Sensitivity" =
    "#0072B2",
  
  "Specificity" =
    "#D55E00",
  
  "F1 score" =
    "#009E73",
  
  "Balanced accuracy" =
    "#CC79A7"
)


# ============================================================
# 6. COMMON PUBLICATION THEME
# ============================================================

publication_theme <- function(base_size = 11) {
  
  ggplot2::theme_classic(
    base_size = base_size,
    base_family = "Arial"
  ) +
    
    ggplot2::theme(
      
      plot.title =
        ggplot2::element_text(
          face = "bold",
          size = base_size + 2,
          hjust = 0
        ),
      
      plot.subtitle =
        ggplot2::element_text(
          size = base_size,
          margin = ggplot2::margin(
            b = 8
          )
        ),
      
      axis.title =
        ggplot2::element_text(
          face = "bold",
          size = base_size
        ),
      
      axis.text =
        ggplot2::element_text(
          size = base_size - 1,
          colour = "black"
        ),
      
      legend.title =
        ggplot2::element_text(
          face = "bold"
        ),
      
      legend.text =
        ggplot2::element_text(
          size = base_size - 1
        ),
      
      strip.text =
        ggplot2::element_text(
          face = "bold",
          size = base_size
        ),
      
      strip.background =
        ggplot2::element_rect(
          fill = "grey95",
          colour = "grey40",
          linewidth = 0.5
        ),
      
      legend.position =
        "bottom",
      
      plot.margin =
        ggplot2::margin(
          t = 10,
          r = 10,
          b = 10,
          l = 10
        )
    )
}


# ============================================================
# 7. LOAD PERFORMANCE TABLE
# ============================================================

performance_path <- here::here(
  "tables",
  "publication_model_performance_table.csv"
)

if (!file.exists(performance_path)) {
  
  stop(
    "Missing publication_model_performance_table.csv. ",
    "Run Script 07 first.",
    call. = FALSE
  )
}

performance_table <- readr::read_csv(
  performance_path,
  show_col_types = FALSE
)


# ============================================================
# MAIN FIGURE 2
# ROC CURVES
# ============================================================


# ------------------------------------------------------------
# 8. LOAD ROC DATA
# ------------------------------------------------------------

roc_path <- here::here(
  "tables",
  "independent_test_roc_curve_data.csv"
)

if (!file.exists(roc_path)) {
  
  stop(
    "Missing independent_test_roc_curve_data.csv. ",
    "Run Script 07 first.",
    call. = FALSE
  )
}

roc_data <- readr::read_csv(
  roc_path,
  show_col_types = FALSE
)


# ------------------------------------------------------------
# 9. CREATE AUC LEGEND LABELS
# ------------------------------------------------------------

auc_labels <- performance_table %>%
  
  dplyr::select(
    Model,
    `ROC-AUC`
  ) %>%
  
  dplyr::mutate(
    
    ROC_Label =
      paste0(
        Model,
        " (AUC ",
        sprintf(
          "%.3f",
          `ROC-AUC`
        ),
        ")"
      )
  )


roc_data <- roc_data %>%
  
  dplyr::left_join(
    auc_labels,
    by = "Model"
  )


auc_label_order <- auc_labels %>%
  
  dplyr::mutate(
    
    Model =
      factor(
        Model,
        levels = model_order
      )
  ) %>%
  
  dplyr::arrange(
    Model
  ) %>%
  
  dplyr::pull(
    ROC_Label
  )


roc_data$ROC_Label <- factor(
  roc_data$ROC_Label,
  levels = auc_label_order
)


# Map labels to corresponding model colours

roc_color_map <- auc_labels %>%
  
  dplyr::mutate(
    
    Color =
      unname(
        model_colors[
          Model
        ]
      )
  )

roc_color_values <- setNames(
  roc_color_map$Color,
  roc_color_map$ROC_Label
)


# ------------------------------------------------------------
# 10. ROC PLOT
# ------------------------------------------------------------

roc_plot <- ggplot2::ggplot(
  roc_data,
  ggplot2::aes(
    x = FPR,
    y = Sensitivity,
    group = ROC_Label,
    colour = ROC_Label
  )
) +
  
  ggplot2::geom_line(
    linewidth = 0.9,
    alpha = 0.95
  ) +
  
  ggplot2::geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    colour = "grey45",
    linewidth = 0.7
  ) +
  
  ggplot2::scale_colour_manual(
    values = roc_color_values
  ) +
  
  ggplot2::coord_equal() +
  
  ggplot2::scale_x_continuous(
    limits = c(0, 1),
    breaks = seq(
      0,
      1,
      by = 0.2
    ),
    expand = c(0, 0)
  ) +
  
  ggplot2::scale_y_continuous(
    limits = c(0, 1),
    breaks = seq(
      0,
      1,
      by = 0.2
    ),
    expand = c(0, 0)
  ) +
  
  ggplot2::labs(
    x = "False positive rate (1 − specificity)",
    y = "Sensitivity",
    colour = "Model"
  ) +
  
  publication_theme(
    base_size = 11
  ) +
  
  ggplot2::theme(
    legend.position = "right"
  )


# ------------------------------------------------------------
# 11. EXPORT ROC
# ------------------------------------------------------------

ggplot2::ggsave(
  filename = here::here(
    "figures",
    "Figure_2_ROC_all_models.jpg"
  ),
  plot = roc_plot,
  device = "jpeg",
  width = 7.8,
  height = 6.0,
  units = "in",
  dpi = 300,
  quality = 100,
  bg = "white"
)

saveRDS(
  roc_plot,
  here::here(
    "artifacts",
    "Figure_2_ROC_plot.rds"
  )
)

cat(
  "Figure 2 saved: colour ROC curves.\n"
)


# =======================================================# ============================================================
# MAIN FIGURE 3
# SELECTED-MODEL CALIBRATION
# ============================================================


# ------------------------------------------------------------
# 12. LOAD CALIBRATION DATA
# ------------------------------------------------------------

calibration_data_path <- here::here(
  "tables",
  "independent_test_calibration_plot_data.csv"
)

calibration_summary_path <- here::here(
  "tables",
  "independent_test_calibration_summary.csv"
)

if (!file.exists(calibration_data_path)) {
  
  stop(
    "Missing independent_test_calibration_plot_data.csv. ",
    "Run Script 07 first.",
    call. = FALSE
  )
}

if (!file.exists(calibration_summary_path)) {
  
  stop(
    "Missing independent_test_calibration_summary.csv. ",
    "Run Script 07 first.",
    call. = FALSE
  )
}

calibration_data <- readr::read_csv(
  calibration_data_path,
  show_col_types = FALSE
)

calibration_summary <- readr::read_csv(
  calibration_summary_path,
  show_col_types = FALSE
)


# ------------------------------------------------------------
# 13. SELECT MAIN CALIBRATION MODELS
# ------------------------------------------------------------

calibration_models <- c(
  "Logistic",
  "Stacked",
  "AdaBoost"
)

calibration_plot_df <- calibration_data %>%
  dplyr::filter(
    Model %in% calibration_models
  )

calibration_plot_df$Model <- factor(
  calibration_plot_df$Model,
  levels = calibration_models
)


# ------------------------------------------------------------
# 14. COLOUR PALETTE FOR MAIN CALIBRATION FIGURE
# ------------------------------------------------------------

calibration_colors <- c(
  "Logistic" = "#0072B2",
  "Stacked"  = "#009E73",
  "AdaBoost" = "#D55E00"
)


# ------------------------------------------------------------
# 15. CREATE THREE-PANEL CALIBRATION FIGURE
# ------------------------------------------------------------

calibration_plot <- ggplot2::ggplot(
  calibration_plot_df,
  ggplot2::aes(
    x = Mean_Predicted,
    y = Observed_Proportion,
    colour = Model,
    group = Model
  )
) +
  
  # Perfect calibration reference
  ggplot2::geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    colour = "grey45",
    linewidth = 0.7
  ) +
  
  # Model-specific calibration curve
  ggplot2::geom_line(
    linewidth = 1.05
  ) +
  
  # Model-specific calibration points
  ggplot2::geom_point(
    size = 2.8
  ) +
  
  # Separate panel for each selected model
  ggplot2::facet_wrap(
    ~ Model,
    nrow = 1
  ) +
  
  # Explicit model colours
  ggplot2::scale_colour_manual(
    values = calibration_colors,
    drop = FALSE
  ) +
  
  # X axis
  ggplot2::scale_x_continuous(
    limits = c(0, 1),
    breaks = c(
      0,
      0.25,
      0.50,
      0.75,
      1
    ),
    labels = scales::label_percent(
      accuracy = 1
    ),
    expand = c(0, 0)
  ) +
  
  # Y axis
  ggplot2::scale_y_continuous(
    limits = c(0, 1),
    breaks = c(
      0,
      0.25,
      0.50,
      0.75,
      1
    ),
    labels = scales::label_percent(
      accuracy = 1
    ),
    expand = c(0, 0)
  ) +
  
  ggplot2::labs(
    x = "Mean predicted probability",
    y = "Observed CVD proportion"
  ) +
  
  publication_theme(
    base_size = 11
  ) +
  
  ggplot2::theme(
    
    # No legend required because each panel is labelled
    legend.position = "none",
    
    # Space between panels
    panel.spacing = grid::unit(
      1.2,
      "lines"
    ),
    
    # Slightly stronger facet headings
    strip.text = ggplot2::element_text(
      face = "bold",
      size = 12
    ),
    
    strip.background = ggplot2::element_rect(
      fill = "grey96",
      colour = "grey50",
      linewidth = 0.5
    )
  )


# ------------------------------------------------------------
# 15b. EXPORT MAIN CALIBRATION FIGURE
# ------------------------------------------------------------

ggplot2::ggsave(
  filename = here::here(
    "figures",
    "Figure_3_Calibration_selected_models.jpg"
  ),
  plot = calibration_plot,
  device = "jpeg",
  width = 9.0,
  height = 4.0,
  units = "in",
  dpi = 300,
  quality = 100,
  bg = "white"
)

saveRDS(
  calibration_plot,
  here::here(
    "artifacts",
    "Figure_3_Calibration_plot.rds"
  )
)

cat(
  "Figure 3 saved: colour three-panel calibration plot.\n"
)
# ============================================================
# SUPPLEMENTARY FIGURE S1
# PRECISION-RECALL CURVES
# ============================================================


# ------------------------------------------------------------
# 16. LOAD PR DATA
# ------------------------------------------------------------

pr_path <- here::here(
  "tables",
  "independent_test_pr_curve_data.csv"
)

if (!file.exists(pr_path)) {
  
  stop(
    "Missing independent_test_pr_curve_data.csv. ",
    "Run Script 07 first.",
    call. = FALSE
  )
}

pr_data <- readr::read_csv(
  pr_path,
  show_col_types = FALSE
)


# ------------------------------------------------------------
# 17. CREATE PR-AUC LABELS
# ------------------------------------------------------------

pr_auc_labels <- performance_table %>%
  
  dplyr::select(
    Model,
    `PR-AUC`
  ) %>%
  
  dplyr::mutate(
    
    PR_Label =
      paste0(
        Model,
        " (PR-AUC ",
        sprintf(
          "%.3f",
          `PR-AUC`
        ),
        ")"
      )
  )


pr_data <- pr_data %>%
  
  dplyr::left_join(
    pr_auc_labels,
    by = "Model"
  )


pr_label_order <- pr_auc_labels %>%
  
  dplyr::mutate(
    
    Model =
      factor(
        Model,
        levels = model_order
      )
  ) %>%
  
  dplyr::arrange(
    Model
  ) %>%
  
  dplyr::pull(
    PR_Label
  )


pr_data$PR_Label <- factor(
  pr_data$PR_Label,
  levels = pr_label_order
)


pr_color_map <- pr_auc_labels %>%
  
  dplyr::mutate(
    
    Color =
      unname(
        model_colors[
          Model
        ]
      )
  )


pr_color_values <- setNames(
  pr_color_map$Color,
  pr_color_map$PR_Label
)


# ------------------------------------------------------------
# 18. CALCULATE TEST-SET PREVALENCE
# ------------------------------------------------------------
#
# Prefer calculation directly from final test probabilities
# rather than relying on a manually entered prevalence.

test_probability_path <- here::here(
  "artifacts",
  "final_test_probabilities.rds"
)

if (!file.exists(test_probability_path)) {
  
  stop(
    "Missing final_test_probabilities.rds. ",
    "Run Script 06 first.",
    call. = FALSE
  )
}

test_probs <- readRDS(
  test_probability_path
)


test_prevalence <- mean(
  test_probs$CVD == "Yes"
)


# ------------------------------------------------------------
# 19. PR PLOT
# ------------------------------------------------------------

pr_plot <- ggplot2::ggplot(
  pr_data,
  ggplot2::aes(
    x = Recall,
    y = Precision,
    group = PR_Label,
    colour = PR_Label
  )
) +
  
  ggplot2::geom_line(
    linewidth = 0.9,
    alpha = 0.95
  ) +
  
  ggplot2::geom_hline(
    yintercept =
      test_prevalence,
    linetype = "dashed",
    colour = "grey45",
    linewidth = 0.7
  ) +
  
  ggplot2::scale_colour_manual(
    values =
      pr_color_values
  ) +
  
  ggplot2::scale_x_continuous(
    limits = c(0, 1),
    breaks = seq(
      0,
      1,
      by = 0.2
    ),
    expand = c(0, 0)
  ) +
  
  ggplot2::scale_y_continuous(
    limits = c(0, 1),
    breaks = seq(
      0,
      1,
      by = 0.2
    ),
    expand = c(0, 0)
  ) +
  
  ggplot2::labs(
    x = "Recall (sensitivity)",
    y = "Precision (positive predictive value)",
    colour = "Model"
  ) +
  
  publication_theme(
    base_size = 11
  ) +
  
  ggplot2::theme(
    legend.position = "right"
  )


# ------------------------------------------------------------
# 20. EXPORT PR FIGURE
# ------------------------------------------------------------

ggplot2::ggsave(
  filename = here::here(
    "figures",
    "Supplementary_Figure_S1_Precision_Recall_all_models.jpg"
  ),
  plot = pr_plot,
  device = "jpeg",
  width = 7.8,
  height = 6.0,
  units = "in",
  dpi = 300,
  quality = 100,
  bg = "white"
)

saveRDS(
  pr_plot,
  here::here(
    "artifacts",
    "Supplementary_Figure_S1_PR_plot.rds"
  )
)

cat(
  "Supplementary Figure S1 saved: colour PR curves.\n"
)


# ============================================================
# SUPPLEMENTARY FIGURE S2
# CALIBRATION OF ALL MODELS
# ============================================================


# ------------------------------------------------------------
# 21. PREPARE ALL-MODEL CALIBRATION DATA
# ------------------------------------------------------------

all_calibration_data <- calibration_data


all_calibration_data$Model <- factor(
  all_calibration_data$Model,
  levels = model_order
)


# ------------------------------------------------------------
# 22. FACETED ALL-MODEL CALIBRATION PLOT
# ------------------------------------------------------------

all_calibration_plot <- ggplot2::ggplot(
  all_calibration_data,
  ggplot2::aes(
    x = Mean_Predicted,
    y = Observed_Proportion,
    colour = Model
  )
) +
  
  ggplot2::geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    colour = "grey45",
    linewidth = 0.6
  ) +
  
  ggplot2::geom_line(
    linewidth = 0.9
  ) +
  
  ggplot2::geom_point(
    size = 2.0
  ) +
  
  ggplot2::facet_wrap(
    ~ Model,
    ncol = 3
  ) +
  
  ggplot2::scale_colour_manual(
    values =
      model_colors,
    drop = FALSE
  ) +
  
  ggplot2::scale_x_continuous(
    limits = c(0, 1),
    breaks = c(
      0,
      0.5,
      1
    ),
    labels =
      scales::label_percent(
        accuracy = 1
      )
  ) +
  
  ggplot2::scale_y_continuous(
    limits = c(0, 1),
    breaks = c(
      0,
      0.5,
      1
    ),
    labels =
      scales::label_percent(
        accuracy = 1
      )
  ) +
  
  ggplot2::labs(
    x = "Mean predicted probability",
    y = "Observed CVD proportion"
  ) +
  
  publication_theme(
    base_size = 10
  ) +
  
  ggplot2::theme(
    legend.position = "none"
  )


# ------------------------------------------------------------
# 23. EXPORT ALL-MODEL CALIBRATION
# ------------------------------------------------------------

ggplot2::ggsave(
  filename = here::here(
    "figures",
    "Supplementary_Figure_S2_Calibration_all_models.jpg"
  ),
  plot = all_calibration_plot,
  device = "jpeg",
  width = 8.5,
  height = 10.0,
  units = "in",
  dpi = 300,
  quality = 100,
  bg = "white"
)

saveRDS(
  all_calibration_plot,
  here::here(
    "artifacts",
    "Supplementary_Figure_S2_Calibration_plot.rds"
  )
)

cat(
  "Supplementary Figure S2 saved: all-model calibration.\n"
)


# ============================================================
# SUPPLEMENTARY FIGURE S3
# STACKED-MODEL THRESHOLD COMPARISON
# ============================================================


# ------------------------------------------------------------
# 24. LOAD LOCKED THRESHOLD RESULTS
# ------------------------------------------------------------

stacked_threshold_path <- here::here(
  "tables",
  "stacked_model_locked_threshold_performance.csv"
)

if (!file.exists(stacked_threshold_path)) {
  
  stop(
    "Missing stacked_model_locked_threshold_performance.csv. ",
    "Run Script 08 first.",
    call. = FALSE
  )
}

stacked_threshold <- readr::read_csv(
  stacked_threshold_path,
  show_col_types = FALSE
)


# ------------------------------------------------------------
# 25. ORDER THRESHOLD METHODS
# ------------------------------------------------------------

stacked_threshold$Method <- factor(
  stacked_threshold$Method,
  levels = c(
    "Fixed 0.50",
    "Youden",
    "Maximum F1"
  )
)


# ------------------------------------------------------------
# 26. CREATE DISPLAY LABELS
# ------------------------------------------------------------

stacked_threshold <- stacked_threshold %>%
  
  dplyr::mutate(
    
    Threshold_Label =
      dplyr::case_when(
        
        Method ==
          "Fixed 0.50" ~
          
          paste0(
            "Fixed 0.50\n(",
            sprintf(
              "%.3f",
              Threshold
            ),
            ")"
          ),
        
        Method ==
          "Youden" ~
          
          paste0(
            "Youden\n(",
            sprintf(
              "%.3f",
              Threshold
            ),
            ")"
          ),
        
        Method ==
          "Maximum F1" ~
          
          paste0(
            "Maximum F1\n(",
            sprintf(
              "%.3f",
              Threshold
            ),
            ")"
          ),
        
        TRUE ~
          as.character(
            Method
          )
      )
  )


# ------------------------------------------------------------
# 27. LONG-FORM THRESHOLD DATA
# ------------------------------------------------------------

stacked_threshold_long <- stacked_threshold %>%
  
  dplyr::select(
    Method,
    Threshold_Label,
    Sensitivity,
    Specificity,
    F1,
    Balanced_Accuracy
  ) %>%
  
  tidyr::pivot_longer(
    
    cols = c(
      Sensitivity,
      Specificity,
      F1,
      Balanced_Accuracy
    ),
    
    names_to =
      "Metric",
    
    values_to =
      "Value"
  ) %>%
  
  dplyr::mutate(
    
    Metric =
      dplyr::recode(
        
        Metric,
        
        "Sensitivity" =
          "Sensitivity",
        
        "Specificity" =
          "Specificity",
        
        "F1" =
          "F1 score",
        
        "Balanced_Accuracy" =
          "Balanced accuracy"
      )
  )


stacked_threshold_long$Metric <- factor(
  stacked_threshold_long$Metric,
  levels = c(
    "Sensitivity",
    "Specificity",
    "F1 score",
    "Balanced accuracy"
  )
)


stacked_threshold_long$Threshold_Label <- factor(
  stacked_threshold_long$Threshold_Label,
  levels =
    stacked_threshold$
    Threshold_Label
)


# ------------------------------------------------------------
# 28. COLOUR THRESHOLD PLOT
# ------------------------------------------------------------

threshold_plot <- ggplot2::ggplot(
  stacked_threshold_long,
  ggplot2::aes(
    x = Threshold_Label,
    y = Value,
    group = Metric,
    colour = Metric,
    shape = Metric
  )
) +
  
  ggplot2::geom_line(
    linewidth = 1.0
  ) +
  
  ggplot2::geom_point(
    size = 3.3
  ) +
  
  ggplot2::scale_colour_manual(
    values =
      threshold_colors
  ) +
  
  ggplot2::scale_shape_manual(
    values = c(
      "Sensitivity" = 16,
      "Specificity" = 17,
      "F1 score" = 15,
      "Balanced accuracy" = 18
    )
  ) +
  
  ggplot2::scale_y_continuous(
    limits = c(0, 1),
    breaks = seq(
      0,
      1,
      by = 0.1
    ),
    labels =
      scales::label_percent(
        accuracy = 1
      ),
    expand = c(0, 0)
  ) +
  
  ggplot2::labs(
    x = "Threshold strategy (probability cut-off)",
    y = "Performance",
    colour = "Metric",
    shape = "Metric"
  ) +
  
  publication_theme(
    base_size = 11
  ) +
  
  ggplot2::theme(
    legend.position = "bottom"
  )


# ------------------------------------------------------------
# 29. EXPORT THRESHOLD FIGURE
# ------------------------------------------------------------

ggplot2::ggsave(
  filename = here::here(
    "figures",
    "Supplementary_Figure_S3_Stacked_threshold_comparison.jpg"
  ),
  plot = threshold_plot,
  device = "jpeg",
  width = 7.2,
  height = 5.6,
  units = "in",
  dpi = 300,
  quality = 100,
  bg = "white"
)

saveRDS(
  threshold_plot,
  here::here(
    "artifacts",
    "Supplementary_Figure_S3_Stacked_threshold_plot.rds"
  )
)

cat(
  "Supplementary Figure S3 saved: threshold comparison.\n"
)


# ============================================================
# 30. CALIBRATION NUMERICAL SUMMARY FOR CAPTION/TABLE
# ============================================================
#
# Keep numerical calibration statistics outside the plot.
# This avoids long, clipped legends and makes the figure
# cleaner for journal publication.

selected_calibration_summary <- calibration_summary %>%
  
  dplyr::filter(
    Model %in%
      calibration_models
  ) %>%
  
  dplyr::mutate(
    Model =
      factor(
        Model,
        levels = calibration_models
      )
  ) %>%
  
  dplyr::arrange(
    Model
  )


readr::write_csv(
  selected_calibration_summary,
  here::here(
    "tables",
    "selected_model_calibration_summary_for_figure3.csv"
  )
)


# ============================================================
# 31. FIGURE MANIFEST
# ============================================================

figure_manifest <- tibble::tribble(
  
  ~Location,
  ~Figure,
  ~Filename,
  ~Purpose,
  
  "Main manuscript",
  "Figure 2",
  "Figure_2_ROC_all_models.jpg",
  "Independent test-set ROC curves for nine base models and stacked ensemble",
  
  "Main manuscript",
  "Figure 3",
  "Figure_3_Calibration_selected_models.jpg",
  "Independent test-set calibration for Logistic Regression, Stacked Ensemble and AdaBoost",
  
  "Supplementary",
  "Figure S1",
  "Supplementary_Figure_S1_Precision_Recall_all_models.jpg",
  "Independent test-set precision-recall curves for all ten models",
  
  "Supplementary",
  "Figure S2",
  "Supplementary_Figure_S2_Calibration_all_models.jpg",
  "Independent test-set calibration plots for all ten models",
  
  "Supplementary",
  "Figure S3",
  "Supplementary_Figure_S3_Stacked_threshold_comparison.jpg",
  "Classification performance of stacked ensemble at fixed and OOF-derived locked thresholds"
)


readr::write_csv(
  figure_manifest,
  here::here(
    "tables",
    "publication_figure_manifest.csv"
  )
)


# ============================================================
# 32. SAVE COLOUR PALETTE
# ============================================================

palette_table <- tibble::tibble(
  
  Model =
    names(
      model_colors
    ),
  
  Colour =
    unname(
      model_colors
    )
)


readr::write_csv(
  palette_table,
  here::here(
    "tables",
    "publication_model_colour_palette.csv"
  )
)


# ============================================================
# 33. SAVE SESSION INFORMATION
# ============================================================

writeLines(
  capture.output(
    sessionInfo()
  ),
  here::here(
    "logs",
    "sessionInfo_script09.txt"
  )
)


# ============================================================
# 34. HUMAN-READABLE REPORT
# ============================================================

report_path <- here::here(
  "logs",
  "publication_figures_report.txt"
)


sink(
  report_path
)


cat(
  "PUBLICATION FIGURE GENERATION REPORT\n"
)

cat(
  "====================================\n\n"
)


cat(
  "Figures generated exclusively from finalized analytical ",
  "outputs from Scripts 07 and 08.\n\n"
)


cat(
  "No model fitting was performed.\n"
)

cat(
  "No threshold optimization was performed.\n"
)

cat(
  "No recalibration was performed.\n"
)

cat(
  "No deployed Shiny application files were modified.\n\n"
)


cat(
  "Figure format: JPEG\n"
)

cat(
  "Resolution: 300 dpi\n"
)

cat(
  "JPEG quality: 100\n"
)

cat(
  "Colour figures: YES\n\n"
)


cat(
  "Figure manifest:\n"
)

print(
  figure_manifest
)


cat(
  "\nSelected-model calibration summary:\n"
)

print(
  selected_calibration_summary
)


sink()


# ============================================================
# 35. FINAL CONSOLE SUMMARY
# ============================================================

cat(
  "\n============================================\n"
)

cat(
  "SCRIPT 09 COMPLETE\n"
)

cat(
  "============================================\n\n"
)


cat(
  "MAIN MANUSCRIPT FIGURES\n"
)

cat(
  "  Figure 2: ROC curves\n"
)

cat(
  "  Figure 3: Selected-model calibration\n\n"
)


cat(
  "SUPPLEMENTARY FIGURES\n"
)

cat(
  "  Figure S1: Precision-Recall curves\n"
)

cat(
  "  Figure S2: All-model calibration\n"
)

cat(
  "  Figure S3: Stacked threshold comparison\n\n"
)


cat(
  "All figures:\n"
)

cat(
  "  Colour: YES\n"
)

cat(
  "  Format: JPEG\n"
)

cat(
  "  Resolution: 300 dpi\n"
)

cat(
  "  JPEG quality: 100\n\n"
)


cat(
  "No analytical results were modified.\n"
)

cat(
  "Existing deployed Shiny application was not modified.\n"
)