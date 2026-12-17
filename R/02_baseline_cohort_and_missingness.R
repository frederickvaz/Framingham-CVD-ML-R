# ============================================================
# 02_baseline_cohort_and_missingness.R
# Framingham CVD ML Study - Peer Review Revision
#
# Purpose:
#   1. Construct one-record-per-participant baseline cohort
#      using PERIOD == 1
#   2. Confirm analytical sample size and CVD distribution
#   3. Describe baseline variable structure
#   4. Quantify missingness for all variables
#   5. Quantify missingness for candidate model predictors
#   6. Inspect HDL-C / LDL-C missingness specifically
#   7. Identify potentially unusable or post-baseline variables
#   8. Check categorical coding and numerical plausibility
#   9. Save a clean, unimputed baseline dataset for later steps
#
# IMPORTANT:
#   - No imputation
#   - No train/test split
#   - No SMOTE
#   - No model fitting
#   - No changes to deployed Shiny app or original artifacts
# ============================================================


# ------------------------------------------------------------
# 0. SETUP
# ------------------------------------------------------------

required_packages <- c(
  "here",
  "dplyr",
  "tidyr",
  "readr",
  "tibble",
  "stringr",
  "purrr"
)

missing_packages <- required_packages[
  !sapply(required_packages, requireNamespace, quietly = TRUE)
]

if (length(missing_packages) > 0) {
  install.packages(missing_packages)
}

invisible(
  lapply(required_packages, library, character.only = TRUE)
)

options(
  dplyr.summarise.inform = FALSE,
  scipen = 999
)

cat("\n============================================\n")
cat("BASELINE COHORT & MISSINGNESS AUDIT\n")
cat("============================================\n\n")


# ------------------------------------------------------------
# 1. CREATE OUTPUT DIRECTORIES
# ------------------------------------------------------------

dir.create(here::here("data"),      showWarnings = FALSE)
dir.create(here::here("artifacts"), showWarnings = FALSE)
dir.create(here::here("tables"),    showWarnings = FALSE)
dir.create(here::here("logs"),      showWarnings = FALSE)


# ------------------------------------------------------------
# 2. READ ORIGINAL RAW DATA
# ------------------------------------------------------------

data_path <- here::here(
  "data",
  "Framingham Dataset.csv"
)

if (!file.exists(data_path)) {
  stop(
    paste0(
      "\nDataset not found at:\n",
      data_path,
      "\n\nPlace 'Framingham Dataset.csv' inside Revision/data/"
    ),
    call. = FALSE
  )
}

df_raw <- read.csv(
  data_path,
  stringsAsFactors = FALSE,
  check.names = FALSE
)

cat("Raw dataset loaded.\n")
cat("Rows: ", nrow(df_raw), "\n")
cat("Columns: ", ncol(df_raw), "\n\n")


# ------------------------------------------------------------
# 3. CONFIRM REQUIRED STRUCTURAL VARIABLES
# ------------------------------------------------------------

required_structure_vars <- c(
  "RANDID",
  "PERIOD",
  "CVD"
)

missing_structure_vars <- setdiff(
  required_structure_vars,
  names(df_raw)
)

if (length(missing_structure_vars) > 0) {
  stop(
    "Required variables missing: ",
    paste(missing_structure_vars, collapse = ", "),
    call. = FALSE
  )
}


# ------------------------------------------------------------
# 4. CONSTRUCT BASELINE COHORT
# ------------------------------------------------------------

baseline <- df_raw %>%
  dplyr::filter(PERIOD == 1)

cat("Baseline cohort created using PERIOD == 1.\n\n")

baseline_checks <- tibble::tibble(
  metric = c(
    "Baseline records",
    "Unique RANDID values",
    "Duplicate RANDID values at baseline",
    "Baseline CVD = 0",
    "Baseline CVD = 1"
  ),
  value = c(
    nrow(baseline),
    dplyr::n_distinct(baseline$RANDID),
    sum(duplicated(baseline$RANDID)),
    sum(baseline$CVD == 0, na.rm = TRUE),
    sum(baseline$CVD == 1, na.rm = TRUE)
  )
)

print(baseline_checks)

readr::write_csv(
  baseline_checks,
  here::here(
    "tables",
    "baseline_cohort_checks.csv"
  )
)


# ------------------------------------------------------------
# 5. CVD OUTCOME DISTRIBUTION
# ------------------------------------------------------------

baseline_cvd_distribution <- baseline %>%
  dplyr::count(CVD, name = "n") %>%
  dplyr::mutate(
    percent = round(
      100 * n / sum(n),
      2
    )
  )

cat("\nBaseline CVD distribution:\n")
print(baseline_cvd_distribution)

readr::write_csv(
  baseline_cvd_distribution,
  here::here(
    "tables",
    "baseline_cvd_distribution.csv"
  )
)


# ------------------------------------------------------------
# 6. VARIABLE STRUCTURE AT BASELINE
# ------------------------------------------------------------

baseline_variable_structure <- tibble::tibble(
  variable = names(baseline),
  class = vapply(
    baseline,
    function(x) paste(class(x), collapse = ", "),
    character(1)
  ),
  unique_values = vapply(
    baseline,
    function(x) dplyr::n_distinct(x, na.rm = TRUE),
    integer(1)
  ),
  missing_n = vapply(
    baseline,
    function(x) sum(is.na(x)),
    integer(1)
  ),
  missing_pct = round(
    vapply(
      baseline,
      function(x) mean(is.na(x)) * 100,
      numeric(1)
    ),
    2
  )
)

readr::write_csv(
  baseline_variable_structure,
  here::here(
    "tables",
    "baseline_variable_structure.csv"
  )
)


# ------------------------------------------------------------
# 7. MISSINGNESS FOR ALL BASELINE VARIABLES
# ------------------------------------------------------------

baseline_missingness <- baseline_variable_structure %>%
  dplyr::select(
    variable,
    missing_n,
    missing_pct
  ) %>%
  dplyr::arrange(
    dplyr::desc(missing_pct),
    variable
  )

cat("\n============================================\n")
cat("BASELINE MISSINGNESS - ALL VARIABLES\n")
cat("============================================\n")

print(
  baseline_missingness,
  n = nrow(baseline_missingness)
)

readr::write_csv(
  baseline_missingness,
  here::here(
    "tables",
    "baseline_missingness_all_variables.csv"
  )
)


# ------------------------------------------------------------
# 8. ORIGINAL MODEL PREDICTORS
# ------------------------------------------------------------

original_predictors <- c(
  "AGE",
  "SEX",
  "TOTCHOL",
  "SYSBP",
  "DIABP",
  "BMI",
  "HEARTRTE",
  "GLUCOSE",
  "CIGPDAY",
  "CURSMOKE",
  "DIABETES",
  "BPMEDS",
  "PREVHYP"
)

predictor_presence <- tibble::tibble(
  variable = original_predictors,
  present = original_predictors %in% names(baseline)
)

cat("\nOriginal model predictor presence:\n")
print(predictor_presence)

readr::write_csv(
  predictor_presence,
  here::here(
    "tables",
    "original_predictor_presence.csv"
  )
)


# ------------------------------------------------------------
# 9. ORIGINAL PREDICTOR MISSINGNESS
# ------------------------------------------------------------

present_predictors <- intersect(
  original_predictors,
  names(baseline)
)

original_predictor_missingness <- baseline_variable_structure %>%
  dplyr::filter(
    variable %in% present_predictors
  ) %>%
  dplyr::select(
    variable,
    class,
    unique_values,
    missing_n,
    missing_pct
  ) %>%
  dplyr::arrange(
    dplyr::desc(missing_pct)
  )

cat("\n============================================\n")
cat("MISSINGNESS - ORIGINAL MODEL PREDICTORS\n")
cat("============================================\n")

print(original_predictor_missingness)

readr::write_csv(
  original_predictor_missingness,
  here::here(
    "tables",
    "original_predictor_missingness.csv"
  )
)


# ------------------------------------------------------------
# 10. HDL-C / LDL-C AUDIT
# ------------------------------------------------------------

lipid_candidates <- c(
  "HDLC",
  "LDLC",
  "HDL",
  "LDL"
)

lipid_vars <- intersect(
  lipid_candidates,
  names(baseline)
)

if (length(lipid_vars) > 0) {
  
  lipid_missingness <- baseline_variable_structure %>%
    dplyr::filter(
      variable %in% lipid_vars
    ) %>%
    dplyr::select(
      variable,
      class,
      unique_values,
      missing_n,
      missing_pct
    )
  
  cat("\n============================================\n")
  cat("HDL / LDL BASELINE MISSINGNESS\n")
  cat("============================================\n")
  
  print(lipid_missingness)
  
  readr::write_csv(
    lipid_missingness,
    here::here(
      "tables",
      "baseline_hdl_ldl_missingness.csv"
    )
  )
  
  # Descriptive statistics where observed
  lipid_summary <- purrr::map_dfr(
    lipid_vars,
    function(v) {
      
      x <- suppressWarnings(
        as.numeric(baseline[[v]])
      )
      
      tibble::tibble(
        variable = v,
        observed_n = sum(!is.na(x)),
        missing_n = sum(is.na(x)),
        missing_pct = round(mean(is.na(x)) * 100, 2),
        mean = mean(x, na.rm = TRUE),
        sd = stats::sd(x, na.rm = TRUE),
        median = stats::median(x, na.rm = TRUE),
        min = min(x, na.rm = TRUE),
        max = max(x, na.rm = TRUE)
      )
    }
  )
  
  print(lipid_summary)
  
  readr::write_csv(
    lipid_summary,
    here::here(
      "tables",
      "baseline_hdl_ldl_summary.csv"
    )
  )
  
} else {
  
  cat(
    "\nNo HDLC/LDLC/HDL/LDL variables found in baseline dataset.\n"
  )
}


# ------------------------------------------------------------
# 11. DESCRIPTIVE STATISTICS FOR ORIGINAL CONTINUOUS PREDICTORS
# ------------------------------------------------------------

continuous_predictors <- intersect(
  c(
    "AGE",
    "TOTCHOL",
    "SYSBP",
    "DIABP",
    "BMI",
    "HEARTRTE",
    "GLUCOSE",
    "CIGPDAY",
    "HDLC",
    "LDLC"
  ),
  names(baseline)
)

continuous_summary <- purrr::map_dfr(
  continuous_predictors,
  function(v) {
    
    x <- suppressWarnings(
      as.numeric(baseline[[v]])
    )
    
    tibble::tibble(
      variable = v,
      n = sum(!is.na(x)),
      missing_n = sum(is.na(x)),
      missing_pct = round(
        mean(is.na(x)) * 100,
        2
      ),
      mean = mean(x, na.rm = TRUE),
      sd = stats::sd(x, na.rm = TRUE),
      median = stats::median(x, na.rm = TRUE),
      q1 = as.numeric(
        stats::quantile(
          x,
          0.25,
          na.rm = TRUE
        )
      ),
      q3 = as.numeric(
        stats::quantile(
          x,
          0.75,
          na.rm = TRUE
        )
      ),
      min = min(x, na.rm = TRUE),
      max = max(x, na.rm = TRUE)
    )
  }
)

cat("\n============================================\n")
cat("CONTINUOUS PREDICTOR SUMMARY\n")
cat("============================================\n")

print(continuous_summary)

readr::write_csv(
  continuous_summary,
  here::here(
    "tables",
    "baseline_continuous_predictor_summary.csv"
  )
)


# ------------------------------------------------------------
# 12. CATEGORICAL PREDICTOR CODING
# ------------------------------------------------------------

categorical_predictors <- intersect(
  c(
    "SEX",
    "CURSMOKE",
    "DIABETES",
    "BPMEDS",
    "PREVHYP"
  ),
  names(baseline)
)

categorical_level_summary <- purrr::map_dfr(
  categorical_predictors,
  function(v) {
    
    baseline %>%
      dplyr::count(
        .data[[v]],
        name = "n"
      ) %>%
      dplyr::mutate(
        variable = v,
        percent = round(
          100 * n / sum(n),
          2
        )
      ) %>%
      dplyr::rename(
        level = 1
      ) %>%
      dplyr::select(
        variable,
        level,
        n,
        percent
      )
  }
)

cat("\n============================================\n")
cat("CATEGORICAL PREDICTOR CODING\n")
cat("============================================\n")

print(categorical_level_summary)

readr::write_csv(
  categorical_level_summary,
  here::here(
    "tables",
    "baseline_categorical_predictor_levels.csv"
  )
)


# ------------------------------------------------------------
# 13. SIMPLE PLAUSIBILITY LIMITS
# ------------------------------------------------------------
# These are screening limits only.
# Values outside them are flagged for review;
# they are NOT automatically removed.

plausibility_limits <- tibble::tribble(
  ~variable,   ~lower, ~upper,
  "AGE",          18,    100,
  "TOTCHOL",       50,    700,
  "HDLC",           5,    200,
  "LDLC",           5,    500,
  "SYSBP",         60,    300,
  "DIABP",         30,    180,
  "BMI",           10,     80,
  "HEARTRTE",      25,    220,
  "GLUCOSE",       30,    600,
  "CIGPDAY",        0,    100
)

plausibility_results <- purrr::map_dfr(
  seq_len(nrow(plausibility_limits)),
  function(i) {
    
    v <- plausibility_limits$variable[i]
    
    if (!v %in% names(baseline)) {
      return(
        tibble::tibble(
          variable = v,
          lower_limit = plausibility_limits$lower[i],
          upper_limit = plausibility_limits$upper[i],
          below_lower_n = NA_integer_,
          above_upper_n = NA_integer_,
          total_flagged_n = NA_integer_
        )
      )
    }
    
    x <- suppressWarnings(
      as.numeric(baseline[[v]])
    )
    
    lower <- plausibility_limits$lower[i]
    upper <- plausibility_limits$upper[i]
    
    below <- sum(
      x < lower,
      na.rm = TRUE
    )
    
    above <- sum(
      x > upper,
      na.rm = TRUE
    )
    
    tibble::tibble(
      variable = v,
      lower_limit = lower,
      upper_limit = upper,
      below_lower_n = below,
      above_upper_n = above,
      total_flagged_n = below + above
    )
  }
)

cat("\n============================================\n")
cat("PLAUSIBILITY SCREEN\n")
cat("============================================\n")

print(plausibility_results)

readr::write_csv(
  plausibility_results,
  here::here(
    "tables",
    "baseline_plausibility_screen.csv"
  )
)


# ------------------------------------------------------------
# 14. LIST VARIABLES THAT MAY BE STRUCTURAL / FOLLOW-UP RELATED
# ------------------------------------------------------------

followup_name_patterns <- c(
  "^TIME",
  "TIME$",
  "PERIOD",
  "CVD",
  "DEATH",
  "EVENT",
  "FOLLOW",
  "RANDID"
)

followup_regex <- paste(
  followup_name_patterns,
  collapse = "|"
)

potential_followup_variables <- tibble::tibble(
  variable = names(baseline)
) %>%
  dplyr::filter(
    stringr::str_detect(
      toupper(variable),
      followup_regex
    )
  )

cat("\nPotential structural/follow-up variables:\n")
print(potential_followup_variables)

readr::write_csv(
  potential_followup_variables,
  here::here(
    "tables",
    "potential_followup_variables.csv"
  )
)


# ------------------------------------------------------------
# 15. BASELINE VARIABLES WITH HIGH MISSINGNESS
# ------------------------------------------------------------

missingness_thresholds <- baseline_missingness %>%
  dplyr::mutate(
    missingness_category = dplyr::case_when(
      missing_pct == 0 ~ "None",
      missing_pct < 5 ~ "<5%",
      missing_pct < 20 ~ "5-<20%",
      missing_pct < 50 ~ "20-<50%",
      TRUE ~ ">=50%"
    )
  )

readr::write_csv(
  missingness_thresholds,
  here::here(
    "tables",
    "baseline_missingness_categories.csv"
  )
)

high_missingness_variables <- missingness_thresholds %>%
  dplyr::filter(
    missing_pct >= 20
  )

cat("\nVariables with >=20% baseline missingness:\n")
print(high_missingness_variables)

readr::write_csv(
  high_missingness_variables,
  here::here(
    "tables",
    "baseline_high_missingness_variables.csv"
  )
)


# ------------------------------------------------------------
# 16. MISSINGNESS BY CVD OUTCOME
# ------------------------------------------------------------

missingness_by_cvd <- purrr::map_dfr(
  present_predictors,
  function(v) {
    
    baseline %>%
      dplyr::group_by(CVD) %>%
      dplyr::summarise(
        n_group = dplyr::n(),
        missing_n = sum(
          is.na(.data[[v]])
        ),
        missing_pct = round(
          mean(
            is.na(.data[[v]])
          ) * 100,
          2
        ),
        .groups = "drop"
      ) %>%
      dplyr::mutate(
        variable = v
      ) %>%
      dplyr::select(
        variable,
        CVD,
        n_group,
        missing_n,
        missing_pct
      )
  }
)

cat("\n============================================\n")
cat("ORIGINAL PREDICTOR MISSINGNESS BY CVD\n")
cat("============================================\n")

print(missingness_by_cvd)

readr::write_csv(
  missingness_by_cvd,
  here::here(
    "tables",
    "original_predictor_missingness_by_cvd.csv"
  )
)


# ------------------------------------------------------------
# 17. COMPLETE-CASE AVAILABILITY FOR ORIGINAL PREDICTORS
# ------------------------------------------------------------

if (length(present_predictors) > 0) {
  
  complete_case_original <- stats::complete.cases(
    baseline[
      c(
        present_predictors,
        "CVD"
      )
    ]
  )
  
  complete_case_summary <- tibble::tibble(
    metric = c(
      "Total baseline participants",
      "Complete cases for original predictors + CVD",
      "Participants with >=1 missing original predictor",
      "Complete-case percentage"
    ),
    value = c(
      nrow(baseline),
      sum(complete_case_original),
      sum(!complete_case_original),
      round(
        mean(complete_case_original) * 100,
        2
      )
    )
  )
  
  cat("\n============================================\n")
  cat("COMPLETE-CASE AVAILABILITY\n")
  cat("============================================\n")
  
  print(complete_case_summary)
  
  readr::write_csv(
    complete_case_summary,
    here::here(
      "tables",
      "original_predictor_complete_case_summary.csv"
    )
  )
}


# ------------------------------------------------------------
# 18. SAVE UNIMPUTED BASELINE ANALYTICAL DATASET
# ------------------------------------------------------------
# Keep RANDID at this stage for traceability.
# Do NOT use RANDID as a model predictor later.

baseline_analysis <- baseline %>%
  dplyr::select(
    dplyr::any_of(
      c(
        "RANDID",
        "PERIOD",
        "TIME",
        "TIMECVD",
        original_predictors,
        "HDLC",
        "LDLC",
        "CVD"
      )
    )
  )

saveRDS(
  baseline_analysis,
  here::here(
    "artifacts",
    "baseline_analysis_unimputed.rds"
  )
)

readr::write_csv(
  baseline_analysis,
  here::here(
    "data",
    "baseline_analysis_unimputed.csv"
  )
)


# ------------------------------------------------------------
# 19. SAVE FULL BASELINE COHORT
# ------------------------------------------------------------

saveRDS(
  baseline,
  here::here(
    "artifacts",
    "baseline_full_period1.rds"
  )
)


# ------------------------------------------------------------
# 20. SAVE AUDIT OBJECT
# ------------------------------------------------------------

audit_02 <- list(
  baseline_checks = baseline_checks,
  baseline_cvd_distribution = baseline_cvd_distribution,
  baseline_variable_structure = baseline_variable_structure,
  baseline_missingness = baseline_missingness,
  predictor_presence = predictor_presence,
  original_predictor_missingness =
    original_predictor_missingness,
  continuous_summary = continuous_summary,
  categorical_level_summary =
    categorical_level_summary,
  plausibility_results =
    plausibility_results,
  potential_followup_variables =
    potential_followup_variables,
  missingness_by_cvd =
    missingness_by_cvd
)

if (exists("lipid_missingness")) {
  audit_02$lipid_missingness <-
    lipid_missingness
}

if (exists("lipid_summary")) {
  audit_02$lipid_summary <-
    lipid_summary
}

if (exists("complete_case_summary")) {
  audit_02$complete_case_summary <-
    complete_case_summary
}

saveRDS(
  audit_02,
  here::here(
    "artifacts",
    "baseline_cohort_missingness_audit.rds"
  )
)


# ------------------------------------------------------------
# 21. WRITE HUMAN-READABLE REPORT
# ------------------------------------------------------------

report_path <- here::here(
  "logs",
  "baseline_cohort_missingness_report.txt"
)

sink(report_path)

cat(
  "BASELINE COHORT AND MISSINGNESS AUDIT\n"
)

cat(
  "=====================================\n\n"
)

cat(
  "Analytical baseline definition:\n",
  "PERIOD == 1\n\n"
)

cat(
  "Baseline cohort checks:\n"
)

print(baseline_checks)

cat(
  "\nBaseline CVD distribution:\n"
)

print(baseline_cvd_distribution)

cat(
  "\nOriginal predictor missingness:\n"
)

print(original_predictor_missingness)

if (exists("lipid_missingness")) {
  
  cat(
    "\nHDL / LDL missingness:\n"
  )
  
  print(lipid_missingness)
}

cat(
  "\nContinuous predictor summary:\n"
)

print(continuous_summary)

cat(
  "\nCategorical predictor coding:\n"
)

print(categorical_level_summary)

cat(
  "\nPlausibility screen:\n"
)

print(plausibility_results)

cat(
  "\nVariables with >=20% missingness:\n"
)

print(high_missingness_variables)

cat(
  "\nOriginal predictor missingness by CVD:\n"
)

print(missingness_by_cvd)

if (exists("complete_case_summary")) {
  
  cat(
    "\nComplete-case availability:\n"
  )
  
  print(complete_case_summary)
}

sink()


# ------------------------------------------------------------
# 22. FINAL CONSOLE SUMMARY
# ------------------------------------------------------------

cat("\n============================================\n")
cat("BASELINE AUDIT COMPLETE\n")
cat("============================================\n\n")

cat(
  "Analytical baseline participants: ",
  nrow(baseline),
  "\n",
  sep = ""
)

cat(
  "Unique participants: ",
  dplyr::n_distinct(baseline$RANDID),
  "\n",
  sep = ""
)

cat(
  "CVD events: ",
  sum(baseline$CVD == 1, na.rm = TRUE),
  " (",
  round(
    100 * mean(baseline$CVD == 1, na.rm = TRUE),
    2
  ),
  "%)\n",
  sep = ""
)

cat(
  "No CVD: ",
  sum(baseline$CVD == 0, na.rm = TRUE),
  " (",
  round(
    100 * mean(baseline$CVD == 0, na.rm = TRUE),
    2
  ),
  "%)\n\n",
  sep = ""
)

cat(
  "Important outputs:\n",
  "  tables/baseline_missingness_all_variables.csv\n",
  "  tables/original_predictor_missingness.csv\n",
  "  tables/baseline_hdl_ldl_missingness.csv (if variables exist)\n",
  "  tables/baseline_continuous_predictor_summary.csv\n",
  "  tables/baseline_categorical_predictor_levels.csv\n",
  "  tables/baseline_plausibility_screen.csv\n",
  "  tables/original_predictor_complete_case_summary.csv\n",
  "  data/baseline_analysis_unimputed.csv\n",
  "  logs/baseline_cohort_missingness_report.txt\n\n",
  sep = ""
)

cat(
  "No imputation or modelling has been performed.\n",
  "Review these outputs before deciding the final predictor set ",
  "and missing-data strategy.\n"
)