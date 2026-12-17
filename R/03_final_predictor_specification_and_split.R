# ============================================================
# 03_final_predictor_specification_and_split.R
# Framingham CVD ML Study - Peer Review Revision
#
# Purpose:
#   1. Load the Period-1 baseline cohort
#   2. Define the final predictor set
#   3. Recode outcome and categorical predictors consistently
#   4. Exclude HDL-C / LDL-C from the primary model because
#      they are entirely unavailable at baseline
#   5. Create ONE reproducible stratified 70:30 participant-level
#      train/test split
#   6. Save train/test participant IDs and raw unimputed datasets
#   7. Report exact sample sizes and CVD prevalence
#
# IMPORTANT:
#   - No imputation
#   - No scaling
#   - No SMOTE
#   - No cross-validation
#   - No model fitting
#   - No threshold optimization
#   - Test set is frozen after this script
# ============================================================


# ------------------------------------------------------------
# 0. SETUP
# ------------------------------------------------------------

required_packages <- c(
  "here",
  "dplyr",
  "readr",
  "tibble",
  "caret"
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

set.seed(123)

cat("\n============================================\n")
cat("FINAL PREDICTOR SPECIFICATION & SPLIT\n")
cat("============================================\n\n")


# ------------------------------------------------------------
# 1. CREATE OUTPUT DIRECTORIES
# ------------------------------------------------------------

dir.create(here::here("data"),      showWarnings = FALSE)
dir.create(here::here("artifacts"), showWarnings = FALSE)
dir.create(here::here("tables"),    showWarnings = FALSE)
dir.create(here::here("logs"),      showWarnings = FALSE)


# ------------------------------------------------------------
# 2. LOAD BASELINE PERIOD-1 DATASET
# ------------------------------------------------------------

baseline_path <- here::here(
  "artifacts",
  "baseline_full_period1.rds"
)

if (!file.exists(baseline_path)) {
  stop(
    paste0(
      "\nMissing file:\n",
      baseline_path,
      "\n\nRun 02_baseline_cohort_and_missingness.R first."
    ),
    call. = FALSE
  )
}

baseline <- readRDS(baseline_path)

cat("Baseline dataset loaded.\n")
cat("Rows: ", nrow(baseline), "\n")
cat(
  "Unique RANDID: ",
  dplyr::n_distinct(baseline$RANDID),
  "\n\n"
)


# ------------------------------------------------------------
# 3. DEFINE FINAL PRIMARY PREDICTOR SET
# ------------------------------------------------------------

final_predictors <- c(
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

outcome_var <- "CVD"
id_var      <- "RANDID"

required_vars <- c(
  id_var,
  final_predictors,
  outcome_var
)

missing_vars <- setdiff(
  required_vars,
  names(baseline)
)

if (length(missing_vars) > 0) {
  stop(
    "Required variables missing from baseline dataset: ",
    paste(missing_vars, collapse = ", "),
    call. = FALSE
  )
}


# ------------------------------------------------------------
# 4. CONFIRM ONE RECORD PER PARTICIPANT
# ------------------------------------------------------------

if (anyDuplicated(baseline$RANDID) > 0) {
  stop(
    "Duplicate RANDID values detected in baseline cohort. ",
    "Expected exactly one Period-1 record per participant.",
    call. = FALSE
  )
}

if (nrow(baseline) != dplyr::n_distinct(baseline$RANDID)) {
  stop(
    "Baseline row count does not equal number of unique participants.",
    call. = FALSE
  )
}


# ------------------------------------------------------------
# 5. CREATE PRIMARY ANALYTICAL DATASET
# ------------------------------------------------------------

analysis_df <- baseline %>%
  dplyr::select(
    dplyr::all_of(
      c(
        id_var,
        final_predictors,
        outcome_var
      )
    )
  )


# ------------------------------------------------------------
# 6. STANDARDIZE OUTCOME CODING
# ------------------------------------------------------------

# Accept either numeric 0/1 or already-labelled factor/character.
if (is.numeric(analysis_df$CVD) ||
    is.integer(analysis_df$CVD)) {
  
  bad_outcome_values <- setdiff(
    sort(unique(analysis_df$CVD)),
    c(0, 1)
  )
  
  if (length(bad_outcome_values) > 0) {
    stop(
      "Unexpected CVD values: ",
      paste(bad_outcome_values, collapse = ", "),
      call. = FALSE
    )
  }
  
  analysis_df$CVD <- factor(
    analysis_df$CVD,
    levels = c(0, 1),
    labels = c("No", "Yes")
  )
  
} else {
  
  outcome_chr <- as.character(
    analysis_df$CVD
  )
  
  valid_chr <- c(
    "0", "1",
    "No", "Yes"
  )
  
  bad_values <- setdiff(
    unique(outcome_chr),
    valid_chr
  )
  
  if (length(bad_values) > 0) {
    stop(
      "Unexpected CVD values: ",
      paste(bad_values, collapse = ", "),
      call. = FALSE
    )
  }
  
  outcome_chr <- dplyr::case_when(
    outcome_chr %in% c("0", "No")  ~ "No",
    outcome_chr %in% c("1", "Yes") ~ "Yes",
    TRUE ~ NA_character_
  )
  
  analysis_df$CVD <- factor(
    outcome_chr,
    levels = c("No", "Yes")
  )
}


# ------------------------------------------------------------
# 7. STANDARDIZE CATEGORICAL PREDICTORS
# ------------------------------------------------------------
# Keep original coding conceptually, but convert to factors.
#
# SEX:
#   dataset coding retained as 1 / 2
#
# Binary predictors:
#   0 / 1 converted to No / Yes
#
# Missing values are NOT imputed here.

# SEX
sex_values <- sort(
  unique(
    analysis_df$SEX[
      !is.na(analysis_df$SEX)
    ]
  )
)

if (!all(sex_values %in% c(1, 2))) {
  stop(
    "Unexpected SEX coding detected: ",
    paste(sex_values, collapse = ", "),
    call. = FALSE
  )
}

analysis_df$SEX <- factor(
  analysis_df$SEX,
  levels = c(1, 2),
  labels = c("Male", "Female")
)


# Binary categorical predictors
binary_vars <- c(
  "CURSMOKE",
  "DIABETES",
  "BPMEDS",
  "PREVHYP"
)

for (v in binary_vars) {
  
  observed_vals <- sort(
    unique(
      analysis_df[[v]][
        !is.na(analysis_df[[v]])
      ]
    )
  )
  
  if (!all(observed_vals %in% c(0, 1))) {
    stop(
      "Unexpected coding in ",
      v,
      ": ",
      paste(observed_vals, collapse = ", "),
      call. = FALSE
    )
  }
  
  analysis_df[[v]] <- factor(
    analysis_df[[v]],
    levels = c(0, 1),
    labels = c("No", "Yes")
  )
}


# ------------------------------------------------------------
# 8. CONFIRM CONTINUOUS PREDICTORS ARE NUMERIC
# ------------------------------------------------------------

continuous_vars <- c(
  "AGE",
  "TOTCHOL",
  "SYSBP",
  "DIABP",
  "BMI",
  "HEARTRTE",
  "GLUCOSE",
  "CIGPDAY"
)

for (v in continuous_vars) {
  
  if (!is.numeric(analysis_df[[v]])) {
    
    converted <- suppressWarnings(
      as.numeric(
        as.character(
          analysis_df[[v]]
        )
      )
    )
    
    newly_missing <- sum(
      is.na(converted) &
        !is.na(analysis_df[[v]])
    )
    
    if (newly_missing > 0) {
      stop(
        "Non-numeric values encountered in ",
        v,
        " during numeric conversion.",
        call. = FALSE
      )
    }
    
    analysis_df[[v]] <- converted
  }
}


# ------------------------------------------------------------
# 9. DOCUMENT FINAL PREDICTOR SPECIFICATION
# ------------------------------------------------------------

predictor_specification <- tibble::tibble(
  variable = final_predictors,
  role = "Predictor",
  type = c(
    "Continuous",
    "Categorical",
    "Continuous",
    "Continuous",
    "Continuous",
    "Continuous",
    "Continuous",
    "Continuous",
    "Continuous",
    "Categorical",
    "Categorical",
    "Categorical",
    "Categorical"
  ),
  primary_analysis = "Included"
)

predictor_specification <- dplyr::bind_rows(
  tibble::tibble(
    variable = "RANDID",
    role = "Participant identifier",
    type = "Identifier",
    primary_analysis = "Retained for traceability; excluded from model predictors"
  ),
  predictor_specification,
  tibble::tibble(
    variable = "CVD",
    role = "Outcome",
    type = "Binary",
    primary_analysis = "Included"
  ),
  tibble::tibble(
    variable = c("HDLC", "LDLC"),
    role = "Candidate predictor",
    type = "Continuous",
    primary_analysis =
      "Excluded: 100% missing at Period-1 baseline"
  )
)

readr::write_csv(
  predictor_specification,
  here::here(
    "tables",
    "final_predictor_specification.csv"
  )
)

cat("Final predictor specification saved.\n\n")


# ------------------------------------------------------------
# 10. PRE-SPLIT DATASET SUMMARY
# ------------------------------------------------------------

pre_split_summary <- tibble::tibble(
  metric = c(
    "Total participants",
    "CVD = No",
    "CVD = Yes",
    "CVD prevalence (%)"
  ),
  value = c(
    nrow(analysis_df),
    sum(analysis_df$CVD == "No"),
    sum(analysis_df$CVD == "Yes"),
    round(
      mean(
        analysis_df$CVD == "Yes"
      ) * 100,
      2
    )
  )
)

cat("Pre-split cohort summary:\n")
print(pre_split_summary)

readr::write_csv(
  pre_split_summary,
  here::here(
    "tables",
    "pre_split_cohort_summary.csv"
  )
)


# ------------------------------------------------------------
# 11. CREATE STRATIFIED 70:30 TRAIN/TEST SPLIT
# ------------------------------------------------------------
# Because baseline contains one record per RANDID,
# a row-level split is now also participant-level.
#
# Stratification preserves the CVD class proportion.

set.seed(123)

train_index <- caret::createDataPartition(
  analysis_df$CVD,
  p = 0.70,
  list = FALSE
)

train_raw <- analysis_df[
  train_index,
  ,
  drop = FALSE
]

test_raw <- analysis_df[
  -train_index,
  ,
  drop = FALSE
]


# ------------------------------------------------------------
# 12. CRITICAL CHECK: NO PARTICIPANT OVERLAP
# ------------------------------------------------------------

id_overlap <- intersect(
  train_raw$RANDID,
  test_raw$RANDID
)

if (length(id_overlap) > 0) {
  stop(
    "Participant leakage detected: RANDID overlap between train and test sets.",
    call. = FALSE
  )
}

cat(
  "\nParticipant overlap between train/test: 0\n"
)


# ------------------------------------------------------------
# 13. TRAIN / TEST SAMPLE SUMMARY
# ------------------------------------------------------------

split_summary <- dplyr::bind_rows(
  
  tibble::tibble(
    Dataset = "Overall",
    N = nrow(analysis_df),
    CVD_No = sum(
      analysis_df$CVD == "No"
    ),
    CVD_Yes = sum(
      analysis_df$CVD == "Yes"
    )
  ),
  
  tibble::tibble(
    Dataset = "Training",
    N = nrow(train_raw),
    CVD_No = sum(
      train_raw$CVD == "No"
    ),
    CVD_Yes = sum(
      train_raw$CVD == "Yes"
    )
  ),
  
  tibble::tibble(
    Dataset = "Testing",
    N = nrow(test_raw),
    CVD_No = sum(
      test_raw$CVD == "No"
    ),
    CVD_Yes = sum(
      test_raw$CVD == "Yes"
    )
  )
  
) %>%
  dplyr::mutate(
    CVD_Prevalence_pct = round(
      100 * CVD_Yes / N,
      2
    )
  )

cat("\n============================================\n")
cat("TRAIN / TEST SPLIT SUMMARY\n")
cat("============================================\n")

print(split_summary)

readr::write_csv(
  split_summary,
  here::here(
    "tables",
    "train_test_split_summary.csv"
  )
)


# ------------------------------------------------------------
# 14. CHECK FACTOR LEVEL CONSISTENCY
# ------------------------------------------------------------

factor_vars <- c(
  "SEX",
  "CURSMOKE",
  "DIABETES",
  "BPMEDS",
  "PREVHYP",
  "CVD"
)

factor_level_check <- lapply(
  factor_vars,
  function(v) {
    
    tibble::tibble(
      variable = v,
      overall_levels = paste(
        levels(analysis_df[[v]]),
        collapse = " | "
      ),
      training_levels = paste(
        levels(train_raw[[v]]),
        collapse = " | "
      ),
      testing_levels = paste(
        levels(test_raw[[v]]),
        collapse = " | "
      )
    )
  }
) %>%
  dplyr::bind_rows()

readr::write_csv(
  factor_level_check,
  here::here(
    "tables",
    "train_test_factor_level_check.csv"
  )
)


# ------------------------------------------------------------
# 15. MISSINGNESS IN TRAIN AND TEST BEFORE IMPUTATION
# ------------------------------------------------------------

missingness_split <- lapply(
  final_predictors,
  function(v) {
    
    tibble::tibble(
      variable = v,
      
      train_missing_n =
        sum(
          is.na(
            train_raw[[v]]
          )
        ),
      
      train_missing_pct =
        round(
          mean(
            is.na(
              train_raw[[v]]
            )
          ) * 100,
          2
        ),
      
      test_missing_n =
        sum(
          is.na(
            test_raw[[v]]
          )
        ),
      
      test_missing_pct =
        round(
          mean(
            is.na(
              test_raw[[v]]
            )
          ) * 100,
          2
        )
    )
  }
) %>%
  dplyr::bind_rows()

cat("\nMissingness before any imputation:\n")
print(missingness_split)

readr::write_csv(
  missingness_split,
  here::here(
    "tables",
    "train_test_missingness_before_imputation.csv"
  )
)


# ------------------------------------------------------------
# 16. COMPLETE-CASE COUNTS IN EACH SPLIT
# ------------------------------------------------------------

train_complete <- stats::complete.cases(
  train_raw[
    c(
      final_predictors,
      outcome_var
    )
  ]
)

test_complete <- stats::complete.cases(
  test_raw[
    c(
      final_predictors,
      outcome_var
    )
  ]
)

complete_case_split_summary <- tibble::tibble(
  Dataset = c(
    "Training",
    "Testing"
  ),
  N = c(
    nrow(train_raw),
    nrow(test_raw)
  ),
  Complete_cases = c(
    sum(train_complete),
    sum(test_complete)
  ),
  Complete_case_pct = round(
    100 * c(
      mean(train_complete),
      mean(test_complete)
    ),
    2
  )
)

cat("\nComplete-case availability by split:\n")
print(complete_case_split_summary)

readr::write_csv(
  complete_case_split_summary,
  here::here(
    "tables",
    "complete_case_counts_by_split.csv"
  )
)


# ------------------------------------------------------------
# 17. SAVE FROZEN TRAIN / TEST IDS
# ------------------------------------------------------------

train_ids <- train_raw %>%
  dplyr::select(RANDID)

test_ids <- test_raw %>%
  dplyr::select(RANDID)

readr::write_csv(
  train_ids,
  here::here(
    "data",
    "train_participant_ids.csv"
  )
)

readr::write_csv(
  test_ids,
  here::here(
    "data",
    "test_participant_ids.csv"
  )
)


# ------------------------------------------------------------
# 18. SAVE RAW UNIMPUTED TRAIN / TEST SETS
# ------------------------------------------------------------
# These are now the frozen analysis partitions.
#
# Future scripts must load these exact objects rather than
# creating a new random split.

saveRDS(
  train_raw,
  here::here(
    "artifacts",
    "train_raw_frozen.rds"
  )
)

saveRDS(
  test_raw,
  here::here(
    "artifacts",
    "test_raw_frozen.rds"
  )
)

saveRDS(
  analysis_df,
  here::here(
    "artifacts",
    "analysis_baseline_final.rds"
  )
)


# Optional CSV copies for transparency / inspection

readr::write_csv(
  train_raw,
  here::here(
    "data",
    "train_raw_frozen.csv"
  )
)

readr::write_csv(
  test_raw,
  here::here(
    "data",
    "test_raw_frozen.csv"
  )
)


# ------------------------------------------------------------
# 19. SAVE SPLIT METADATA
# ------------------------------------------------------------

split_metadata <- list(
  random_seed = 123,
  split_ratio = 0.70,
  stratified_by = "CVD",
  total_n = nrow(analysis_df),
  training_n = nrow(train_raw),
  testing_n = nrow(test_raw),
  training_ids = train_raw$RANDID,
  testing_ids = test_raw$RANDID,
  final_predictors = final_predictors,
  outcome = outcome_var,
  identifier = id_var
)

saveRDS(
  split_metadata,
  here::here(
    "artifacts",
    "split_metadata.rds"
  )
)


# ------------------------------------------------------------
# 20. WRITE HUMAN-READABLE REPORT
# ------------------------------------------------------------

report_path <- here::here(
  "logs",
  "final_predictor_specification_and_split_report.txt"
)

sink(report_path)

cat(
  "FINAL PREDICTOR SPECIFICATION AND TRAIN/TEST SPLIT\n"
)

cat(
  "==================================================\n\n"
)

cat(
  "Analytical cohort:\n",
  "Period-1 baseline only; one record per RANDID.\n\n"
)

cat(
  "Predictors included:\n"
)

cat(
  paste(
    final_predictors,
    collapse = ", "
  ),
  "\n\n"
)

cat(
  "HDLC and LDLC:\n",
  "Excluded from the primary analysis because they were ",
  "100% missing at Period-1 baseline.\n\n",
  sep = ""
)

cat(
  "Pre-split cohort:\n"
)

print(pre_split_summary)

cat(
  "\nTrain/test split:\n"
)

print(split_summary)

cat(
  "\nParticipant overlap between training and test sets:\n"
)

print(
  length(id_overlap)
)

cat(
  "\nMissingness before imputation:\n"
)

print(missingness_split)

cat(
  "\nComplete-case availability:\n"
)

print(
  complete_case_split_summary
)

cat(
  "\nRandom seed: 123\n"
)

cat(
  "Training proportion: 70%\n"
)

cat(
  "Testing proportion: 30%\n"
)

cat(
  "Stratification variable: CVD\n"
)

sink()


# ------------------------------------------------------------
# 21. FINAL CONSOLE SUMMARY
# ------------------------------------------------------------

cat("\n============================================\n")
cat("FINAL SPLIT FROZEN\n")
cat("============================================\n\n")

cat(
  "Overall N: ",
  nrow(analysis_df),
  "\n",
  sep = ""
)

cat(
  "Training N: ",
  nrow(train_raw),
  "\n",
  sep = ""
)

cat(
  "Testing N: ",
  nrow(test_raw),
  "\n\n",
  sep = ""
)

cat(
  "Training CVD prevalence: ",
  round(
    100 *
      mean(
        train_raw$CVD == "Yes"
      ),
    2
  ),
  "%\n",
  sep = ""
)

cat(
  "Testing CVD prevalence: ",
  round(
    100 *
      mean(
        test_raw$CVD == "Yes"
      ),
    2
  ),
  "%\n\n",
  sep = ""
)

cat(
  "Participant overlap: ",
  length(id_overlap),
  "\n\n",
  sep = ""
)

cat(
  "Frozen datasets saved as:\n",
  "  artifacts/train_raw_frozen.rds\n",
  "  artifacts/test_raw_frozen.rds\n",
  "  artifacts/analysis_baseline_final.rds\n\n",
  sep = ""
)

cat(
  "IMPORTANT:\n",
  "Do not recreate the train/test split in later scripts.\n",
  "All subsequent preprocessing, CV, SMOTE, model fitting, ",
  "threshold selection and evaluation must use these frozen partitions.\n"
)