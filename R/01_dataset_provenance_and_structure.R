# ============================================================
# 01_dataset_provenance_and_structure.R
# Framingham CVD ML Study - Peer Review Revision
#
# Purpose:
#   1. Document the exact dataset used for the revised analysis
#   2. Examine dataset dimensions and variable structure
#   3. Determine whether RANDID represents repeated observations
#   4. Examine CVD and time-related variables across participants
#   5. Identify potential participant-level duplication/leakage risk
#   6. Generate reproducible audit outputs for manuscript revision
#
# IMPORTANT:
#   This script performs NO modelling and makes NO changes to the
#   original deployed Shiny application.
# ============================================================


# ------------------------------------------------------------
# 0. SETUP
# ------------------------------------------------------------

required_packages <- c(
  "here",
  "dplyr",
  "tidyr",
  "readr",
  "stringr",
  "tibble"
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
cat("FRAMINGHAM DATASET PROVENANCE & STRUCTURE\n")
cat("============================================\n\n")


# ------------------------------------------------------------
# 1. CREATE REVISION PROJECT DIRECTORIES
# ------------------------------------------------------------

dir.create(here::here("data"),      showWarnings = FALSE)
dir.create(here::here("artifacts"), showWarnings = FALSE)
dir.create(here::here("tables"),    showWarnings = FALSE)
dir.create(here::here("logs"),      showWarnings = FALSE)


# ------------------------------------------------------------
# 2. DATASET PROVENANCE METADATA
# ------------------------------------------------------------

dataset_metadata <- tibble::tibble(
  field = c(
    "Dataset title",
    "Source platform",
    "Dataset URL",
    "Dataset file used",
    "Original access date",
    "Purpose of audit"
  ),
  value = c(
    "Framingham Heart Study",
    "Kaggle",
    "https://www.kaggle.com/datasets/shreyjain601/framingham-heart-study",
    "Framingham Dataset.csv",
    "2026-06-15",
    paste(
      "Peer-review revision: assess dataset provenance,",
      "participant structure, repeated observations,",
      "outcome structure and potential leakage risk."
    )
  )
)

readr::write_csv(
  dataset_metadata,
  here::here("tables", "dataset_provenance_metadata.csv")
)

cat("Dataset provenance metadata recorded.\n\n")


# ------------------------------------------------------------
# 3. LOCATE AND READ DATASET
# ------------------------------------------------------------

data_path <- here::here("data", "Framingham Dataset.csv")

if (!file.exists(data_path)) {
  stop(
    paste0(
      "\nDataset not found at:\n",
      data_path,
      "\n\nCopy 'Framingham Dataset.csv' into the Revision/data/ folder ",
      "and rerun this script."
    ),
    call. = FALSE
  )
}

df_raw <- read.csv(
  data_path,
  stringsAsFactors = FALSE,
  check.names = FALSE
)

cat("Dataset successfully loaded.\n")
cat("Path: ", data_path, "\n\n")


# ------------------------------------------------------------
# 4. BASIC DATASET DIMENSIONS
# ------------------------------------------------------------

dataset_dimensions <- tibble::tibble(
  metric = c(
    "Number of rows",
    "Number of columns"
  ),
  value = c(
    nrow(df_raw),
    ncol(df_raw)
  )
)

print(dataset_dimensions)

readr::write_csv(
  dataset_dimensions,
  here::here("tables", "dataset_dimensions.csv")
)


# ------------------------------------------------------------
# 5. VARIABLE NAMES AND DATA TYPES
# ------------------------------------------------------------

variable_structure <- tibble::tibble(
  variable = names(df_raw),
  class = vapply(
    df_raw,
    function(x) paste(class(x), collapse = ", "),
    character(1)
  ),
  unique_values = vapply(
    df_raw,
    function(x) dplyr::n_distinct(x, na.rm = TRUE),
    integer(1)
  ),
  missing_n = vapply(
    df_raw,
    function(x) sum(is.na(x)),
    integer(1)
  ),
  missing_pct = round(
    vapply(
      df_raw,
      function(x) mean(is.na(x)) * 100,
      numeric(1)
    ),
    2
  )
)

readr::write_csv(
  variable_structure,
  here::here("tables", "variable_structure.csv")
)

cat("\nVariable structure saved.\n")


# ------------------------------------------------------------
# 6. DISPLAY ALL VARIABLE NAMES
# ------------------------------------------------------------

cat("\n--------------------------------------------\n")
cat("VARIABLE NAMES\n")
cat("--------------------------------------------\n")

print(names(df_raw))


# ------------------------------------------------------------
# 7. CHECK FOR IMPORTANT IDENTIFIER / OUTCOME VARIABLES
# ------------------------------------------------------------

variables_of_interest <- c(
  "RANDID",
  "CVD",
  "TIMECVD",
  "TIME",
  "PERIOD"
)

voi_presence <- tibble::tibble(
  variable = variables_of_interest,
  present = variables_of_interest %in% names(df_raw)
)

print(voi_presence)

readr::write_csv(
  voi_presence,
  here::here("tables", "key_variable_presence.csv")
)


# ------------------------------------------------------------
# 8. RANDID AUDIT
# ------------------------------------------------------------

if ("RANDID" %in% names(df_raw)) {
  
  cat("\n============================================\n")
  cat("RANDID PARTICIPANT-LEVEL AUDIT\n")
  cat("============================================\n")
  
  n_rows <- nrow(df_raw)
  
  n_unique_ids <- dplyr::n_distinct(
    df_raw$RANDID,
    na.rm = TRUE
  )
  
  duplicated_rows <- sum(
    duplicated(df_raw$RANDID)
  )
  
  participant_counts <- df_raw %>%
    dplyr::filter(!is.na(RANDID)) %>%
    dplyr::count(RANDID, name = "n_records") %>%
    dplyr::arrange(dplyr::desc(n_records))
  
  n_ids_with_multiple_records <- sum(
    participant_counts$n_records > 1
  )
  
  max_records_per_id <- max(
    participant_counts$n_records,
    na.rm = TRUE
  )
  
  rand_summary <- tibble::tibble(
    metric = c(
      "Total rows",
      "Unique RANDID values",
      "Rows beyond first occurrence of RANDID",
      "Participants with >1 record",
      "Maximum records for one RANDID"
    ),
    value = c(
      n_rows,
      n_unique_ids,
      duplicated_rows,
      n_ids_with_multiple_records,
      max_records_per_id
    )
  )
  
  print(rand_summary)
  
  readr::write_csv(
    rand_summary,
    here::here("tables", "randid_summary.csv")
  )
  
  readr::write_csv(
    participant_counts,
    here::here("tables", "records_per_participant.csv")
  )
  
  
  # Distribution of number of records per participant
  record_count_distribution <- participant_counts %>%
    dplyr::count(
      n_records,
      name = "n_participants"
    ) %>%
    dplyr::mutate(
      participant_pct =
        round(100 * n_participants / sum(n_participants), 2)
    ) %>%
    dplyr::arrange(n_records)
  
  print(record_count_distribution)
  
  readr::write_csv(
    record_count_distribution,
    here::here(
      "tables",
      "records_per_participant_distribution.csv"
    )
  )
  
} else {
  
  cat(
    "\nWARNING: RANDID was not found in the dataset.\n",
    "Participant-level duplication cannot yet be assessed.\n"
  )
  
  participant_counts <- NULL
}


# ------------------------------------------------------------
# 9. CVD OUTCOME AUDIT
# ------------------------------------------------------------

if ("CVD" %in% names(df_raw)) {
  
  cat("\n============================================\n")
  cat("CVD OUTCOME AUDIT\n")
  cat("============================================\n")
  
  cvd_distribution <- df_raw %>%
    dplyr::count(CVD, name = "n") %>%
    dplyr::mutate(
      percent = round(100 * n / sum(n), 2)
    )
  
  print(cvd_distribution)
  
  readr::write_csv(
    cvd_distribution,
    here::here("tables", "cvd_record_level_distribution.csv")
  )
  
  cat(
    "\nUnique CVD values:\n"
  )
  
  print(
    sort(
      unique(df_raw$CVD)
    )
  )
  
} else {
  
  cat("\nWARNING: CVD variable not found.\n")
}


# ------------------------------------------------------------
# 10. CVD STATUS WITHIN PARTICIPANTS
# ------------------------------------------------------------

if (
  all(
    c("RANDID", "CVD") %in% names(df_raw)
  )
) {
  
  participant_cvd_summary <- df_raw %>%
    dplyr::filter(!is.na(RANDID)) %>%
    dplyr::group_by(RANDID) %>%
    dplyr::summarise(
      n_records = dplyr::n(),
      n_cvd_values = dplyr::n_distinct(CVD, na.rm = TRUE),
      first_cvd = dplyr::first(CVD),
      last_cvd = dplyr::last(CVD),
      ever_cvd = ifelse(
        any(CVD == 1, na.rm = TRUE),
        1,
        0
      ),
      .groups = "drop"
    )
  
  cvd_status_change <- participant_cvd_summary %>%
    dplyr::count(
      n_cvd_values,
      name = "n_participants"
    )
  
  cat("\nCVD status variation within RANDID:\n")
  print(cvd_status_change)
  
  readr::write_csv(
    participant_cvd_summary,
    here::here(
      "tables",
      "participant_level_cvd_summary.csv"
    )
  )
  
  readr::write_csv(
    cvd_status_change,
    here::here(
      "tables",
      "cvd_status_variation_within_participant.csv"
    )
  )
  
  
  participant_ever_cvd <- participant_cvd_summary %>%
    dplyr::count(
      ever_cvd,
      name = "n_participants"
    ) %>%
    dplyr::mutate(
      percent =
        round(100 * n_participants /
                sum(n_participants), 2)
    )
  
  cat("\nParticipant-level 'ever CVD' distribution:\n")
  print(participant_ever_cvd)
  
  readr::write_csv(
    participant_ever_cvd,
    here::here(
      "tables",
      "participant_level_ever_cvd_distribution.csv"
    )
  )
}


# ------------------------------------------------------------
# 11. AUDIT TIME-RELATED VARIABLES
# ------------------------------------------------------------

time_vars <- intersect(
  c("TIME", "TIMECVD", "PERIOD"),
  names(df_raw)
)

if (length(time_vars) > 0) {
  
  cat("\n============================================\n")
  cat("TIME-RELATED VARIABLE AUDIT\n")
  cat("============================================\n")
  
  time_summary <- lapply(
    time_vars,
    function(v) {
      
      x <- df_raw[[v]]
      
      tibble::tibble(
        variable = v,
        n = sum(!is.na(x)),
        missing_n = sum(is.na(x)),
        min = if (is.numeric(x))
          min(x, na.rm = TRUE) else NA_real_,
        median = if (is.numeric(x))
          median(x, na.rm = TRUE) else NA_real_,
        mean = if (is.numeric(x))
          mean(x, na.rm = TRUE) else NA_real_,
        max = if (is.numeric(x))
          max(x, na.rm = TRUE) else NA_real_
      )
    }
  ) %>%
    dplyr::bind_rows()
  
  print(time_summary)
  
  readr::write_csv(
    time_summary,
    here::here(
      "tables",
      "time_variable_summary.csv"
    )
  )
}


# ------------------------------------------------------------
# 12. EXAMINE LONGITUDINAL ORDER WITHIN PARTICIPANTS
# ------------------------------------------------------------

if ("RANDID" %in% names(df_raw)) {
  
  ordering_variable <- NULL
  
  if ("TIME" %in% names(df_raw)) {
    ordering_variable <- "TIME"
  } else if ("PERIOD" %in% names(df_raw)) {
    ordering_variable <- "PERIOD"
  }
  
  if (!is.null(ordering_variable)) {
    
    longitudinal_preview <- df_raw %>%
      dplyr::filter(!is.na(RANDID)) %>%
      dplyr::arrange(
        RANDID,
        .data[[ordering_variable]]
      ) %>%
      dplyr::select(
        dplyr::any_of(
          c(
            "RANDID",
            "PERIOD",
            "TIME",
            "CVD",
            "TIMECVD"
          )
        )
      ) %>%
      dplyr::group_by(RANDID) %>%
      dplyr::filter(dplyr::n() > 1) %>%
      dplyr::ungroup() %>%
      dplyr::slice_head(n = 100)
    
    readr::write_csv(
      longitudinal_preview,
      here::here(
        "tables",
        "longitudinal_structure_preview.csv"
      )
    )
    
    cat(
      "\nA preview of repeated participant records was saved to:\n",
      "tables/longitudinal_structure_preview.csv\n"
    )
  }
}


# ------------------------------------------------------------
# 13. CHECK WHETHER RECORDS ARE EXACT DUPLICATES
# ------------------------------------------------------------

exact_duplicate_rows <- sum(
  duplicated(df_raw)
)

duplicate_summary <- tibble::tibble(
  metric = "Exact duplicate rows",
  value = exact_duplicate_rows
)

print(duplicate_summary)

readr::write_csv(
  duplicate_summary,
  here::here(
    "tables",
    "exact_duplicate_rows.csv"
  )
)


# ------------------------------------------------------------
# 14. MISSINGNESS SUMMARY
# ------------------------------------------------------------

missingness_summary <- variable_structure %>%
  dplyr::select(
    variable,
    missing_n,
    missing_pct
  ) %>%
  dplyr::arrange(
    dplyr::desc(missing_pct)
  )

cat("\n============================================\n")
cat("MISSINGNESS SUMMARY\n")
cat("============================================\n")

print(missingness_summary)

readr::write_csv(
  missingness_summary,
  here::here(
    "tables",
    "missingness_summary.csv"
  )
)


# ------------------------------------------------------------
# 15. FLAG POTENTIAL PARTICIPANT-LEVEL LEAKAGE RISK
# ------------------------------------------------------------

if ("RANDID" %in% names(df_raw)) {
  
  repeated_participants_present <-
    any(participant_counts$n_records > 1)
  
  leakage_assessment <- tibble::tibble(
    question = c(
      "Does RANDID exist?",
      "Are multiple records present for some RANDID values?",
      "Would a row-level random train/test split potentially place records from the same participant in both sets?"
    ),
    finding = c(
      "Yes",
      ifelse(
        repeated_participants_present,
        "Yes",
        "No"
      ),
      ifelse(
        repeated_participants_present,
        "Potentially yes - participant-level split should be considered",
        "No evidence from RANDID duplication"
      )
    )
  )
  
  cat("\n============================================\n")
  cat("PRELIMINARY LEAKAGE ASSESSMENT\n")
  cat("============================================\n")
  
  print(leakage_assessment)
  
  readr::write_csv(
    leakage_assessment,
    here::here(
      "tables",
      "preliminary_leakage_assessment.csv"
    )
  )
}


# ------------------------------------------------------------
# 16. SAVE RAW DATA AUDIT OBJECT
# ------------------------------------------------------------

audit_object <- list(
  dataset_metadata = dataset_metadata,
  dataset_dimensions = dataset_dimensions,
  variable_structure = variable_structure,
  key_variable_presence = voi_presence,
  missingness_summary = missingness_summary
)

if (exists("rand_summary")) {
  audit_object$randid_summary <- rand_summary
}

if (exists("participant_counts")) {
  audit_object$participant_counts <- participant_counts
}

if (exists("cvd_distribution")) {
  audit_object$cvd_distribution <- cvd_distribution
}

if (exists("participant_cvd_summary")) {
  audit_object$participant_cvd_summary <-
    participant_cvd_summary
}

if (exists("time_summary")) {
  audit_object$time_summary <- time_summary
}

saveRDS(
  audit_object,
  here::here(
    "artifacts",
    "dataset_provenance_structure_audit.rds"
  )
)


# ------------------------------------------------------------
# 17. WRITE HUMAN-READABLE AUDIT REPORT
# ------------------------------------------------------------

report_path <- here::here(
  "logs",
  "dataset_provenance_structure_report.txt"
)

sink(report_path)

cat(
  "FRAMINGHAM DATASET PROVENANCE AND STRUCTURE AUDIT\n"
)

cat(
  "================================================\n\n"
)

cat(
  "Source dataset:\n",
  "Kaggle - Framingham Heart Study\n",
  "https://www.kaggle.com/datasets/shreyjain601/framingham-heart-study\n\n",
  sep = ""
)

cat(
  "File analysed: Framingham Dataset.csv\n\n"
)

cat(
  "Dataset dimensions:\n"
)

print(dataset_dimensions)

cat("\nKey variables:\n")
print(voi_presence)

cat("\nMissingness:\n")
print(missingness_summary)

if (exists("rand_summary")) {
  cat("\nRANDID summary:\n")
  print(rand_summary)
}

if (exists("record_count_distribution")) {
  cat("\nRecords per participant:\n")
  print(record_count_distribution)
}

if (exists("cvd_distribution")) {
  cat("\nRecord-level CVD distribution:\n")
  print(cvd_distribution)
}

if (exists("participant_ever_cvd")) {
  cat("\nParticipant-level ever-CVD distribution:\n")
  print(participant_ever_cvd)
}

if (exists("cvd_status_change")) {
  cat("\nVariation in CVD status within participants:\n")
  print(cvd_status_change)
}

if (exists("time_summary")) {
  cat("\nTime-variable summary:\n")
  print(time_summary)
}

if (exists("leakage_assessment")) {
  cat("\nPreliminary leakage assessment:\n")
  print(leakage_assessment)
}

sink()


# ------------------------------------------------------------
# 18. FINAL CONSOLE SUMMARY
# ------------------------------------------------------------

cat("\n============================================\n")
cat("AUDIT COMPLETE\n")
cat("============================================\n\n")

cat(
  "Outputs saved to:\n",
  "  tables/\n",
  "  artifacts/\n",
  "  logs/\n\n",
  sep = ""
)

if ("RANDID" %in% names(df_raw)) {
  
  cat(
    "Total records: ",
    nrow(df_raw),
    "\n",
    sep = ""
  )
  
  cat(
    "Unique RANDID values: ",
    dplyr::n_distinct(df_raw$RANDID, na.rm = TRUE),
    "\n",
    sep = ""
  )
  
  cat(
    "Participants with >1 record: ",
    sum(participant_counts$n_records > 1),
    "\n",
    sep = ""
  )
}

if ("CVD" %in% names(df_raw)) {
  
  cat(
    "\nCVD values present: ",
    paste(
      sort(unique(df_raw$CVD)),
      collapse = ", "
    ),
    "\n",
    sep = ""
  )
}

cat(
  "\nDo NOT make any modelling decisions yet.\n",
  "First review the RANDID, CVD, TIMECVD, TIME and PERIOD outputs.\n"
)



# Distribution of examination periods
table(df_raw$PERIOD, useNA = "ifany")

# Distribution of CVD
table(df_raw$CVD, useNA = "ifany")

# Number of records per participant
table(table(df_raw$RANDID))

# Examine actual longitudinal sequences
df_raw %>%
  select(RANDID, PERIOD, TIME, CVD, TIMECVD) %>%
  arrange(RANDID, PERIOD) %>%
  head(50)


# Check whether CVD changes within any participant
cvd_check <- df_raw %>%
  group_by(RANDID) %>%
  summarise(
    n_records = n(),
    n_unique_CVD = n_distinct(CVD),
    n_unique_TIMECVD = n_distinct(TIMECVD),
    .groups = "drop"
  )

table(cvd_check$n_unique_CVD)
table(cvd_check$n_unique_TIMECVD)

# Participants with inconsistent CVD values
cvd_check %>%
  filter(n_unique_CVD > 1)

# Participants with inconsistent TIMECVD values
cvd_check %>%
  filter(n_unique_TIMECVD > 1)




baseline <- df_raw %>%
  filter(PERIOD == 1)

nrow(baseline)
n_distinct(baseline$RANDID)
table(baseline$CVD)
prop.table(table(baseline$CVD)) * 100