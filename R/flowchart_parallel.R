# =========================================================
# Figure 1. Machine Learning Pipeline Flowchart
# =========================================================

# Install pacman if needed
if (!requireNamespace("pacman", quietly = TRUE)) {
  install.packages("pacman", repos = "https://cloud.r-project.org")
}

# Load required packages
pacman::p_load(
  DiagrammeR,
  DiagrammeRsvg,
  rsvg,
  magick
)

# =========================================================
# Create flowchart
# =========================================================

flow <- DiagrammeR::grViz("
digraph G {

graph [
  layout = dot,
  rankdir = TB,
  nodesep = 1.7,
  ranksep = 0.55,
  splines = line,
  margin = 0.10
]

node [
  shape = rectangle,
  style = 'rounded,filled',
  fontname = 'Arial',
  fontsize = 16,
  margin = 0.25,
  width = 2.05,
  height = 0.80
]

edge [
  color = '#4D4D4D',
  penwidth = 1.5,
  arrowsize = 0.80
]

# =====================================================
# PHASE HEADERS
# =====================================================

P1 [
  label = 'PHASE I\\nDATA PREPARATION',
  fillcolor = '#E8F0F7',
  color = '#4D6F91',
  fontname = 'Arial Bold',
  fontsize = 20,
  fontcolor = '#1F4E79',
  width = 4.2,
  height = 0.85,
  fixedsize = true,
  group = g1
]

P2 [
  label = 'PHASE II\\nMODEL DEVELOPMENT',
  fillcolor = '#EAF4EC',
  color = '#5C8A68',
  fontname = 'Arial Bold',
  fontsize = 20,
  fontcolor = '#2E6B3E',
  width = 4.2,
  height = 0.85,
  fixedsize = true,
  group = g2
]

P3 [
  label = 'PHASE III\\nEVALUATION & IMPLEMENTATION',
  fillcolor = '#F7EFE5',
  color = '#A67C52',
  fontname = 'Arial Bold',
  fontsize = 18,
  fontcolor = '#7A4E1D',
  width = 4.6,
  height = 0.85,
  fixedsize = true,
  group = g3
]

# =====================================================
# PHASE I: DATA PREPARATION
# =====================================================

A1 [
  label = 'Baseline Participants\\n(PERIOD 1; n = 4,434)',
  fillcolor = '#F7FAFC',
  color = '#4D6F91',
  group = g1,
  width = 2.35
]

A2 [
  label = 'Train/Test Split\\n70:30',
  fillcolor = '#F7FAFC',
  color = '#4D6F91',
  group = g1
]

A3 [
  label = 'Imputation\\nMedian / Mode',
  fillcolor = '#F7FAFC',
  color = '#4D6F91',
  group = g1
]

A4 [
  label = 'SMOTENC\\nWithin Training Folds',
  fillcolor = '#F7FAFC',
  color = '#4D6F91',
  group = g1
]

# =====================================================
# PHASE II: MODEL DEVELOPMENT
# =====================================================

B1 [
  label = '9 Base Models\\nLogistic, RF, DT\\nXGBoost, SVM, ANN\\nkNN, AdaBoost, NB',
  fillcolor = '#F7FBF8',
  color = '#5C8A68',
  width = 2.35,
  height = 1.05,
  group = g2
]

B2 [
  label = '5-Fold\\nCross-Validation\\nTraining Data Only',
  fillcolor = '#F7FBF8',
  color = '#5C8A68',
  group = g2,
  height = 0.95
]

B3 [
  label = 'Out-of-Fold\\nPredictions',
  fillcolor = '#F7FBF8',
  color = '#5C8A68',
  group = g2
]

B4 [
  label = 'Logistic\\nMeta-Learner',
  fillcolor = '#F7FBF8',
  color = '#5C8A68',
  group = g2
]

B5 [
  label = 'Stacked\\nEnsemble Model',
  fillcolor = '#F7FBF8',
  color = '#5C8A68',
  group = g2
]

# =====================================================
# PHASE III: EVALUATION & IMPLEMENTATION
# =====================================================

C1 [
  label = 'Performance Evaluation\\nAUROC, PR-AUC & Metrics',
  fillcolor = '#FCFAF7',
  color = '#A67C52',
  group = g3,
  width = 2.55,
  height = 0.95
]

C2 [
  label = 'Calibration &\\nThreshold Analysis',
  fillcolor = '#FCFAF7',
  color = '#A67C52',
  group = g3,
  width = 2.30
]

C3 [
  label = 'SHAP\\nExplainability',
  fillcolor = '#FCFAF7',
  color = '#A67C52',
  group = g3
]

C4 [
  label = 'Shiny Dashboard\\nResearch / Educational Prototype',
  fillcolor = '#FCFAF7',
  color = '#A67C52',
  group = g3,
  width = 2.80,
  height = 0.95
]

# =====================================================
# HEADER ALIGNMENT
# =====================================================

{ rank = same; P1; P2; P3 }

P1 -> P2 [style = invis, weight = 100]
P2 -> P3 [style = invis, weight = 100]

# =====================================================
# STRAIGHT VERTICAL FLOWS
# =====================================================

P1 -> A1 [style = invis, weight = 100]
A1 -> A2 -> A3 -> A4

P2 -> B1 [style = invis, weight = 100]
B1 -> B2 -> B3 -> B4 -> B5

P3 -> C1 [style = invis, weight = 100]
C1 -> C2 -> C3 -> C4

}
")

# Display figure
flow

# =========================================================
# Export to SVG
# =========================================================

svg <- DiagrammeRsvg::export_svg(flow)

writeLines(
  svg,
  "Figure1_ML_Pipeline_Journal_Straight.svg"
)

# =========================================================
# Export to high-resolution PNG
# =========================================================

png_file <- "Figure1_ML_Pipeline_Journal_Straight.png"

rsvg::rsvg_png(
  charToRaw(svg),
  file = png_file,
  width = 5000,
  height = 2600
)

# =========================================================
# Convert PNG to high-quality JPG
# =========================================================

jpg_file <- "Figure1_ML_Pipeline_Journal_Straight.jpg"

img <- magick::image_read(png_file)

# Ensure white background
img <- magick::image_background(
  img,
  color = "white",
  flatten = TRUE
)

# Save high-quality JPG
magick::image_write(
  image = img,
  path = jpg_file,
  format = "jpeg",
  quality = 100
)

# =========================================================
# Confirm output files
# =========================================================

cat(
  "\nFigure files created successfully:\n",
  "SVG: ", normalizePath(
    "Figure1_ML_Pipeline_Journal_Straight.svg",
    winslash = "/",
    mustWork = FALSE
  ), "\n",
  "PNG: ", normalizePath(
    png_file,
    winslash = "/",
    mustWork = FALSE
  ), "\n",
  "JPG: ", normalizePath(
    jpg_file,
    winslash = "/",
    mustWork = FALSE
  ), "\n"
)