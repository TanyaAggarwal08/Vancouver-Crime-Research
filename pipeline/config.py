"""
Pipeline configuration — every tuneable parameter lives here.

No other file may hardcode a numeric constant that affects results.
Dashboard sliders are bounded by the _MIN / _MAX / _STEP values.
"""

from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════
# GROUP 1 — Spatial graph (ε₁ neighbourhood radius)
# ═══════════════════════════════════════════════════════════════════════
# WHY 200 m: Average Vancouver block perimeter is ~320 m (≈80 m side).
# At 200 m we connect a block to its immediate neighbours across one
# street (adjacent blocks) plus some diagonal neighbours.  Below 120 m
# the graph fragments into disconnected components.  Above 350 m we
# start connecting blocks two streets away, conflating non-adjacent
# areas and inflating the edge count quadratically.
EPS1_DEFAULT = 200          # metres
EPS1_MIN     = 100
EPS1_MAX     = 400
EPS1_STEP    = 10

# ═══════════════════════════════════════════════════════════════════════
# GROUP 2 — Attribute trimming (within-block outlier removal)
# ═══════════════════════════════════════════════════════════════════════
# WHY 1.3 SD: Trims approximately the most extreme 10 % of parcels
# within each block.  Removes anomalous single parcels (derelict
# buildings assessed near-zero, single luxury units far above
# neighbours) without affecting the typical character of the block.
# Setting to 3.0 effectively disables trimming.
# Sensitivity is reported in Table IV.
OUTLIER_SD_TRIM_DEFAULT = 1.3
OUTLIER_SD_TRIM_MIN     = 0.5
OUTLIER_SD_TRIM_MAX     = 3.0
OUTLIER_SD_TRIM_STEP    = 0.1

# ═══════════════════════════════════════════════════════════════════════
# GROUP 3 — Threshold derivation (automatic ε₂ from gap search)
# ═══════════════════════════════════════════════════════════════════════

# WHY 2 %: Prevents a single extreme block pair from dominating the gap
# search.  At 0 % no trimming; at 5 % more aggressive smoothing.
TOP_TRIM_PCT_DEFAULT = 2       # percent of top sharpness values to trim
TOP_TRIM_PCT_MIN     = 0
TOP_TRIM_PCT_MAX     = 10
TOP_TRIM_PCT_STEP    = 0.5

# WHY 10th percentile: Very low sharpness values represent nearly-
# identical adjacent blocks.  A gap there is sampling noise, not a
# meaningful boundary.
NOISE_FLOOR_PERCENTILE_DEFAULT = 10
NOISE_FLOOR_PERCENTILE_MIN     = 1
NOISE_FLOOR_PERCENTILE_MAX     = 25
NOISE_FLOOR_PERCENTILE_STEP    = 1

# WHY 5 %: Minimum effect size for a gap to be considered meaningful.
# Prevents selection of micro-gaps in a smooth distribution.
MIN_GAP_FRACTION_DEFAULT = 5   # percent of meaningful range
MIN_GAP_FRACTION_MIN     = 1
MIN_GAP_FRACTION_MAX     = 20
MIN_GAP_FRACTION_STEP    = 1

# WHY 75th: Standard upper-quartile cutoff in nonparametric statistics.
# Conservative choice — over-includes boundary segments rather than
# missing genuine ones.  Sensitivity tested at 65th, 70th, 75th,
# 85th, 90th.
FALLBACK_PERCENTILE_DEFAULT = 75
FALLBACK_PERCENTILE_MIN     = 50
FALLBACK_PERCENTILE_MAX     = 95
FALLBACK_PERCENTILE_STEP    = 5

# ═══════════════════════════════════════════════════════════════════════
# GROUP 4 — H1 persistence (loop / cycle detection)
# ═══════════════════════════════════════════════════════════════════════

# WHY 0.5 edge length: Only edges below this sharpness are included in
# the simplicial complex for H1.  Very high sharpness edges connect
# genuinely different blocks — including them would create spurious
# loops across real boundaries rather than within homogeneous regions.
H1_MAX_EDGE_LENGTH_DEFAULT  = 0.5
H1_MIN_PERSISTENCE_DEFAULT  = 0.05   # minimum loop persistence to report

# WHY SUPERLEVEL: In a sub-level filtration H1 loops are formed by
# low-sharpness (similar) edges — interior cycles, not boundary rings.
# By using a super-level filtration (transform: f(e) = w_max − w(e)),
# high-sharpness boundary edges enter first.  Persistent H1 loops then
# represent closed rings of socioeconomic contrast, which is the
# structure Crime Pattern Theory predicts will concentrate crime.
# Set to "sublevel" to test the alternative interpretation.
H1_FILTRATION_DIRECTION = "superlevel"   # "superlevel" | "sublevel"

# ═══════════════════════════════════════════════════════════════════════
# GROUP 5 — Permutation tests
# ═══════════════════════════════════════════════════════════════════════
# WHY 10 000: Standard for non-parametric tests.  Gives stable p-value
# estimates and allows claims of p ≤ 0.0001.  1 000 permutations can
# only resolve p ≤ 0.001.
N_PERMUTATIONS_DEFAULT = 10_000
N_PERMUTATIONS_MIN     = 1_000
N_PERMUTATIONS_MAX     = 100_000

# ═══════════════════════════════════════════════════════════════════════
# GROUP 6 — Weight configurations (α, β, γ)
# ═══════════════════════════════════════════════════════════════════════
# These four configurations test whether the result is driven by one
# attribute alone or requires the combination.  Equal weights is primary.
# Custom (α, β, γ) can be entered in the dashboard; enforced sum = 1.
#
# Maximum theoretical sharpness by config:
#   Equal:      sqrt(4/3) ≈ 1.155
#   Value Only: 1.0
#   Age Only:   1.0
#   Zone Only:  sqrt(2) ≈ 1.414
# These bounds matter for normalisation and validation.
WEIGHT_CONFIGS = {
    "Equal":      (1/3, 1/3, 1/3),
    "Value Only": (1.0, 0.0, 0.0),
    "Age Only":   (0.0, 1.0, 0.0),
    "Zone Only":  (0.0, 0.0, 1.0),
}
WEIGHT_PRIMARY = "Equal"

# ═══════════════════════════════════════════════════════════════════════
# GROUP 7 — Crime analysis
# ═══════════════════════════════════════════════════════════════════════
CRIME_TYPE_DEFAULT = "Break and Enter"

# If direct match rate falls below 60 %, print a data-quality warning.
MATCH_RATE_WARNING_THRESHOLD = 0.60

# ═══════════════════════════════════════════════════════════════════════
# GROUP 8 — Null model (attribute-shuffle persistence test)
# ═══════════════════════════════════════════════════════════════════════
# WHY 1 000: Number of random attribute shuffles for the persistence-
# diagram null model.  1 000 shuffles allows p-value resolution to
# 0.001.  For finer resolution, increase to 10 000.
N_NULL_SHUFFLES = 1_000

# ═══════════════════════════════════════════════════════════════════════
# GROUP 9 — File paths (relative to project root)
# ═══════════════════════════════════════════════════════════════════════
_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR       = _ROOT / "data" / "raw"
DERIVED_DIR   = _ROOT / "data" / "derived"
PROCESSED_DIR = _ROOT / "data" / "processed"
RUNS_DIR      = _ROOT / "runs"
