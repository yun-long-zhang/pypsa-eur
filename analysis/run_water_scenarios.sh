#!/usr/bin/env bash
# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
#
# Serial runner for the water-availability (cap-side) scenarios.
#
# WHY SERIAL: `environmental_flow_share` (and the competition field) are baked
# into `resources/water_potentials_{withdrawal,consumption}_s_39_2050.csv`
# by build_water_potentials.py
# at BUILD time -- they are NOT resolved at run time. Every config below writes
# to that SAME shared path, so the runs must not overlap: whichever finished
# last would leave its potentials file behind, and any run started concurrently
# could silently pick it up. `run.prefix` isolates only `results/`, not
# `resources/`.
#
# The script therefore:
#   1. runs one config at a time,
#   2. after each run re-reads the potentials file and records the achieved
#      availability, so a mis-set EF cannot pass unnoticed,
#   3. stops at the first failure (set -e) instead of producing a mixed set.
#
# Usage:
#   ./analysis/run_water_scenarios.sh             # all runs, 4 cores
#   CORES=8 ./analysis/run_water_scenarios.sh     # more cores
#   ONLY=ef30 ./analysis/run_water_scenarios.sh   # single run by tag
#   DRY_RUN=1 ./analysis/run_water_scenarios.sh   # list, do not execute

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CORES="${CORES:-4}"
ONLY="${ONLY:-}"
DRY_RUN="${DRY_RUN:-0}"
CONDA_ENV="${CONDA_ENV:-pypsa-eur-v033}"
CFG_DIR="config/water_sensitivity"
LOG_DIR="logs/water_scenarios"
SUMMARY="$LOG_DIR/summary.tsv"
POTENTIALS_WD="resources/water_potentials_withdrawal_s_39_2050.csv"
POTENTIALS_CS="resources/water_potentials_consumption_s_39_2050.csv"

if ! command -v snakemake >/dev/null 2>&1; then
    SNAKEMAKE=(conda run -n "$CONDA_ENV" snakemake)
else
    SNAKEMAKE=(snakemake)
fi

# Resolve the env's interpreter to an absolute path and call it directly.
# `conda run` buffers stdout, which makes it unusable inside command
# substitution (the captured string comes back empty).
if ENV_PYTHON=$(conda run -n "$CONDA_ENV" python -c 'import sys; print(sys.executable)' 2>/dev/null); then
    :
else
    ENV_PYTHON=$(command -v python)
fi
PYTHON=("$ENV_PYTHON")

# ---------------------------------------------------------------------------
# Run list. Each entry: <tag> <config> <what it varies>
#
# NOTE on redundancy: with EF=0.50 now the baseline, the INTENSITY `average`
# level and the availability `both/ef50` run are the SAME experiment
# (EF=0.50, bws, both constraints, average intensities). Only one is kept --
# `avail_both_ef50` -- and it doubles as the reference for the intensity scan.
# Likewise `constraint-mode both` would be identical to it, so only the two
# modes that actually differ (consumption_only with bwd, withdrawal_only with
# bws) are run here.
# ---------------------------------------------------------------------------
RUNS=(
    # --- EF (the main axis): group = both, competition = bws -------------
    "ef50      $CFG_DIR/config_water_avail_both_ef50.yaml        EF=0.50 baseline (both/bws)"
    "ef30      $CFG_DIR/config_water_avail_both_ef30.yaml        EF=0.30 (both/bws)"
    "ef70      $CFG_DIR/config_water_avail_both_ef70.yaml        EF=0.70 (both/bws)"
    # --- competition field paired with the quantity constrained ----------
    "cs_bwd    $CFG_DIR/config_water_avail_consumption_ef50.yaml EF=0.50, consumption only, bwd"
    "wd_bws    $CFG_DIR/config_water_avail_withdrawal_ef50.yaml  EF=0.50, withdrawal only, bws"
    # --- intensity scan, cap held at the EF=0.50 baseline ----------------
    "int_low   $CFG_DIR/config_water_low.yaml                    intensities low"
    "int_high  $CFG_DIR/config_water_high.yaml                   intensities high"
    # --- unconstrained counterfactual -----------------------------------
    "nocap     $CFG_DIR/config_water_nocap.yaml                  water cap OFF"
)

mkdir -p "$LOG_DIR"

if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY RUN -- the following ${#RUNS[@]} runs would execute serially:"
    for entry in "${RUNS[@]}"; do
        read -r tag cfg desc <<<"$entry"
        printf '  %-10s %-52s %s\n' "$tag" "$cfg" "$desc"
    done
    echo
    echo "Results:"
    echo "  EF + baseline      -> results/water_avail_both/"
    echo "  consumption (bwd)  -> results/water_avail_consumption/"
    echo "  withdrawal  (bws)  -> results/water_avail_withdrawal/"
    echo "  intensity scan     -> results/water_sens/"
    echo "  counterfactual     -> results/water_nocap_average/"
    exit 0
fi

echo "==> Serial water scenario run"
echo "    repo      : $REPO_ROOT"
echo "    cores     : $CORES"
echo "    runs      : ${#RUNS[@]}"
echo "    log dir   : $LOG_DIR"
echo
printf 'tag\tdescription\tavailable_km3_per_yr\tstatus\n' > "$SUMMARY"

START_ALL=$(date +%s)
n_done=0

for entry in "${RUNS[@]}"; do
    read -r tag cfg desc <<<"$entry"

    if [[ -n "$ONLY" && "$tag" != "$ONLY" ]]; then
        continue
    fi

    if [[ ! -f "$cfg" ]]; then
        echo "!!! missing config $cfg" >&2
        exit 1
    fi

    log="$LOG_DIR/$tag.log"
    echo "======================================================================"
    echo ">>> [$((n_done + 1))/${#RUNS[@]}] $tag -- $desc"
    echo "    config: $cfg"
    echo "    log   : $log"
    echo "======================================================================"

    START=$(date +%s)

    # `set -e` makes a failed solve abort the whole script rather than
    # continuing with an inconsistent set of runs.
    if ! "${SNAKEMAKE[@]}" --configfile "$cfg" --cores "$CORES" >"$log" 2>&1; then
        echo
        echo "!!! FAILED: $tag (see $log)"
        tail -25 "$log" >&2
        printf '%s\t%s\t\tFAILED\n' "$tag" "$desc" >> "$SUMMARY"
        exit 1
    fi

    ELAPSED=$(( $(date +%s) - START ))

    # Re-read the potentials actually on disk. This is the guard against a
    # config whose EF never reached build_water_potentials: without it a
    # silently-unchanged file would look like a successful run. Both quantities
    # are read, because they now carry different competition fields and so
    # scale slightly differently with EF.
    # NOTE: the interpreter is invoked by absolute path, not through
    # `conda run`, because `conda run` buffers stdout and returns an empty
    # string when captured via command substitution.
    avail="$("${PYTHON[@]}" -c "
import pandas as pd
wd = pd.read_csv('$POTENTIALS_WD', index_col=0).to_numpy().sum() / 1e9
cs = pd.read_csv('$POTENTIALS_CS', index_col=0).to_numpy().sum() / 1e9
print(f'wd={wd:.1f} cs={cs:.1f}')
" 2>/dev/null)"

    ef_used="$(grep -oE 'environmental_flow_share: [0-9.]+' "$cfg" | head -1 | grep -oE '[0-9.]+$')"
    field_used="$(grep -oE 'competition_field: [a-z]+' "$cfg" | head -1 | awk '{print $2}')"
    clim_used="$(grep -oE '^      scenario: [a-z0-9]+' "$cfg" | head -1 | awk '{print $2}')"

    echo "    done in ${ELAPSED}s | EF=$ef_used field=$field_used climate=$clim_used"
    echo "    potentials on disk: ${avail} km3/yr (incl. EU row)"
    printf '%s\t%s\t%s\tok\n' "$tag" "$desc" "$avail" >> "$SUMMARY"

    n_done=$((n_done + 1))
done

TOTAL=$(( $(date +%s) - START_ALL ))

echo
echo "======================================================================"
echo "All runs finished in $((TOTAL / 60)) min $((TOTAL % 60)) s."
echo "Summary:"
echo "  'available_km3_per_yr' is what the potentials files held at the END of"
echo "  each run, as wd=<withdrawal> cs=<consumption>. Both must scale with"
echo "  (1 - EF): wd ~683 / 488 / 293 km3/yr at EF=0.30 / 0.50 / 0.70, with cs"
echo "  ~15% higher because it competes against bwd. Unchanged values across EF"
echo "  variants mean the rebuild did not happen."
echo "======================================================================"
column -t -s $'\t' "$SUMMARY" || cat "$SUMMARY"

cat <<'EOF'

Next: compare. Each comparison below reads solved networks only, so the shared
potentials file no longer matters.

  # EF main effect (140 MtCO2 scenario)
  python analysis/water_sensitivity_compare.py \
      ef30=results/water_avail_both/9-yes-nonetwork-0-140-nopolicy-ef30 \
      ef50=results/water_avail_both/9-yes-nonetwork-0-140-nopolicy-ef50 \
      ef70=results/water_avail_both/9-yes-nonetwork-0-140-nopolicy-ef70

  # withdrawal (bws) vs consumption (bwd) definition of scarcity
  python analysis/water_scenario_analysis.py \
      withdrawal_only=results/water_avail_withdrawal/9-yes-nonetwork-0-140-nopolicy-ef50 \
      consumption_only=results/water_avail_consumption/9-yes-nonetwork-0-140-nopolicy-ef50

  # intensity uncertainty
  python analysis/water_sensitivity_compare.py \
      low=results/water_sens/9-yes-nonetwork-0-140-nopolicy-low \
      average=results/water_avail_both/9-yes-nonetwork-0-140-nopolicy-ef50 \
      high=results/water_sens/9-yes-nonetwork-0-140-nopolicy-high

  # effect of the cap itself
  python analysis/water_scenario_analysis.py \
      capped=results/water_avail_both/9-yes-nonetwork-0-140-nopolicy-ef50 \
      nocap=results/water_nocap_average/9-yes-nonetwork-0-140-nopolicy-nocap
EOF
