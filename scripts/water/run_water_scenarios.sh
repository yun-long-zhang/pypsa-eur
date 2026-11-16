#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run the versioned water suite and validate each solved artifact.
# DRY_RUN=1 lists experiments; ONLY=ef50 selects one; CORES=8 sets parallelism.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
CORES="${CORES:-4}"
ONLY="${ONLY:-}"
CONDA_ENV="${CONDA_ENV:-pypsa-eur-v033}"
ENV_PYTHON="${ENV_PYTHON:-$(conda run -n "$CONDA_ENV" python -c 'import sys; print(sys.executable)' | tail -n 1)}"
[[ -x "$ENV_PYTHON" ]] || { echo "Cannot locate Python in $CONDA_ENV" >&2; exit 1; }
read -r RUN_PREFIX ACCOUNTING < <("$ENV_PYTHON" -c 'import yaml; c=yaml.safe_load(open("config/config_water.yaml")); w=c["sector"]["water"]; a=w["availability"].get("accounting", "total"); print("water_v{}_{}".format(w["methodology_version"], "stock2020" if a == "incremental" else "total"), a)')
CFG_DIR="config/water_sensitivity/${RUN_PREFIX#water_}"
RUNS=(ef50 ef30 ef70 consumption withdrawal low nocap climate_bau climate_pes stress100)
# The high CCGT endpoint currently has consumption > withdrawal. Keep it an
# explicit opt-in until paired literature coefficients have been supplied.
if [[ "${INCLUDE_HIGH:-0}" == "1" || "$ONLY" == "high" ]]; then
    RUNS+=(high)
fi
if [[ -n "$ONLY" && " ${RUNS[*]} " != *" $ONLY "* ]]; then
    echo "Unknown ONLY tag: $ONLY" >&2
    exit 1
fi
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    for tag in "${RUNS[@]}"; do
        [[ -z "$ONLY" || "$ONLY" == "$tag" ]] || continue
        echo "$tag -> $CFG_DIR/config_water_$tag.yaml -> results/$RUN_PREFIX/<scenario>-$tag/"
    done
    exit 0
fi
SNAKEMAKE="$(dirname "$ENV_PYTHON")/snakemake"
LOG_DIR="logs/$RUN_PREFIX"
mkdir -p "$LOG_DIR"
# Always regenerate from one master to prevent old generated configs being reused.
"$ENV_PYTHON" scripts/water/water_sensitivity.py config/config_water.yaml \
    --research-suite -o "$CFG_DIR"
for tag in "${RUNS[@]}"; do
    [[ -z "$ONLY" || "$ONLY" == "$tag" ]] || continue
    cfg="$CFG_DIR/config_water_$tag.yaml"
    "$ENV_PYTHON" -c 'import sys,yaml; sys.path.insert(0,"scripts"); from water.water_intensities import resolve_water_intensities; c=yaml.safe_load(open(sys.argv[1])); resolve_water_intensities(c["sector"]["water"])' "$cfg"
    if [[ "$ACCOUNTING" == "incremental" ]]; then
        "$ENV_PYTHON" -c 'import pathlib,sys,yaml; c=yaml.safe_load(open(sys.argv[1])); a=c["sector"]["water"]["availability"]; p=pathlib.Path(a["baseline_file"]); assert p.is_file(), f"Missing audited 2020 baseline: {p}. Prepare 2020 stock, monthly activity and water intensities; do not use a 2050 surviving-fleet baseline."' "$cfg"
    fi
done
# Validate every requested case before spending time on any hourly solve.
for tag in "${RUNS[@]}"; do
    [[ -z "$ONLY" || "$ONLY" == "$tag" ]] || continue
    cfg="$CFG_DIR/config_water_$tag.yaml"
    echo "Running $tag; log: $LOG_DIR/$tag.log"
    if ! "$SNAKEMAKE" --configfile "$cfg" --cores "$CORES" >"$LOG_DIR/$tag.log" 2>&1; then
        tail -n 25 "$LOG_DIR/$tag.log" >&2
        exit 1
    fi
    "$ENV_PYTHON" scripts/water/validate_water_run.py "$cfg" >"$LOG_DIR/$tag.validation.jsonl"
    echo "Validated $tag: $LOG_DIR/$tag.validation.jsonl"
done
echo "Completed. Compare only runs under results/$RUN_PREFIX/."
