# Water-resource extension — analysis scripts

Standalone analysis for the water-availability constraint study. Nothing here is
part of the Snakemake workflow; the scripts only *read* solved networks.

For the workflow itself see `../doc/` and the entry points listed below.

## Where things live

| Location | Role | In the Snakemake DAG? |
|---|---|---|
| `scripts/build_water_potentials.py` | Builds the per-node monthly availability CSV | **yes** (`rule build_water_potentials`) |
| `scripts/water_intensities.py` | Runtime library: resolves `sensitivity.level` into coefficients | **yes** (imported by `prepare_sector_network.py`) |
| `scripts/water_summary.py` | Per-tech / per-node water tables + bar chart | **yes** (`rule make_water_summary`) |
| `scripts/water_shadow_prices.py` | Shadow prices, binding pattern, `scarcity_summary` | **yes** (`rule make_water_shadow_prices`) |
| `analysis/` (this folder) | Comparison / reporting scripts | no |
| `data/custom_extra_functionality.py` | The monthly constraint itself (solve-time) | **yes** |

`scripts/water_intensities.py` was split out of the former
`scripts/water_sensitivity.py` so that the runtime dependency stays small and
the config-generation code can live outside the workflow's script directory.
Both halves read the same `sector.water.sensitivity` block.

## Scripts in this folder

### `water_sensitivity.py` — config generation + intensity table

Writes ready-to-run configs; also prints the intensity table when called with no
flags. Generated configs go to `config/water_sensitivity/` (git-ignored — they
are reproducible from the master config).

```bash
# print the intensity sensitivity table
python analysis/water_sensitivity.py config/config_water.yaml

# per-intensity-level configs (low / average / high)
python analysis/water_sensitivity.py config/config_water.yaml \
    --generate --levels low,average,high

# availability-side (cap) variants, one constraint group at a time
python analysis/water_sensitivity.py config/config_water.yaml \
    --availability --avail-group both          # or consumption | withdrawal

# one config per constraint combination
python analysis/water_sensitivity.py config/config_water.yaml --constraint-modes

# cap-free counterfactual baseline
python analysis/water_sensitivity.py config/config_water.yaml --counterfactual
```

**Which quantity is capped vs which Aqueduct field is used.** The two are now
paired *per quantity*, because `bws` and `bwd` measure exactly the two
quantities the model caps, so each cap is compared against the field built from
the same quantity:

| capped quantity | competition field | file |
|---|---|---|
| withdrawal | `bws` = withdrawal / available | `water_potentials_withdrawal_s_*.csv` |
| consumption | `bwd` = consumption / available | `water_potentials_consumption_s_*.csv` |

`bws >= bwd` always, so the withdrawal limit is the more conservative of the
two. At EF=0.50 the implied domain-wide levels are 487.7 km3/yr (withdrawal)
and 560.3 km3/yr (consumption), a ~15% difference.

`--avail-group` selects only WHICH cap is enforced (`consumption`,
`withdrawal`, `both`); it no longer selects the field. Pass `--avail-field bws`
to force a single field for both quantities in a deliberately conservative run.

### `run_water_scenarios.sh` — serial driver

Runs the whole scenario set **one config at a time**.

```bash
CORES=8 ./analysis/run_water_scenarios.sh
ONLY=ef50 ./analysis/run_water_scenarios.sh     # a single run
DRY_RUN=1 ./analysis/run_water_scenarios.sh     # list only
```

> **Why serial:** `environmental_flow_share` and the competition fields are baked
> into `resources/water_potentials_{withdrawal,consumption}_s_39_2050.csv` by
> `build_water_potentials.py` at **build** time — they are not resolved at run
> time. Every variant writes those same shared paths, so concurrent runs would
> let one variant read another's potentials files. `run.prefix` isolates
> `results/` only, not `resources/`.

The driver re-reads both potentials files after each run and records the
achieved availability (`wd=… cs=…`) next to the config's declared EF in
`logs/water_scenarios/summary.tsv`, so a rebuild that silently did not happen is
visible.

### `water_scenario_analysis.py` — capped vs uncapped

The headline comparison: what the water constraint does to technology choice,
production, cost and spatio-temporal allocation.

```bash
python analysis/water_scenario_analysis.py \
    capped=results/water_avail_both/9-yes-nonetwork-0-140-nopolicy-ef50 \
    nocap=results/water_nocap_average/9-yes-nonetwork-0-140-nopolicy-nocap \
    -o results/water_scenario_analysis
```

The first label is the reference. Details worth knowing:

* the objective is corrected by subtracting the **water-bus bookkeeping cost**.
  `sector.water.supply_cost` prices the slack on *both* the withdrawal and the
  consumption bus, so a capped run (which uses less water) carries a smaller
  charge than an uncapped one; that difference is an accounting artefact and is
  removed before attributing any cost to the constraint.
* the constraint LHS is decomposed into its four terms: supply-generator
  dispatch, PV panel cleaning, existing fixed-capacity plants, and carbon
  capture.

### `water_sensitivity_compare.py` — across intensity levels

Collects several solved runs and tabulates water use, the binding pattern and
shadow prices.

```bash
python analysis/water_sensitivity_compare.py \
    low=results/water_sens/9-yes-nonetwork-0-140-nopolicy-low \
    average=results/water_avail_both/9-yes-nonetwork-0-140-nopolicy-ef50 \
    high=results/water_sens/9-yes-nonetwork-0-140-nopolicy-high \
    -o results/water_sensitivity_comparison.csv
```

## Outputs already produced

| File | Content |
|---|---|
| `results/water_step2_comparison.csv` | CO2-resolution variants (step 2, exploratory) |
| `results/water_spatial_cc_comparison.csv` | EU-pooled vs nodal capture water (step 1) |
| `results/water_constraint_modes_comparison.csv` | consumption / withdrawal / both |
| `results/water_sensitivity_comparison*.csv` | across intensity levels |

The step-2 comparison scripts were removed once the baseline was fixed to the
pooled-CO2 configuration; the CSVs are kept as the record of that investigation.

## Reading the results

Two conventions are easy to get wrong:

* **Availability vs use.** `water_scarcity_summary_*.csv` reports
  `max_utilisation = monthly water use / monthly limit` per (bus, quantity) and
  `binding_months`. A row is *binding* only when
  `|mu| > 1e-6 AND utilisation > 1 - 1e-4`; the dual alone is unreliable because
  the barrier solver leaves ~1e-10 noise on slack rows.
* **Shadow prices are not a water price.** `mu` is "EUR saved per extra m3
  available in that node and month". It is bounded by the cost of the
  alternative (`supply_cost` = 0.5 EUR/m3 for the uncapped slack), so it can
  legitimately reach hundreds of EUR/m3 where the constraint forces a
  technology switch — but it must not be read as a market price.

### Known modelling caveat

`bws` is `withdrawal / available`, so it exceeds 1 wherever a basin is
over-abstracted; across the Aqueduct sub-basins ~22% of July values are >= 1,
almost all in the Mediterranean. Because the availability formula uses
`(1 - bws)` as the share left for energy and the code clips it at 0.99, those
nodes get 1% of their remaining runoff in the driest months. This is a real
model behaviour, not a bug, but it concentrates the binding pattern on a handful
of nodes and inflates their shadow prices. Report those nodes explicitly.
