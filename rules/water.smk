# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Soft fork: water-resource extension (scripts/water) and electrobiofuel inputs."""


def _water_cfg(w):
    return config_provider("sector", "water", default={})(w) or {}


def _water_capped(w):
    water = _water_cfg(w)
    return bool(water.get("enable") and (water.get("availability") or {}).get("enable"))


def input_water_sources(w):
    """Raw hydrology inputs, so edited data invalidate the water budget."""
    from scripts.water.build_water_potentials import hydrology_source_paths

    avail = _water_cfg(w).get("availability") or {}
    return [str(p) for p in hydrology_source_paths(avail)]


def input_water_intensities(w):
    """The intensity workbook: edits must invalidate the composed network."""
    from scripts.water.water_intensities import intensity_path

    water = _water_cfg(w)
    if water.get("enable") and water.get("intensity_file"):
        return str(intensity_path(water["intensity_file"]))
    return []


def input_soft_fork_compose(w):
    """Extra compose inputs: module code (imported modules are not tracked) and water data."""
    inputs = dict(
        electrobiofuel_code="scripts/electrobiofuel.py",
        water_tracking_code="scripts/water/tracking.py",
    )
    if _water_cfg(w).get("enable"):
        inputs["water_intensity_code"] = "scripts/water/water_intensities.py"
        inputs["water_intensity_table"] = input_water_intensities(w)
    if _water_capped(w):
        inputs["water_input_code"] = "scripts/water/model_inputs.py"
        for key, fn in (
            ("water_potentials_withdrawal", "water/potentials_withdrawal_{horizon}.csv"),
            ("water_potentials_consumption", "water/potentials_consumption_{horizon}.csv"),
            ("water_budget", "water/budget_{horizon}.csv"),
            ("water_budget_metadata", "water/budget_{horizon}.json"),
        ):
            inputs[key] = resources(fn)
    return inputs


def input_soft_fork_solve(w):
    """Extra solve inputs, for invalidation only (the constraint reads the config)."""
    inputs = dict(electrobiofuel_code="scripts/electrobiofuel.py")
    water = _water_cfg(w)
    if not water.get("enable"):
        return inputs
    inputs["water_constraint_code"] = "scripts/water/custom_extra_functionality.py"
    inputs["water_baseline_code"] = "scripts/water/water_baseline.py"
    inputs["water_intensity_table"] = input_water_intensities(w)
    avail = water.get("availability") or {}
    if avail.get("enable") and avail.get("accounting", "total") == "incremental":
        # a fixed file if given, else the reference built for the model regions
        inputs["water_baseline"] = avail.get("baseline_file") or resources(
            "water/thermal_reference.csv"
        )
    return inputs


def input_thermal_reference_monthly(w):
    avail = _water_cfg(w).get("availability") or {}
    ref = avail.get("thermal_reference") or {}
    return ref.get("monthly_generation", "data/water/eurostat/nrg_cb_pem_GWH_2015.json")


rule build_water_thermal_reference:
    """Reference-year (2015) water use of the operating thermal fleet, for incremental accounting."""
    params:
        water=config_provider("sector", "water"),
    input:
        code="scripts/water/build_water_thermal_reference.py",
        intensity_code="scripts/water/water_intensities.py",
        intensity_table=input_water_intensities,
        powerplants=rules.retrieve_powerplants.output["powerplants"],
        eurostat_balances=rules.retrieve_eurostat_balances.output["tsv_gz"],
        monthly_generation=input_thermal_reference_monthly,
        regions_onshore=resources("onshore_regions.geojson"),
    output:
        baseline=resources("water/thermal_reference.csv"),
        metadata=resources("water/thermal_reference.json"),
        detail=resources("water/thermal_reference.detail.csv"),
    threads: 1
    resources:
        mem_mb=4000,
    log:
        logs("water/build_water_thermal_reference.log"),
    benchmark:
        benchmarks("water/build_water_thermal_reference")
    script:
        scripts("water/build_water_thermal_reference.py")


rule build_water_potentials:
    """Monthly per-node water budgets (CwatM / ERA5 x Aqueduct) for the availability constraint."""
    params:
        water_availability=config_provider("sector", "water", "availability"),
        water_enable=config_provider("sector", "water", "enable"),
    input:
        water_input_code="scripts/water/model_inputs.py",
        source_data=input_water_sources,
        clustered_pop_layout=resources("pop_layout.csv"),
        regions_onshore=resources("onshore_regions.geojson"),
        cutout=lambda w: input_cutout(w),
    output:
        water_potentials_withdrawal=resources("water/potentials_withdrawal_{horizon}.csv"),
        water_potentials_consumption=resources("water/potentials_consumption_{horizon}.csv"),
        water_budget=resources("water/budget_{horizon}.csv"),
        water_budget_metadata=resources("water/budget_{horizon}.json"),
    threads: 1
    resources:
        mem_mb=2000,
    log:
        logs("build_water_potentials_{horizon}.log"),
    benchmark:
        benchmarks("build_water_potentials_{horizon}")
    script:
        scripts("water/build_water_potentials.py")


rule make_water_summary:
    """Water use by node, technology and month of a solved network."""
    params:
        water_enable=config_provider("sector", "water", "enable"),
    input:
        network=RESULTS + "networks/solved_{horizon}.nc",
    output:
        water_by_node=RESULTS + "csvs/water_by_node_{horizon}.csv",
        water_long=RESULTS + "csvs/water_{horizon}.csv",
        water_by_tech=RESULTS + "csvs/water_by_tech_{horizon}.csv",
        water_readme=RESULTS + "csvs/water_README_{horizon}.txt",
        water_plot=RESULTS + "figures/water_{horizon}.pdf",
    threads: 1
    resources:
        mem_mb=8000,
    log:
        RESULTS + "logs/make_water_summary_{horizon}.log",
    benchmark:
        RESULTS + "benchmarks/make_water_summary_{horizon}"
    script:
        scripts("water/water_summary.py")


rule make_water_shadow_prices:
    """Duals of the monthly water constraints, from n.global_constraints."""
    params:
        water_enable=config_provider("sector", "water", "enable"),
        availability_enable=config_provider(
            "sector", "water", "availability", "enable", default=False
        ),
        shadow_prices_enable=config_provider(
            "sector", "water", "availability", "shadow_prices", default=False
        ),
    input:
        network=RESULTS + "networks/solved_{horizon}.nc",
    output:
        shadow_prices=RESULTS + "csvs/water_shadow_prices_{horizon}.csv",
        scarcity_summary=RESULTS + "csvs/water_scarcity_summary_{horizon}.csv",
    threads: 1
    resources:
        mem_mb=8000,
    log:
        RESULTS + "logs/make_water_shadow_prices_{horizon}.log",
    benchmark:
        RESULTS + "benchmarks/make_water_shadow_prices_{horizon}"
    script:
        scripts("water/water_shadow_prices.py")


_water = config["sector"].get("water", {}) or {}
WATER_OUTPUTS = (
    [RESULTS + "csvs/water_by_tech_{horizon}.csv"]
    + (
        [RESULTS + "csvs/water_scarcity_summary_{horizon}.csv"]
        if (_water.get("availability") or {}).get("shadow_prices")
        else []
    )
    if _water.get("enable")
    else []
)
