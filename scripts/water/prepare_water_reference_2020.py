# SPDX-License-Identifier: MIT
"""Prepare isolated 2020 reference inputs and configuration; never solve implicitly."""

if __package__:
    from ._bootstrap import REPO, STUDY
else:
    from _bootstrap import REPO, STUDY
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd
import yaml


def select_stock(frame, year, countries, biomass_lifetime=25):
    """Select commissioned, surviving assets, retaining an explicit exclusion audit."""
    frame = frame.copy()
    frame["source_DateOut"] = frame.DateOut
    frame["retirement_inferred"] = frame.DateOut.isna() & frame.Fueltype.eq("Bioenergy") & frame.DateIn.notna()
    inferred = frame.retirement_inferred
    frame.loc[inferred, "DateOut"] = frame.loc[inferred, "DateIn"] + biomass_lifetime
    reasons = pd.Series("included", index=frame.index)
    reasons.loc[~frame.Country.isin(countries)] = "outside_model_countries"
    reasons.loc[frame.DateIn.isna()] = "unknown_commissioning_year"
    reasons.loc[frame.DateIn.gt(year)] = "commissioned_after_reference"
    reasons.loc[frame.DateOut.lt(year)] = "retired_before_reference"
    reasons.loc[frame.lat.isna() | frame.lon.isna()] = "missing_coordinates"
    frame["selection_reason"] = reasons
    frame["stock_year"] = year
    return frame.loc[reasons.eq("included")].copy(), frame


def reference_config(master, stock_file=None, resolution="1h", run_name="fixed_stock", diagnostic_only=False,
                     diagnostic_allow_heat_extension=False, heating_gap_policy=None):
    if diagnostic_allow_heat_extension and not diagnostic_only:
        raise ValueError("Heat extension is only permitted in a diagnostic reference")
    cfg = copy.deepcopy(master)
    version = cfg["sector"]["water"]["methodology_version"]
    cfg["run"].update(prefix=f"water_reference_2020_v{version}", name=run_name, scenarios={"enable": False})
    cfg["run"]["shared_resources"] = {"policy": True, "exclude": [
        "networks/base_s_{clusters}_elec", "networks/base_s_{clusters}_{opts}",
        "add_electricity", "prepare_network", "prepare_sector_network", "add_existing_baseyear",
        "snapshot_weightings_", "transport_demand_", "transport_data_", "avail_profile_", "dsm_profile_",
        "build_transport_demand", "build_existing_heating_distribution", "powerplants_s_", "build_powerplants",
    ]}
    cfg["foresight"] = "myopic"
    cfg["scenario"]["planning_horizons"] = [2020]
    cfg["clustering"]["temporal"]["resolution_sector"] = resolution
    cfg["costs"].update(year=2020, file="resources/costs_2020.csv")
    cfg["energy"]["energy_totals_year"] = 2019
    # Historical-stock operation should not be forced to achieve the future
    # net-zero target. Emissions remain reported for subsequent calibration.
    cfg["co2_budget"] = {2020: float("inf")}
    cfg["electricity"]["powerplants_filter"] = "DateIn <= 2020 and (DateOut >= 2020 or DateOut != DateOut)"
    cfg["existing_capacities"]["grouping_years_power"] = [y for y in cfg["existing_capacities"]["grouping_years_power"] if y <= 2020]
    cfg["existing_capacities"]["threshold_capacity"] = 0
    # Nuclear is imported once, as a vintage-specific Link in brownfield.
    cfg["pypsa_eur"]["Generator"] = [c for c in cfg["pypsa_eur"]["Generator"] if c != "nuclear"]
    sector = cfg["sector"]
    heating_gap_policy = heating_gap_policy or sector["water"].get("reference_heating_gap_policy", "missing_data_only")
    if heating_gap_policy not in ("strict", "missing_data_only"):
        raise ValueError(f"Unknown heating gap policy: {heating_gap_policy}")
    sector["water"]["availability"].update(enable=False, accounting="total", baseline_file=None)
    sector["water"]["sensitivity"]["level"] = "average"
    sector["water"]["supply_cost"] = 0.
    sector["water"]["reference_run"] = dict(enable=True, year=2020,
                                              stock_file=str(stock_file) if stock_file else None,
                                              freeze_generation=True, weather_year=2013,
                                              inventory_source="custom" if stock_file else "pypsa_default",
                                              diagnostic_only=diagnostic_only,
                                              diagnostic_allow_heat_extension=diagnostic_allow_heat_extension,
                                              heating_gap_policy=heating_gap_policy,
                                              inventory_status="candidate_requires_reconciliation" if stock_file else "standard_source_accepted")
    sector["co2_sequestration_potential"] = {2020: 0.}
    sector["endogenous_aviation"] = False
    sector["aviation_oil_share"] = {2020: 1.}
    sector["aviation_methanol_share"] = {2020: 0.}
    sector["shipping_oil_share"] = {2020: 1.}
    sector["shipping_methanol_share"] = {2020: 0.}
    sector["shipping_hydrogen_share"] = {2020: 0.}
    sector["reduce_space_heat_exogenously"] = False
    # These prospective pathways are not part of the 2020 stock. The historical
    # cost table also predates their custom multi-input efficiency parameters.
    for option in ("biogas_to_methanol", "e_biogas_methanol", "electrobiofuels", "e_bioSNG"):
        sector[option] = False
    for option in ("biomass_to_methanol", "biomass_to_methanol_cc", "e_biomethanol"):
        sector["methanol"][option] = False
    cfg["solving"]["options"].update(noisy_costs=False, skip_iterations=True, load_shedding=False)
    return cfg


def prepare(args):
    master = yaml.safe_load(args.master.read_text())
    version = master["sector"]["water"]["methodology_version"]
    directory = Path(f"resources/water/reference_2020/v{version}")
    directory.mkdir(parents=True, exist_ok=True)
    stock_path = None
    inventory_metadata = dict(inventory_source="pypsa_default", pipeline="scripts/build_powerplants.py",
                              conventional_source="powerplantmatching.powerplants(from_url=True)",
                              bioenergy_source="powerplantmatching.data.OPSD_VRE()",
                              renewables_source="IRENASTAT via add_existing_baseyear.py",
                              status="standard source accepted; historical completeness is a documented limitation")
    if args.inventory is not None:
        import pypsa
        from powerplantmatching.export import map_country_bus
        original = pd.read_csv(args.inventory, index_col=0)
        selected, audit = select_stock(original, 2020, master["countries"], master["costs"]["fill_values"]["lifetime"])
        network = pypsa.Network(args.network)
        selected = map_country_bus(selected.drop(columns="bus", errors="ignore"), network.buses)
        if selected.bus.isna().any():
            raise ValueError("Some 2020 plants could not be mapped to model buses")
        stock_path = directory / "powerplants_s_39_2020.csv"
        selected.to_csv(stock_path)
        audit.to_csv(directory / "powerplants_selection_audit.csv")
        selected.groupby(["Country", "Fueltype", "Technology"]).Capacity.sum().to_csv(directory / "capacity_summary_MW.csv")
        inventory_metadata = dict(inventory_source="custom", inventory=str(args.inventory.resolve()),
            inventory_sha256=hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
            included_rows=len(selected), excluded_rows=len(original)-len(selected),
            exclusion_reasons=audit.selection_reason.value_counts().to_dict(),
            status="candidate inventory; completeness and vintage assumptions require review")
    costs = Path("resources/costs_2020.csv")
    if costs.exists() and costs.read_bytes() != args.costs.read_bytes():
        raise ValueError(f"{costs} already differs from the selected 2020 cost source")
    if not costs.exists():
        shutil.copy2(args.costs, costs)
    config = reference_config(master, stock_path, args.resolution, args.run_name, args.diagnostic_only,
                              args.diagnostic_allow_heat_extension, args.heating_gap_policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(config, sort_keys=False))
    def source(path):
        return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    metadata = dict(year=2020, cost_source=source(args.costs), network=source(args.network),
                    **inventory_metadata)
    (directory / "provenance.json").write_text(json.dumps(metadata, indent=2))
    print(f"Prepared {args.output}; inventory source: {inventory_metadata['inventory_source']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=Path("config/config_water.yaml"))
    parser.add_argument("--inventory", type=Path, help="optional custom inventory; default uses the standard PyPSA-Eur build_powerplants rule")
    parser.add_argument("--network", type=Path, default=Path("resources/networks/base_s_39.nc"))
    parser.add_argument("--costs", type=Path, default=Path("resources/cost/costs_2020.csv"))
    parser.add_argument("--resolution", default="1h")
    parser.add_argument("--run-name", default="fixed_stock", help="isolate reference runs at different time resolutions")
    parser.add_argument("--diagnostic-only", action="store_true", help="mark a workflow test that cannot be exported as a formal baseline")
    parser.add_argument("--diagnostic-allow-heat-extension", action="store_true", help="diagnose missing heating stock while keeping power capacities fixed")
    parser.add_argument("--heating-gap-policy", choices=["strict", "missing_data_only"], help="override the master reference heating policy")
    parser.add_argument("--output", type=Path, default=Path("config/water_sensitivity/reference_2020.yaml"))
    prepare(parser.parse_args())
