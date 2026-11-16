# SPDX-License-Identifier: MIT
"""Refresh water tracking and freeze physical capacities in the 2020 reference."""

if __package__:
    from ._bootstrap import REPO, STUDY
else:
    from _bootstrap import REPO, STUDY
import numpy as np
import pandas as pd


def validate_reference_fuel_sources(n):
    """Reject imported nuclear stock with no net uranium supply source."""
    nuclear = n.links.loc[n.links.carrier.eq("nuclear")]
    nuclear = nuclear.loc[nuclear.p_nom.gt(1e-6) | nuclear.p_nom_min.gt(1e-6)]
    for bus in nuclear.bus0.unique():
        supply = n.generators.loc[n.generators.bus.eq(bus)]
        if not (supply.p_nom.gt(0) | supply.p_nom_extendable).any():
            raise ValueError(f"Nuclear stock has no uranium supply on {bus}; cyclic storage is not a fuel source")


def heating_data_gaps(n, raw):
    """Identify missing source coverage per heat-conversion asset, not by shortfall.

    raw uses ISO2 country indices and native existing_heating_raw columns.
    Its scope is buildings, excluding district heat and biomass boilers.
    Known zero capacity is retained as data, never interpreted as missing.
    """
    rows = []
    for asset, link in n.links.iterrows():
        if not str(n.buses.carrier.get(link.bus1, "")).endswith("heat"):
            continue
        tech = next((t for t in ["gas boiler", "oil boiler", "resistive heater",
                                  "air heat pump", "ground heat pump", "biomass boiler"]
                     if str(link.carrier).endswith(t)), None)
        if tech is None:
            continue
        node = n.buses.at[link.bus1, "location"]
        country = str(node)[:2]
        reason = None
        columns = ["oil boiler", "coal boiler"] if tech == "oil boiler" else [tech]
        if str(n.buses.at[link.bus1, "carrier"]) == "urban central heat":
            reason = "district_heating_outside_source_scope"
        elif country not in raw.index:
            reason = "country_absent_from_source"
        elif not set(columns).issubset(raw.columns):
            reason = "technology_outside_source_scope"
        elif raw.loc[country, columns].isna().any():
            reason = "missing_source_values"
        if reason:
            rows.append(dict(asset=asset, node=node, bus=link.bus1,
                             carrier=link.carrier, technology=tech, reason=reason))
    return pd.DataFrame(rows, columns=["asset", "node", "bus", "carrier", "technology", "reason"])


def freeze_reference_capacities(n, freeze_heat=True, heat_gaps=None):
    """Fix electricity/heat generation, storage and grid capacities to imported stock.

    Fuel supply, distribution interfaces and non-power industrial processes remain
    service infrastructure; their expansion is reported separately, never labelled
    as imported legacy capacity by the baseline exporter.
    freeze_heat=False retains native heat expansion solely for a diagnostic
    comparison; the workflow requires diagnostic_only=True for this option.
    """
    rows = []
    for component, nominal in (("Generator", "p"), ("Link", "p"), ("StorageUnit", "p"),
                                ("Store", "e"), ("Line", "s")):
        frame = n.df(component)
        if frame.empty:
            continue
        col = f"{nominal}_nom"
        minimum = frame.get(col + "_min", pd.Series(0., index=frame.index))
        installed = np.maximum(frame[col], minimum)
        if component == "Generator":
            fixed = frame.bus.map(n.buses.carrier).isin(["AC", "low voltage"])
            fixed |= frame.carrier.str.contains("solar thermal", case=False)
        elif component == "Link":
            output = frame.bus1.map(n.buses.carrier).fillna("")
            fixed = output.isin(["AC", "low voltage"]) | (output.str.endswith("heat") & freeze_heat) | frame.carrier.str.contains("pipeline", case=False)
            eligible = frame.index.isin(heat_gaps.asset) if heat_gaps is not None else np.zeros(len(frame), dtype=bool)
            # Only originally expandable options can reconstruct missing stock;
            # observed vintage capacities are never relaxed or replaced.
            inferred = eligible & frame.p_nom_extendable
            frame["water_reference_reconstructed_heat"] = inferred
            fixed.loc[inferred] = False
            fixed |= frame.carrier.str.contains("battery charger|battery discharger|water tanks charger|water tanks discharger|water pits charger|water pits discharger", case=False)
            fixed &= ~frame.carrier.eq("electricity distribution grid")
        elif component == "Store":
            fixed = frame.carrier.str.contains("battery|water tanks|water pits|H2", case=False)
        else:
            fixed = pd.Series(True, index=frame.index)
        if not np.isfinite(installed.loc[fixed]).all():
            raise ValueError(f"Non-finite imported reference capacity in {component}")
        frame.loc[fixed, col] = installed.loc[fixed]
        frame.loc[fixed, col + "_extendable"] = False
        for asset in frame.index:
            rows.append(dict(component=component, asset=asset, carrier=frame.at[asset, "carrier"],
                             fixed_stock=bool(fixed[asset]), imported_capacity=float(installed[asset]),
                             extendable=bool(frame.at[asset, col + "_extendable"]),
                             reconstructed_heat=bool(frame.at[asset, "water_reference_reconstructed_heat"]) if component == "Link" else False))
    validate_reference_fuel_sources(n)
    return pd.DataFrame(rows)


def refresh_reference_water(n, costs, options):
    """Recreate bookkeeping only, after brownfield import added vintage assets."""
    from prepare_sector_network import add_water_tracking, define_spatial
    carriers = ["water withdrawal", "water consumption"]
    supplies = n.generators.index[n.generators.carrier.isin([f"{q} supply" for q in carriers])]
    buses = n.buses.index[n.buses.carrier.isin(carriers)]
    n.remove("Generator", supplies)
    n.remove("Bus", buses)
    n.remove("Carrier", n.carriers.index.intersection(carriers))
    spatial = define_spatial(n.buses.index[n.buses.carrier.eq("AC")], options)
    add_water_tracking(n, costs, options, spatial)
