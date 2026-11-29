# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Electrobiofuel extension (soft fork of PyPSA-Eur v2026.11.1).

Adds, on top of upstream:

* one set of electrobiofuel routes: e-biomethanol, biogas to methanol (+ CC),
  e-biogas-methanol, electrobiofuels (own parametrisation), e-bioSNG,
  grey and blue methanol;
* their waste heat to urban central heating;
* nodal supply of oil and methanol (each node has its own supply bus, store
  and, for oil, its own fossil source) with transport links between
  neighbouring nodes along ``sector.transport_corridors``;
* an annual cap on hydrogen production from electrolysis (TWh/a).

Options live under ``sector.electrobiofuel``, ``sector.liquid_fuel_supply``
and ``sector.h2_electrolysis_limit``. Technology parameters that are missing
from technology-data come from the custom cost file(s) in ``costs.custom_cost_fn``.

Every e-fuel route takes hydrogen from the node's ``H2`` bus; there is no
separate electrolysis buffer bus.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pypsa
import xarray as xr

logger = logging.getLogger(__name__)

LIQUID_FUELS = ("oil", "methanol")
ROUTE_CARRIERS = (
    "e-biomethanol",
    "biogas to methanol",
    "biogas to methanol CC",
    "e-biogas-methanol",
    "electrobiofuels",
    "e-bioSNG",
    "grey methanol",
    "blue methanol",
)
ROUTES = (
    "e_biomethanol",
    "biogas_to_methanol",
    "biogas_to_methanol_cc",
    "e_biogas_methanol",
    "electrobiofuels",
    "e_bioSNG",
    "grey_methanol",
    "blue_methanol",
)


# ---------------------------------------------------------------------------
# nodal oil and methanol supply
# ---------------------------------------------------------------------------


def regionalise_liquid_fuels(
    spatial: SimpleNamespace, nodes: pd.Index, options: dict
) -> None:
    """
    Make oil and/or methanol supply nodal (called at the end of ``define_spatial``).

    Upstream keeps a single ``EU oil`` / ``EU methanol`` bus even when demand
    is regional. With ``sector.liquid_fuel_supply.regional_<fuel>`` every node
    gets its own supply bus ``<node> <fuel>``; all producers, stores and (for
    oil) the fossil source then attach per node.
    """
    supply = options.get("liquid_fuel_supply", {})
    demand_flag = {
        "oil": options["regional_oil_demand"],
        "methanol": (options.get("methanol") or {}).get("regional_methanol_demand"),
    }
    for fuel in LIQUID_FUELS:
        if not supply.get(f"regional_{fuel}", False):
            continue
        if not demand_flag[fuel]:
            raise ValueError(
                f"sector.liquid_fuel_supply.regional_{fuel} requires regional {fuel} demand "
                f"(regional_oil_demand / methanol.regional_methanol_demand)."
            )
        if not options["biomass_spatial"]:
            raise ValueError(
                f"sector.liquid_fuel_supply.regional_{fuel} requires sector.biomass_spatial "
                "(biomass-based fuel links must connect node by node)."
            )
        ns = getattr(spatial, fuel)
        ns.nodes = nodes + f" {fuel}"
        ns.locations = nodes


def add_liquid_fuel_transport(
    n: pypsa.Network, spatial: SimpleNamespace, options: dict, corridors: dict
) -> None:
    """
    Add oil and methanol transport between neighbouring nodes.

    Follows ``add_biomass_transport``: one link per corridor and direction,
    lossless, with marginal cost = unit cost (EUR/MWh/km) x corridor length.
    Capacity is effectively unconstrained (1 TW); the cost stands for
    road/rail/barge freight.
    """
    supply = options.get("liquid_fuel_supply", {})
    for fuel in LIQUID_FUELS:
        if not supply.get(f"regional_{fuel}", False):
            continue
        cost = supply["transport_cost"][fuel]
        corr = corridors.get(fuel)
        if corr is None:
            raise ValueError(f"Add '{fuel}' to sector.transport_corridors.")
        if corr.empty:
            logger.info(f"No {fuel} transport corridors (single node?).")
            continue
        reverse = corr.rename(columns={"bus0": "bus1", "bus1": "bus0"})
        reverse.index = reverse.bus0 + " -> " + reverse.bus1
        transport = pd.concat([corr, reverse]).add_prefix(f"{fuel} transport ", axis=0)
        carrier = f"{fuel} transport"
        n.add(
            "Link",
            transport.index,
            bus0=transport.bus0 + f" {fuel}",
            bus1=transport.bus1 + f" {fuel}",
            # effectively unconstrained (as upstream oil refining); no `length`
            # attribute, so solve-time noisy_costs add no length-based capex
            p_nom=1e6,
            marginal_cost=cost * transport.length.values,
            carrier=carrier,
        )
        logger.info(
            f"Added {len(transport)} {fuel} transport links at {cost} EUR/MWh/km."
        )


# ---------------------------------------------------------------------------
# electrobiofuel routes
# ---------------------------------------------------------------------------


def _nodal(index, name: str) -> pd.Index:
    index = pd.Index(index)
    if len(index) == 1 and index[0].startswith("EU"):
        raise ValueError(f"{name} must be spatially resolved for electrobiofuel routes.")
    return index


def add_electrobiofuel_routes(
    n: pypsa.Network, costs: pd.DataFrame, spatial: SimpleNamespace, options: dict
) -> None:
    """Add the electrobiofuel and fossil methanol routes selected in ``sector.electrobiofuel``."""
    ebf = options["electrobiofuel"]
    factor = ebf.get("cost_factor") or 1.0

    if ebf["electrobiofuels"] and options["electrobiofuels"]:
        raise ValueError(
            "Both sector.electrobiofuels (upstream) and sector.electrobiofuel.electrobiofuels "
            "are on. Switch off the upstream one."
        )

    biomass_locs = _nodal(spatial.biomass.locations, "Solid biomass (biomass_spatial)")
    h2_for_biomass = pd.Index(biomass_locs) + " H2"

    if ebf["e_biomethanol"]:
        n.add(
            "Link",
            biomass_locs,
            suffix=" e-biomethanol",
            bus0=spatial.biomass.nodes,
            bus1=spatial.methanol.nodes,
            bus2=h2_for_biomass,
            bus3="co2 atmosphere",
            carrier="e-biomethanol",
            lifetime=costs.at["e-biomethanol", "lifetime"],
            efficiency=costs.at["e-biomethanol", "efficiency-biomass"],
            efficiency2=-costs.at["e-biomethanol", "efficiency-hydrogen-biomass"],
            efficiency3=-costs.at["solid biomass", "CO2 intensity"]
            + costs.at["biomass-to-methanol", "CO2 stored"]
            * (1 - costs.at["biomass-to-methanol", "capture rate"]),
            p_nom_extendable=True,
            # doi:10.1016/j.energy.2023.127202
            capital_cost=costs.at["biomass-to-methanol", "capital_cost"]
            * costs.at["biomass-to-methanol", "efficiency"]
            * 1.088709677
            * factor,
            marginal_cost=costs.at["biomass-to-methanol", "VOM"]
            * costs.at["biomass-to-methanol", "efficiency"]
            * 1.2,
        )

    if ebf["electrobiofuels"]:
        n.add(
            "Link",
            biomass_locs,
            suffix=" electrobiofuels",
            bus0=spatial.biomass.nodes,
            bus1=spatial.oil.nodes,
            bus2=h2_for_biomass,
            bus3="co2 atmosphere",
            carrier="electrobiofuels",
            lifetime=costs.at["electrobiofuels", "lifetime"],
            efficiency=costs.at["electrobiofuels", "efficiency-biomass"],
            efficiency2=-costs.at["electrobiofuels", "efficiency-hydrogen-biomass"],
            efficiency3=-costs.at["solid biomass", "CO2 intensity"]
            + costs.at["BtL", "CO2 stored"] * (1 - costs.at["BtL", "capture rate"]),
            p_nom_extendable=True,
            # doi:10.1016/j.fuel.2018.08.004
            capital_cost=costs.at["BtL", "capital_cost"]
            * costs.at["BtL", "efficiency"]
            * 1.025262061
            * factor,
            marginal_cost=costs.at["BtL", "VOM"] * costs.at["BtL", "efficiency"] * 1.5,
        )

    if ebf["e_bioSNG"]:
        n.add(
            "Link",
            biomass_locs,
            suffix=" e-bioSNG",
            bus0=spatial.biomass.nodes,
            bus1=spatial.gas.nodes,
            bus2=h2_for_biomass,
            bus3="co2 atmosphere",
            carrier="e-bioSNG",
            lifetime=costs.at["e-bioSNG", "lifetime"],
            efficiency=costs.at["e-bioSNG", "efficiency-biomass"],
            efficiency2=-costs.at["e-bioSNG", "efficiency-hydrogen-biomass"],
            efficiency3=-costs.at["solid biomass", "CO2 intensity"]
            + costs.at["BioSNG", "CO2 stored"] * (1 - costs.at["BioSNG", "capture rate"]),
            p_nom_extendable=True,
            # doi:10.1016/j.energy.2016.03.119
            capital_cost=costs.at["BioSNG", "capital_cost"]
            * costs.at["BioSNG", "efficiency"]
            * 1.04
            * factor,
            marginal_cost=costs.at["BioSNG", "VOM"] * costs.at["BioSNG", "efficiency"] * 1.1,
        )

    if ebf["biogas_to_methanol"] or ebf["biogas_to_methanol_cc"] or ebf["e_biogas_methanol"]:
        gas_locs = _nodal(spatial.gas.locations, "Gas (gas_network)")
        biogas_vom = ebf.get("biogas_transport_cost") or 0.0
        eff = costs.at["biogas-to-methanol", "efficiency-biogas"]
        capture = costs.at["biogas-to-methanol", "capture rate"]
        ci_biogas = costs.at["biogas", "CO2 intensity"]
        ci_meoh = costs.at["methanol", "CO2 intensity"]
        # carbon mass balance per MWh biogas: what is not in the methanol is
        # captured (CC route, at the capture rate) or vented. This replaces the
        # tabulated "CO2 stored", which left 0.039 tCO2/MWh unaccounted for.
        residual = ci_biogas - eff * ci_meoh
        # doi:10.1016/j.enconman.2025.120052
        capital_cost = eff * costs.at["biogas-to-methanol", "capital_cost"]
        marginal_cost = costs.at["biogas-to-methanol", "VOM"] * eff + biogas_vom

        if ebf["biogas_to_methanol"]:
            n.add(
                "Link",
                gas_locs,
                suffix=" biogas to methanol",
                bus0=spatial.gas.biogas,
                bus1=spatial.methanol.nodes,
                bus2="co2 atmosphere",
                carrier="biogas to methanol",
                lifetime=costs.at["biogas-to-methanol", "lifetime"],
                efficiency=eff,
                efficiency2=-ci_biogas + residual,
                p_nom_extendable=True,
                capital_cost=capital_cost,
                marginal_cost=marginal_cost,
            )

        if ebf["biogas_to_methanol_cc"]:
            n.add(
                "Link",
                gas_locs,
                suffix=" biogas to methanol CC",
                bus0=spatial.gas.biogas,
                bus1=spatial.methanol.nodes,
                bus2="co2 atmosphere",
                bus3=spatial.co2.nodes,
                carrier="biogas to methanol CC",
                lifetime=costs.at["biogas-to-methanol", "lifetime"],
                efficiency=eff,
                efficiency2=-ci_biogas + residual * (1 - capture),
                efficiency3=residual * capture,
                p_nom_extendable=True,
                capital_cost=capital_cost
                + costs.at["cement capture", "capital_cost"] * residual,
                marginal_cost=marginal_cost,
            )

        if ebf["e_biogas_methanol"]:
            e_eff = costs.at["e-biogas-methanol", "efficiency-biogas"]
            # carbon not converted to methanol is vented (mass balance, as above)
            e_residual = ci_biogas - e_eff * ci_meoh
            n.add(
                "Link",
                gas_locs,
                suffix=" e-biogas-methanol",
                bus0=spatial.gas.biogas,
                bus1=spatial.methanol.nodes,
                bus2=pd.Index(gas_locs) + " H2",
                bus3="co2 atmosphere",
                carrier="e-biogas-methanol",
                lifetime=costs.at["e-biogas-methanol", "lifetime"],
                efficiency=e_eff,
                efficiency2=-costs.at["e-biogas-methanol", "efficiency-hydrogen-biogas"],
                efficiency3=-ci_biogas + e_residual,
                p_nom_extendable=True,
                capital_cost=costs.at["e-biogas-methanol", "capital_cost"] * e_eff * factor,
                marginal_cost=costs.at["e-biogas-methanol", "VOM"] * e_eff + biogas_vom,
            )

    if ebf["grey_methanol"] or ebf["blue_methanol"]:
        eff = ebf["fossil_methanol_efficiency"]
        co2 = costs.at["gas", "CO2 intensity"] - eff * costs.at["methanol", "CO2 intensity"]
        base_capital = (
            costs.at["SMR", "capital_cost"] + costs.at["methanolisation", "capital_cost"] * eff
        )
        if ebf["grey_methanol"]:
            n.add(
                "Link",
                spatial.gas.locations,
                suffix=" grey methanol",
                bus0=spatial.gas.nodes,
                bus1=spatial.methanol.nodes,
                bus2="co2 atmosphere",
                carrier="grey methanol",
                efficiency=eff,
                efficiency2=co2,
                p_nom_extendable=True,
                capital_cost=base_capital,
                lifetime=costs.at["SMR", "lifetime"],
            )
        if ebf["blue_methanol"]:
            cc = options["cc_fraction"]
            n.add(
                "Link",
                spatial.gas.locations,
                suffix=" blue methanol",
                bus0=spatial.gas.nodes,
                bus1=spatial.methanol.nodes,
                bus2="co2 atmosphere",
                bus3=spatial.co2.nodes,
                carrier="blue methanol",
                efficiency=eff,
                efficiency2=co2 * (1 - cc),
                efficiency3=co2 * cc,
                p_nom_extendable=True,
                capital_cost=base_capital
                + costs.at["cement capture", "capital_cost"] * co2 * cc,
                lifetime=costs.at["SMR", "lifetime"],
            )


# ---------------------------------------------------------------------------
# waste heat
# ---------------------------------------------------------------------------


def _attach_heat(n: pypsa.Network, carrier: str, efficiency) -> int:
    """Route waste heat of ``carrier`` links to the urban central heat bus at their location."""
    links = n.links.index[n.links.carrier == carrier]
    if links.empty:
        return 0
    heat = n.links.loc[links, "bus0"].map(n.buses.location) + " urban central heat"
    has_heat = heat.isin(n.buses.index)
    links, heat = links[has_heat], heat[has_heat]
    if links.empty:
        return 0
    ports = sorted(int(c[3:]) for c in n.links.columns if c[:3] == "bus" and c[3:].isdigit())
    used = [p for p in ports if (n.links.loc[links, f"bus{p}"].fillna("") != "").any()]
    port = max(used) + 1
    bus, eff_col = f"bus{port}", f"efficiency{port}"
    if bus not in n.links.columns:
        n.links[bus] = ""
    if eff_col not in n.links.columns:
        n.links[eff_col] = 1.0
    if isinstance(efficiency, pd.Series):
        efficiency = efficiency.loc[links]
    n.links.loc[links, bus] = heat
    n.links.loc[links, eff_col] = efficiency
    return len(links)


def add_electrobiofuel_waste_heat(n: pypsa.Network, costs: pd.DataFrame, options: dict) -> None:
    """
    Waste heat of biofuel and e-fuel routes to district heating.

    Plain routes: (0.95 - efficiency) x share per unit input. E-fuel routes:
    (0.95 - total efficiency) x share x (1 + hydrogen input per unit biomass/biogas).
    """
    ebf = options["electrobiofuel"]
    biofuel = ebf.get("use_biofuel_waste_heat") or 0.0
    biosng = ebf.get("use_biosng_waste_heat") or 0.0
    meoh = options.get("use_methanolisation_waste_heat") or 0.0

    def plain(carrier, share):
        idx = n.links.index[n.links.carrier == carrier]
        return (0.95 - n.links.loc[idx, "efficiency"]) * share

    def efuel(tech, h2_param, share):
        return (
            (0.95 - costs.at[tech, "efficiency-tot"])
            * share
            * (1 + costs.at[tech, h2_param])
        )

    plan = []
    if biofuel:
        plan += [(c, plain(c, biofuel)) for c in ("biomass to liquid", "biomass to liquid CC")]
        plan += [("electrobiofuels", efuel("electrobiofuels", "efficiency-hydrogen-biomass", biofuel))]
    if biosng:
        plan += [(c, plain(c, biosng)) for c in ("BioSNG", "BioSNG CC")]
        plan += [("e-bioSNG", efuel("e-bioSNG", "efficiency-hydrogen-biomass", biosng))]
    if meoh:
        plan += [
            (c, plain(c, meoh))
            for c in (
                "biogas to methanol",
                "biogas to methanol CC",
                "biomass-to-methanol",
                "biomass-to-methanol CC",
            )
        ]
        plan += [
            ("e-biomethanol", efuel("e-biomethanol", "efficiency-hydrogen-biomass", meoh)),
            ("e-biogas-methanol", efuel("e-biogas-methanol", "efficiency-hydrogen-biogas", meoh)),
        ]
    for carrier, eff in plan:
        if carrier in set(n.links.carrier):
            k = _attach_heat(n, carrier, eff)
            logger.info(f"Waste heat of {carrier} to district heating at {k} nodes.")


BIOGENIC_INPUTS = {"solid biomass": "solid biomass", "biogas": "biogas"}
FUEL_CI = {"methanol": "methanol", "oil": "oil", "gas": "gas"}


def check_carbon_balance(n: pypsa.Network, costs: pd.DataFrame, tol: float = 1e-4) -> None:
    """
    Check the carbon balance of every electrobiofuel route.

    Per MWh input: carbon in the product + net CO2 to atmosphere + CO2 to
    storage must equal the fossil carbon of the input (0 for biogenic inputs,
    whose uptake is booked on the atmosphere port).
    """
    ports = sorted(int(c[3:]) for c in n.links.columns if c[:3] == "bus" and c[3:].isdigit())
    errors = []
    for route in ROUTE_CARRIERS:
        links = n.links[n.links.carrier == route]
        if links.empty:
            continue
        row = links.iloc[0]
        in_carrier = n.buses.at[row.bus0, "carrier"]
        fossil = 0.0 if in_carrier in BIOGENIC_INPUTS else costs.at[in_carrier, "CO2 intensity"]
        total = 0.0
        for p in ports[1:]:
            bus = row.get(f"bus{p}", "")
            if not isinstance(bus, str) or not bus:
                continue
            eff = row["efficiency"] if p == 1 else row[f"efficiency{p}"]
            carrier = n.buses.at[bus, "carrier"]
            if p == 1 and carrier in FUEL_CI:
                total += eff * costs.at[FUEL_CI[carrier], "CO2 intensity"]
            elif carrier in ("co2", "co2 stored"):
                total += eff
        if abs(total - fossil) > tol:
            errors.append(f"{route}: {total - fossil:+.4f} tCO2/MWh input")
    if errors:
        raise ValueError("Carbon balance violated: " + "; ".join(errors))
    logger.info("Carbon balance of electrobiofuel routes checked.")


def add_electrobiofuel_components(
    n: pypsa.Network,
    costs: pd.DataFrame,
    spatial: SimpleNamespace,
    options: dict,
    corridors: dict,
) -> None:
    """Entry point called from ``prepare_sector_network.main`` after upstream waste heat."""
    ebf = options.get("electrobiofuel", {})
    if any(ebf.get(k, False) for k in ROUTES):
        add_electrobiofuel_routes(n, costs, spatial, options)
        check_carbon_balance(n, costs)
        if options["heating"]:
            add_electrobiofuel_waste_heat(n, costs, options)
    add_liquid_fuel_transport(n, spatial, options, corridors)


# ---------------------------------------------------------------------------
# solve time: electrolysis cap
# ---------------------------------------------------------------------------


def add_h2_electrolysis_limit(n: pypsa.Network, snapshots: pd.DatetimeIndex) -> None:
    """
    Cap annual hydrogen output of electrolysis (``sector.h2_electrolysis_limit``, TWh/a).

    Counts links with carrier exactly ``H2 Electrolysis`` (hydrogen output =
    electricity input x efficiency), scaled to the modelled years.
    """
    cfg = n.config["sector"].get("h2_electrolysis_limit", {}) or {}
    if not cfg.get("enable", False):
        return
    limit = cfg.get("max_production", np.inf)
    if limit is None or not np.isfinite(limit):
        logger.info("H2 electrolysis limit not finite; skipped.")
        return
    links = n.links.index[n.links.carrier == "H2 Electrolysis"]
    if links.empty:
        logger.warning("No H2 Electrolysis links; electrolysis limit skipped.")
        return
    weights = n.snapshot_weightings.generators.loc[snapshots]
    nyears = weights.sum() / 8760.0
    p = n.model["Link-p"].loc[snapshots, links]
    sdim, ldim = p.dims
    coeff = xr.DataArray(
        np.outer(weights.values, n.links.loc[links, "efficiency"].values),
        coords={sdim: p.coords[sdim], ldim: p.coords[ldim]},
        dims=(sdim, ldim),
    )
    lhs = (p * coeff).sum()
    n.model.add_constraints(lhs <= limit * 1e6 * nyears, name="h2_electrolysis_limit")
    logger.info(f"H2 electrolysis limit {limit} TWh/a ({len(links)} links).")
