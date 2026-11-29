# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Water tracking for the water-resource extension (soft fork of PyPSA-Eur v2026.11.1).

Moved out of ``prepare_sector_network`` (``add_water_tracking``,
``account_existing_water_use``) unchanged; new entry points:

* :func:`water_spatial` -- called at the end of ``define_spatial``; nodalises the
  process-emission accounting when ``sector.water.spatialise_process_emissions_cc``
  is on, so industrial carbon-capture water lands on the node's own water
  constraint (CO2 sinks stay pooled);
* :func:`add_water_components` -- called at the end of ``compose_network``,
  after all technologies, temporal aggregation and heat-bus clustering;
* :func:`water_config` -- the run config of a network, for networks written by
  this branch (``n.meta["snakemake_config"]``) and by the v2025.04-based branch
  (config at the top level of ``n.meta``).
"""

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pypsa

logger = logging.getLogger(__name__)


def water_config(n: pypsa.Network) -> dict:
    """Run config stored on a network, old or new layout."""
    meta = n.meta or {}
    return meta.get("snakemake_config", meta)


def process_emissions_are_nodal(options: dict) -> bool:
    """
    Whether process emissions are tracked per node.

    ``co2_spatial`` nodalises the whole CO2 system (upstream). The water-only
    switch ``water.spatialise_process_emissions_cc`` nodalises only the
    process-emission buses: carbon capture draws water on the bus holding the
    CO2 it captures, and with one EU-level bus all industrial-capture water
    (~130 Mm3/yr) would sit on the synthetic EU water node, whose limit never
    binds. CO2 sinks (``co2 stored``, ``co2 atmosphere``) stay pooled.
    """
    water = options.get("water", {}) or {}
    return bool(
        options.get("co2_spatial")
        or (water.get("enable") and water.get("spatialise_process_emissions_cc"))
    )


def water_spatial(spatial: SimpleNamespace, nodes: pd.Index, options: dict) -> None:
    """Set the process-emission buses and their locations (end of ``define_spatial``)."""
    if process_emissions_are_nodal(options):
        spatial.co2.process_emissions = nodes + " process emissions"
        spatial.co2.process_emission_locations = nodes
    else:
        spatial.co2.process_emission_locations = spatial.co2.locations


WATER_SUPPLY_CARRIERS = ("water withdrawal supply", "water consumption supply")


def reset_water_supply_costs(n: pypsa.Network, config: dict) -> None:
    """Undo solve-time marginal-cost noise on the water supply generators."""
    water = (config.get("sector", {}) or {}).get("water", {}) or {}
    gens = n.generators.index[n.generators.carrier.isin(WATER_SUPPLY_CARRIERS)]
    if len(gens):
        n.generators.loc[gens, "marginal_cost"] = float(water.get("supply_cost", 0.0))


def add_water_components(n: pypsa.Network, inputs, params, costs: pd.DataFrame) -> None:
    """Entry point from ``compose_network`` (no-op unless ``sector.water.enable``)."""
    options = params.sector
    if not (options.get("water", {}) or {}).get("enable", False):
        return
    nodes = pd.read_csv(inputs.clustered_pop_layout, index_col=0).index
    spatial = SimpleNamespace(nodes=nodes)
    add_water_tracking(
        n,
        costs,
        options,
        spatial,
        withdrawal_potentials_file=inputs.get("water_potentials_withdrawal") or None,
        consumption_potentials_file=inputs.get("water_potentials_consumption") or None,
        budget_table_file=inputs.get("water_budget") or None,
    )
    if inputs.get("water_budget_metadata"):
        import json

        with open(inputs.water_budget_metadata) as stream:
            n.meta["water_input_provenance"] = json.load(stream)


def add_water_tracking(
    n,
    costs,
    options,
    spatial,
    withdrawal_potentials_file=None,
    consumption_potentials_file=None,
    budget_table_file=None,
):
    """
    Attach per-node water buses (withdrawal & consumption) to water-consuming
    Links (new-build technologies).

    Research extension that models the water footprint of energy technologies.
    Two distinct quantities are tracked (standard distinction in the
    water-energy-nexus literature, cf. Macknick et al. 2012):

    * **withdrawal** : total water abstracted from the source. Attached as
      ``bus5`` with ``efficiency5 = -withdrawal_intensity``.
    * **consumption** : water actually lost to the basin (withdrawal minus
      return flow). Attached as ``bus6`` with ``efficiency6 =
      -consumption_intensity``.

    PyPSA Link convention: a port with *negative* efficiency withdraws from its
    bus, so the water removed from ``<node> water`` is ``-efficiency * p``.

    An unconstrained, low-marginal-cost water-supply generator is attached to
    each water bus so the network stays feasible and total water use can be
    read from the generator dispatch (pure bookkeeping for now). A volumetric
    cap can be added later by bounding or removing these generators.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object to be modified in-place.
    costs : pd.DataFrame
        Cost assumptions (unused here except signature consistency).
    options : dict
        Sector options. Must contain ``water`` with keys ``enable``,
        ``withdrawal`` and ``consumption`` (both dicts of
        tech -> m^3/MWh) and ``fuel_input_based`` (dict containing
        ``withdrawal`` and ``consumption`` sub-dicts for fuel-input techs).
    spatial : SimpleNamespace
        Namespace providing node locations (only the global ``spatial.nodes``
        list is used).
    withdrawal_potentials_file : str, optional
        Path to the per-node monthly WITHDRAWAL availability CSV (index = node,
        columns 1..12, unit m^3/month). If provided and the availability
        constraint is enabled in ``options["water"]["availability"]``, the
        monthly limits are stored as extra columns on the water-withdrawal
        supply generators and enforced later in ``custom_extra_functionality``.
    consumption_potentials_file : str, optional
        Same for CONSUMPTION. Kept separate because the two quantities are
        compared against different Aqueduct stress fields (``bws`` for
        withdrawal, ``bwd`` for consumption), so their monthly limits differ.

    Returns
    -------
    None
    """
    water_cfg = options.get("water", {})
    if not water_cfg.get("enable", False):
        return

    # Overlay the sensitivity level (low / average / high) onto the point
    # estimates in the config tables. `average` reproduces them exactly, so this
    # is a no-op for a normal run.
    from scripts.water.water_intensities import resolve_water_intensities

    water_cfg = resolve_water_intensities(water_cfg)
    if water_cfg.get("_intensity_snapshot"):
        n.meta["water_intensity_snapshot"] = water_cfg["_intensity_snapshot"]
    process_map = {**water_cfg.get("withdrawal", {}),
                   **water_cfg.get("fuel_input_based", {}).get("withdrawal", {})}
    uncovered = [c for c in n.links.carrier.unique()
                 if " CC" in c and c not in process_map
                 and process_map.get(c.replace(" CC", ""), 0.) > 0]
    if uncovered:
        raise ValueError(f"CC process water not configured for {uncovered}; add explicit intensities or process_intensity_inheritance")
    if water_cfg.get("sensitivity", {}).get("level", "average") != "average":
        logger.info(
            "Water: using sensitivity level '%s' for the intensity tables.",
            water_cfg["sensitivity"]["level"],
        )

    logger.info(
        "Adding water tracking: withdrawal (bus5) + consumption (bus6) "
        "(research extension)."
    )

    nodes = pd.Index(spatial.nodes)

    n.add("Carrier", "water withdrawal")
    n.add("Carrier", "water consumption")

    # Some technologies live on an EU-level bus (e.g. copperplate ammonia or a
    # single EU H2 bus). Give them their own water bus pair so their water use
    # is still accounted for, rather than being silently skipped.
    include_eu = water_cfg.get("include_eu_bus", True)
    all_buses = [*nodes, "EU"] if include_eu else list(nodes)
    all_locs = [*nodes, "EU"] if include_eu else list(nodes)

    withdrawal_buses = pd.Index([b + " water" for b in all_buses])
    consumption_buses = pd.Index([b + " water consumption" for b in all_buses])
    n.add(
        "Bus",
        withdrawal_buses,
        location=all_locs,
        carrier="water withdrawal",
        unit="m^3",
    )
    n.add(
        "Bus",
        consumption_buses,
        location=all_locs,
        carrier="water consumption",
        unit="m^3",
    )

    # Supply generators (bookkeeping). p_nom only needs to cover the maximum
    # instantaneous water flow in a single snapshot; the annual/monthly scarcity
    # is enforced separately (e_sum_max in the base case, or the monthly
    # constraint columns below). A sane finite p_nom also keeps the LP well
    # conditioned (1e12 caused "excessively large bounds" and sub-optimal solves).
    supply_cost = water_cfg.get("supply_cost", 0.0)
    supply_p_nom = water_cfg.get("supply_p_nom", 1e7)  # m^3/h
    n.add(
        "Generator",
        withdrawal_buses + " supply",
        bus=withdrawal_buses,
        carrier="water withdrawal supply",
        p_nom=supply_p_nom,
        marginal_cost=supply_cost,
    )
    n.add(
        "Generator",
        consumption_buses + " supply",
        bus=consumption_buses,
        carrier="water consumption supply",
        p_nom=supply_p_nom,
        marginal_cost=supply_cost,
    )

    # ---- monthly availability limits (stored as extra columns) --------------
    # The actual constraint is added in custom_extra_functionality at solve time.
    # We only attach the monthly per-node limit here so it survives the netCDF
    # round-trip and is available to the solver.
    #
    # There are TWO independent matrices -- one per capped quantity -- because
    # "how much may be abstracted" (withdrawal) and "how much may be lost to the
    # basin" (consumption) are compared against different Aqueduct stress fields
    # (`bws` vs `bwd`) and therefore have different monthly limits. Using one
    # matrix for both would charge the withdrawal cap against a consumption-based
    # water budget, which is not the same constraint.
    avail_cfg = water_cfg.get("availability", {})
    limit_files = {
        "withdrawal": withdrawal_potentials_file,
        "consumption": consumption_potentials_file,
    }
    if avail_cfg.get("enable", False) and not all(limit_files.values()):
        raise ValueError("Water availability enabled but a quantity's potential file is missing")
    if avail_cfg.get("enable", False) and any(limit_files.values()):
        # quantity -> (column prefix, generator index of its supply slack)
        quantity_specs = {
            "withdrawal": (
                "water_withdrawal_limit",
                withdrawal_buses + " supply",
            ),
            "consumption": (
                "water_consumption_limit",
                consumption_buses + " supply",
            ),
        }
        # BOTH monthly limit column sets are attached UNCONDITIONALLY, and
        # `constrain_withdrawal` / `constrain_consumption` are applied later in
        # custom_extra_functionality.
        #
        # Store both quantities so solve-time cap switches never remove the
        # coefficients needed by accounting. v2 additionally isolates each
        # prepared network and its source budgets by experiment.
        for m in range(1, 13):
            n.generators[f"water_consumption_limit_{m}"] = np.nan
            n.generators[f"water_withdrawal_limit_{m}"] = np.nan

        for quantity, (col_prefix, supply_gen) in quantity_specs.items():
            path = limit_files[quantity]
            if budget_table_file:
                from scripts.water.model_inputs import read_budget_table
                avail = read_budget_table(budget_table_file, quantity, all_locs, avail_cfg)
            else:
                # Compatibility for older prepared-network tools; the native
                # workflow always supplies the audited long table.
                avail = pd.read_csv(path, index_col=0)
                avail.columns = [int(c) for c in avail.columns]
            # Align to the water buses actually built (nodes, plus 'EU' when the
            # EU-level bus is enabled).
            avail = avail.reindex(all_locs)
            if (not set(range(1, 13)).issubset(avail.columns)
                    or not np.isfinite(avail.to_numpy(dtype=float)).all()
                    or (avail.to_numpy(dtype=float) < 0).any()):
                raise ValueError(
                    f"Water availability {path} must contain finite nonnegative "
                    "limits for all water nodes and all 12 months"
                )
            for m in range(1, 13):
                if m in avail.columns:
                    n.generators.loc[supply_gen, f"{col_prefix}_{m}"] = avail[m].values
            logger.info(
                "Water: attached monthly %s limit columns (m^3/month) from %s to "
                "%d water-bus generators. Enforcement is decided at solve time by "
                "availability.constrain_%s.",
                quantity,
                path,
                len(supply_gen),
                quantity,
            )

    def attach(link_index, withdrawal_intensity, consumption_intensity, basis="output"):
        """
        Attach water ports to a set of Links.

        Intensities are given in m^3 per MWh of the Link's **bus1 output** -- the
        convention used by the literature (Macknick et al. 2012). PyPSA anchors a
        Link's variable ``p`` to its bus0 (input) side, so the intensity is first
        converted to the input basis by multiplying by the Link's efficiency:

            water[m^3 / MWh_input] = intensity[m^3 / MWh_output] * efficiency1

        (multiplying, not dividing: 1 MWh of input yields ``efficiency1`` MWh of
        output). DAC instead uses an explicit captured-CO2 mass basis.

        Links whose output (bus1) resolves to a location without a per-node
        water bus (e.g. EU-level plants such as a single EU ammonia/H2 bus) are
        skipped, otherwise they would reference a non-existent water bus and
        fail PyPSA's consistency check.
        """
        link_index = link_index.intersection(n.links.index)
        if link_index.empty:
            return

        loc = n.links.loc[link_index, "bus1"].map(n.buses.location)

        # keep only links whose location actually has water buses built
        valid = loc.isin(all_locs)
        if not valid.all():
            skipped = link_index[~valid]
            raise ValueError(f"Water-consuming links have no local water bus: {skipped.tolist()}")

        for port in (5, 6):
            if f"bus{port}" not in n.links:
                # new port: empty bus and neutral efficiency for all other links
                n.links[f"bus{port}"] = ""
                n.links[f"efficiency{port}"] = 1.0
                continue
            buses = n.links.loc[link_index, f"bus{port}"]
            occupied = buses.ne("") & buses.notna() & ~buses.map(n.buses.carrier).isin(
                ["water withdrawal", "water consumption"])
            if occupied.any():
                raise ValueError(f"Cannot overwrite occupied bus{port} for water tracking: {buses[occupied].index.tolist()}")

        # per-MWh_output -> per-MWh_input conversion factor
        eff1 = pd.to_numeric(
            n.links.loc[link_index, "efficiency1"]
            if "efficiency1" in n.links.columns
            else n.links.loc[link_index, "efficiency"],
            errors="coerce",
        )
        if basis == "captured_co2":
            scale = pd.Series(np.nan, index=link_index)
            for asset in link_index:
                for k in range(2, 10):
                    bus = n.links.at[asset, f"bus{k}"] if f"bus{k}" in n.links else ""
                    if bus in n.buses.index and n.buses.at[bus, "carrier"] == "co2 stored":
                        scale.at[asset] = n.links.at[asset, f"efficiency{k}"]
                        break
        else:
            scale = eff1
        if not np.isfinite(scale).all() or not scale.gt(0).all():
            raise ValueError(f"Water: invalid {basis} conversion for {link_index.tolist()}")

        # target water buses (node-level, or the EU aggregate for EU-located links)
        wd_bus = loc + " water"
        cs_bus = loc + " water consumption"

        # withdrawal -> bus5
        n.links.loc[link_index, "bus5"] = wd_bus
        n.links.loc[link_index, "efficiency5"] = -withdrawal_intensity * scale

        # consumption -> bus6
        n.links.loc[link_index, "bus6"] = cs_bus
        n.links.loc[link_index, "efficiency6"] = -consumption_intensity * scale

    # ---- electricity / hydrogen / DAC output-based technologies -------------
    withdrawal_map = water_cfg.get("withdrawal", {})
    consumption_map = water_cfg.get("consumption", {})

    for tech in set(withdrawal_map) | set(consumption_map):
        w_int = withdrawal_map.get(tech, 0.0)
        c_int = consumption_map.get(tech, 0.0)
        if w_int == 0 and c_int == 0:
            continue
        link_index = n.links.index[n.links.carrier == tech]
        if link_index.empty:
            logger.warning(
                "Water: no links with carrier '%s' found; skipping.", tech
            )
            continue
        attach(link_index, w_int, c_int, basis="captured_co2" if tech == "DAC" else "output")

    # ---- fuel-input-based technologies --------------------------------------
    fuel_cfg = water_cfg.get("fuel_input_based", {})
    fuel_withdrawal = fuel_cfg.get("withdrawal", {})
    fuel_consumption = fuel_cfg.get("consumption", {})

    for tech in set(fuel_withdrawal) | set(fuel_consumption):
        w_int = fuel_withdrawal.get(tech, 0.0)
        c_int = fuel_consumption.get(tech, 0.0)
        if w_int == 0 and c_int == 0:
            continue
        link_index = n.links.index[n.links.carrier == tech]
        if link_index.empty:
            logger.warning(
                "Water: no links with carrier '%s' found; skipping.", tech
            )
            continue
        attach(link_index, w_int, c_int)

    # ---- carbon-capture water (per tonne of CO2 captured) --------------------
    # Carbon capture is a separable add-on that PyPSA-Eur models as dedicated
    # "<technology> CC" Links (plus inherent-capture designs such as Allam cycle
    # and the DAC unit itself). Instead of an explicit per-technology water
    # coefficient, the capture plant's demand is charged per tonne of CO2
    # actually captured, so it automatically:
    #   * is only paid when the model CHOOSES to capture (every CC technology
    #     has a venting counterpart to compete with), and
    #   * scales correctly across the whole CC fleet and with capture rates.
    # The CO2 mass flow sits on a Link port whose INDEX varies per technology
    # (2, 3 or 4), so we locate it by bus carrier and use the sign convention
    # p_port = -efficiency_port * p0 for an outgoing port: capture rate
    # [t/h] = efficiency_port * p_link.
    cc_cfg = water_cfg.get("carbon_capture", {})
    if cc_cfg.get("enable", False):
        excluded = set(cc_cfg.get("exclude_carriers", []))
        by_carrier = cc_cfg.get("by_carrier", {}) or {}
        cand = n.links.index.difference(
            n.links.index[n.links.carrier.isin(excluded)]
        )
        capture_eff = pd.Series(np.nan, index=cand, dtype=float)
        for name in cand:
            l = n.links.loc[name]
            for k in range(2, 10):
                b = l.get(f"bus{k}", None)
                if b is None or (isinstance(b, float) and np.isnan(b)) or b == "":
                    continue
                if (
                    b in n.buses.index
                    and n.buses.loc[b, "carrier"] == "co2 stored"
                    and float(l.get(f"efficiency{k}", np.nan)) > 0
                ):
                    capture_eff[name] = float(l[f"efficiency{k}"])
                    break

        def _capture_intensity(quantity):
            base = float(
                cc_cfg.get("intensity", {}).get(quantity, 0.0)
            )
            out = pd.Series(np.nan, index=capture_eff.index, dtype=float)
            for name in capture_eff.index:
                if not np.isfinite(capture_eff[name]):
                    continue
                carrier = n.links.at[name, "carrier"]
                override = (by_carrier.get(carrier) or {}).get(quantity)
                out[name] = float(override) if override is not None else base
            return out

        n.links["water_capture_withdrawal_intensity"] = _capture_intensity(
            "withdrawal"
        )
        n.links["water_capture_consumption_intensity"] = _capture_intensity(
            "consumption"
        )
        n.links["water_capture_co2stored_efficiency"] = capture_eff
        n_cc = int(np.isfinite(capture_eff).sum())
        logger.info(
            "Water: carbon-capture water enabled per tonne of CO2 captured "
            "(conservation %.3f, withdrawal %.3f m3/tCO2) for %d links across "
            "%d carriers%s.",
            float(cc_cfg.get("intensity", {}).get("consumption", 0.0)),
            float(cc_cfg.get("intensity", {}).get("withdrawal", 0.0)),
            n_cc,
            n.links.loc[capture_eff.dropna().index, "carrier"].nunique(),
            f", excluding {sorted(excluded)}" if excluded else "",
        )

    # ---- Solar-PV operational water -----------------------------------------
    # PV is a single-bus Generator in PyPSA and cannot carry a water port, so
    # its demand is added to the monthly node constraint directly in
    # `custom_extra_functionality`, driven by these settings.
    #
    # The intensity is `base_intensity` (literature operations median,
    # m3/MWh_el) times a unitless per-country factor capturing how much more
    # (or less) often panels are washed. Once-off construction and dismantling
    # water can optionally be amortised in via `lifetime`.
    pv_cfg = water_cfg.get("pv_cleaning", {})
    if pv_cfg.get("enable", False):
        n.generators["water_cleaning_withdrawal_intensity"] = np.nan
        n.generators["water_cleaning_consumption_intensity"] = np.nan
        pv_carriers = pv_cfg.get(
            "carriers", ["solar", "solar-hsat", "solar rooftop"]
        )
        base_int = float(pv_cfg.get("base_intensity", 0.0326))
        base_consumption = float(pv_cfg.get("base_consumption_intensity", base_int))
        factors = pv_cfg.get("country_factor", {}) or {}
        default_factor = float(factors.get("default", 1.0))
        wd_share = float(pv_cfg.get("withdraw_share", 1.0))
        cs_share = float(pv_cfg.get("consumption_share", 1.0))
        # optional one-off (construction + dismantling), amortised over lifetime
        one_off = 0.0
        one_off_consumption = 0.0
        if pv_cfg.get("include_construction_dismantling", False):
            lifetime = float(pv_cfg.get("lifetime", 30))
            one_off = float(
                pv_cfg.get("construction_intensity", 0.0178)
            ) + float(pv_cfg.get("dismantling_intensity", 0.0010))
            one_off /= lifetime
            one_off_consumption = (float(pv_cfg.get("construction_consumption_intensity", pv_cfg.get("construction_intensity", .0178)))
                                  + float(pv_cfg.get("dismantling_consumption_intensity", pv_cfg.get("dismantling_intensity", .0010)))) / lifetime
        n_pv = 0
        for carrier in pv_carriers:
            gi = n.generators.index[n.generators.carrier == carrier]
            if gi.empty:
                continue
            # country-specific factor via the node name prefix (e.g. 'ES0 0')
            countries = n.generators.loc[gi, "bus"].map(n.buses.location).str[:2]
            inten = (
                countries.map(lambda c: base_int * float(factors.get(c, default_factor)))
                .astype(float)
                .values
                + one_off
            )
            n.generators.loc[gi, "water_cleaning_withdrawal_intensity"] = (
                inten * wd_share
            )
            n.generators.loc[gi, "water_cleaning_consumption_intensity"] = (
                (countries.map(lambda c: base_consumption * float(factors.get(c, default_factor))).to_numpy()
                 + one_off_consumption) * cs_share
            )
            n_pv += len(gi)
        logger.info(
            "Water: PV operational water enabled for %d generators "
            "(base %.4f m3/MWh_el x country factor, %d overrides; shares "
            "wd=%.2f cs=%.2f%s).",
            n_pv,
            base_int,
            sum(1 for k in factors if k != "default"),
            wd_share,
            cs_share,
            f"; +{one_off:.5f} m3/MWh amortised construction/dismantling"
            if one_off
            else "",
        )

    # ---- existing (fixed-capacity) thermal plants ---------------------------
    # PyPSA-Eur keeps the existing nuclear fleet as non-extendable single-bus
    # Generators (e.g. 'CZ0 0 nuclear'), NOT as Links, so they cannot carry a
    # water port and would otherwise sit OUTSIDE the monthly availability cap --
    # their water use would be reported by the summary but never constrained,
    # which understates scarcity (in this configuration the nuclear fleet alone
    # is ~0.4 km^3/yr of consumption).
    #
    # PyPSA Generator `p` is already electrical output [MW_el], which matches
    # the per-MWh_el basis of `existing_generators`, so the intensity is used
    # unchanged. The column is then added to the constraint LHS in
    # custom_extra_functionality, exactly like the PV-cleaning term.
    existing_cfg = water_cfg.get("existing_generators", {}) or {}
    n.generators["water_existing_withdrawal_intensity"] = np.nan
    n.generators["water_existing_consumption_intensity"] = np.nan
    n_existing = 0
    for carrier, inten in existing_cfg.items():
        gi = n.generators.index[n.generators.carrier == carrier]
        if gi.empty:
            logger.warning(
                "Water: no existing generators with carrier '%s'; their water "
                "use will NOT be constrained.",
                carrier,
            )
            continue
        n.generators.loc[gi, "water_existing_withdrawal_intensity"] = float(
            inten.get("withdrawal", 0.0)
        )
        n.generators.loc[gi, "water_existing_consumption_intensity"] = float(
            inten.get("consumption", 0.0)
        )
        n_existing += len(gi)
    if n_existing:
        logger.info(
            "Water: existing-generator water enabled for %d fixed generators "
            "(%s) -- included in the monthly availability cap.",
            n_existing,
            ", ".join(f"{c} ({int((n.generators.carrier == c).sum())})"
                      for c in existing_cfg),
        )


def account_existing_water_use(
    n: pypsa.Network,
    options: dict,
    generators_t_p=None,
):
    """
    Post-solve accounting of water use by existing (fixed) thermal plants.

    New-build technologies are modelled as Links carrying water ports (bus5 =
    withdrawal, bus6 = consumption) and therefore already enter the per-node
    water balance inside the optimisation. Existing fixed-capacity plants are,
    however, single-bus Generators and cannot carry a water port, so their
    water use must be added *after* the solve using the metered generation.

    This helper returns a DataFrame indexed by node with total withdrawal and
    consumption (m^3) attributable to the existing generators listed in
    ``sector: water: existing_generators``.

    Parameters
    ----------
    n : pypsa.Network
        Solved network (must contain ``generators_t.p`` with the optimal
        dispatch, or ``generators.p_nom_opt`` if only capacities are wanted).
    options : dict
        Sector options; must contain ``water: existing_generators`` mapping
        carrier -> {withdrawal, consumption} intensities in m^3/MWh.
    generators_t_p : pd.DataFrame, optional
        Hourly dispatch (snapshots x generators). If None, uses
        ``n.generators_t.p``.

    Returns
    -------
    pd.DataFrame
        Node-indexed frame with columns ``withdrawal`` and ``consumption``
        (m^3) from existing plants.
    """
    water_cfg = options.get("water", {})
    existing = water_cfg.get("existing_generators", {})
    if not existing:
        return pd.DataFrame(
            columns=["withdrawal", "consumption"], dtype=float
        )

    # hourly metered generation of existing generators
    p = generators_t_p if generators_t_p is not None else n.generators_t.p

    rows = []
    for carrier, inten in existing.items():
        gen_i = n.generators.index[n.generators.carrier == carrier]
        if gen_i.empty:
            continue
        bus = n.generators.loc[gen_i, "bus"]
        loc = bus.map(n.buses.location)
        for name in gen_i:
            node = loc[name]
            gen_h = p[name].sum() if name in p.columns else 0.0
            rows.append(
                {
                    "node": node,
                    "carrier": carrier,
                    "withdrawal": gen_h * inten.get("withdrawal", 0.0),
                    "consumption": gen_h * inten.get("consumption", 0.0),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=["withdrawal", "consumption"], dtype=float
        )
    df = pd.DataFrame(rows)
    return df.groupby("node")[["withdrawal", "consumption"]].sum()
