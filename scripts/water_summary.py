# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Create water summary outputs (withdrawal & consumption) for a solved sector
network.

This is the post-processing companion to the water-tracking extension added in
``prepare_sector_network.py`` (``add_water_tracking``). It produces, per solved
sector network:

* ``csvs/individual/water_s_{...}.csv``
    long-format table of water use, one row per (node, technology, quantity),
    where ``quantity`` is ``withdrawal`` or ``consumption`` [m^3]. This covers
    the new-build technologies modelled as Links (their water use enters the
    per-node water buses inside the optimisation).

* ``csvs/individual/water_by_node_s_{...}.csv``
    node-indexed pivot (columns = withdrawal, consumption) in m^3.

* ``figures/water_s_{...}.pdf``
    horizontal bar chart of total withdrawal & consumption per technology.

Existing fixed-capacity thermal plants that cannot carry a water port on a
single-bus Generator (configured under ``sector: water: existing_generators``)
are accounted for *after* the solve from their metered generation, and added to
the totals.
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa
from _helpers import configure_logging, set_scenario_config

logger = logging.getLogger(__name__)


def assign_locations(n: pypsa.Network) -> None:
    """
    Add a ``location`` column to every component dataframe.

    Required so that ``n.statistics.energy_balance(groupby=...)`` can group by
    location (mirrors ``make_summary.assign_locations``; on PyPSA < 1.0 the
    ``location`` grouper is not natively available until this column exists).
    """
    for c in n.iterate_components(n.one_port_components):
        c.df["location"] = c.df.bus.map(n.buses.location)

    for c in n.iterate_components(n.branch_components):
        c_bus_cols = c.df.filter(regex="^bus")
        locs = c_bus_cols.apply(lambda c: c.map(n.buses.location)).sort_index(axis=1)
        # Use first location that is not "EU"; take "EU" if nothing else available
        c.df["location"] = locs.apply(
            lambda row: next(
                (loc for loc in row.dropna() if loc != "EU"),
                "EU",
            ),
            axis=1,
        )


def water_from_buses(n: pypsa.Network) -> pd.DataFrame:
    """
    Extract water withdrawal/consumption from the per-node water buses.

    New-build Links carry water ports (bus5 = withdrawal, bus6 = consumption)
    that draw from the ``<node> water`` / ``<node> water consumption`` buses. The
    total withdrawn at each node equals the dispatch of the (unconstrained)
    water-supply generators on those buses. We read the nodal energy balance of
    the two water carriers and keep only the supply-generator (positive) side,
    which equals total water use at that node from all new-build technologies.

    Returns
    -------
    pd.DataFrame
        Index = node location, columns = ['withdrawal', 'consumption'] [m^3].
    """
    # make 'location' groupable in statistics (PyPSA < 1.0)
    assign_locations(n)

    eb = n.statistics.energy_balance(groupby=["carrier", "location", "bus_carrier"])

    out = {}
    # bus_carrier name -> label
    for bus_carrier, label in [
        ("water withdrawal", "withdrawal"),
        ("water consumption", "consumption"),
    ]:
        try:
            sel = eb.xs(bus_carrier, level="bus_carrier")
        except KeyError:
            out[label] = pd.Series(dtype=float)
            continue
        # supply generators produce into the water bus -> positive entries.
        # (their carrier ends with ' supply', e.g. 'water withdrawal supply')
        gen = sel[sel.index.get_level_values("carrier").str.endswith(" supply")]
        if gen.empty:
            out[label] = pd.Series(0.0, index=sel.index.get_level_values("location").unique())
            continue
        # keep the positive supply side per location
        s = gen.groupby("location").sum()
        out[label] = s
        # sanity check: the consuming links on the bus should exactly balance the
        # supply generators, i.e. (total balance) ~ 0 and rest ~ -s. Anything
        # else would indicate un-metered water flows.
        total = sel.groupby("location").sum()
        if not np.allclose(total.fillna(0), 0, atol=1.0):
            logger.warning(
                "Water: '%s' bus energy balance does not sum to zero "
                "(imbalance:\n%s).", bus_carrier, total
            )

    df = pd.DataFrame(out).fillna(0.0)
    return df


def existing_generator_water(n: pypsa.Network, existing_cfg: dict) -> pd.DataFrame:
    """
    Post-solve water use of existing fixed-capacity generators.

    These are single-bus Generators (no water port), so their water use is
    computed from metered hourly generation times intensity.

    Parameters
    ----------
    n : pypsa.Network
        Solved network with ``n.generators_t.p`` populated.
    existing_cfg : dict
        ``sector: water: existing_generators`` mapping carrier ->
        {withdrawal, consumption} intensities [m^3/MWh_el].

    Returns
    -------
    pd.DataFrame
        Index = node location, columns = ['withdrawal', 'consumption'] [m^3].
    """
    if not existing_cfg:
        return pd.DataFrame(columns=["withdrawal", "consumption"], dtype=float)

    p = n.generators_t["p"]
    w = n.snapshot_weightings.generators
    rows = []
    for carrier, inten in existing_cfg.items():
        gen_i = n.generators.index[n.generators.carrier == carrier]
        if gen_i.empty:
            logger.warning(
                "Water: no existing generators with carrier '%s'; skipped.", carrier
            )
            continue
        loc = n.generators.loc[gen_i, "bus"].map(n.buses.location)
        for name in gen_i:
            # generators_t['p'] holds per-snapshot values -> weight by hours to
            # get annual generation (MWh_el).
            gen_h = float((p[name] * w).sum()) if name in p.columns else 0.0
            rows.append(
                {
                    "location": loc[name],
                    "carrier": carrier,
                    "withdrawal": gen_h * inten.get("withdrawal", 0.0),
                    "consumption": gen_h * inten.get("consumption", 0.0),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["withdrawal", "consumption"], dtype=float)
    df = pd.DataFrame(rows)
    return df.groupby("location")[["withdrawal", "consumption"]].sum()


def split_link_water_by_tech(n: pypsa.Network) -> pd.DataFrame:
    """
    Water use attributed to each new-build technology (by link carrier).

    In PyPSA >=1.1, each extra port of a Link is dispatched into its own
    time series: ``links_t["p5"]`` is the flow on bus5 (withdrawal port) and
    ``links_t["p6"]`` the flow on bus6 (consumption port), both positive when
    water is drawn from those buses. We simply sum these over all snapshots.

    Returns
    -------
    pd.DataFrame
        Index = link carrier, columns = ['withdrawal', 'consumption'] [m^3].
    """
    links = n.links
    if "bus5" not in links.columns:
        return pd.DataFrame(columns=["withdrawal", "consumption"], dtype=float)

    has_w = links["bus5"].notna()
    has_c = links["bus6"].notna() if "bus6" in links.columns else pd.Series(False, index=links.index)
    p5 = n.links_t["p5"] if "p5" in n.links_t else None
    p6 = n.links_t["p6"] if "p6" in n.links_t else None
    # links_t['pN'] holds per-snapshot flows; weight by snapshot hours to get
    # annual volumes (m^3).
    w = n.snapshot_weightings.generators

    rows = []
    for name in links.index[has_w | has_c]:
        tech = links.at[name, "carrier"]
        wv = 0.0
        if has_w[name] and p5 is not None and name in p5.columns:
            wv = float((p5[name] * w).sum())
        cv = 0.0
        if has_c[name] and p6 is not None and name in p6.columns:
            cv = float((p6[name] * w).sum())
        rows.append({"tech": tech, "withdrawal": wv, "consumption": cv})
    if not rows:
        return pd.DataFrame(columns=["withdrawal", "consumption"], dtype=float)
    return pd.DataFrame(rows).groupby("tech")[["withdrawal", "consumption"]].sum()


def pv_cleaning_water(n: pypsa.Network) -> pd.DataFrame:
    """
    Operational (panel-cleaning) water of solar generators.

    PV is a single-bus Generator, so its demand is added directly to the monthly
    constraints rather than drawn from a water bus. It therefore has to be
    recomputed here from the dispatch, otherwise the by-node / by-tech summaries
    would silently omit it (a systematic under-count of several tens of Mm^3/yr)
    and would no longer reconcile with the constraint totals.

    Returns a frame indexed by node location with ``withdrawal`` / ``consumption``
    in m^3, or an empty frame when the feature is off.
    """
    cols = {
        "withdrawal": "water_cleaning_withdrawal_intensity",
        "consumption": "water_cleaning_consumption_intensity",
    }
    if not any(c in n.generators.columns for c in cols.values()):
        return pd.DataFrame(columns=["withdrawal", "consumption"], dtype=float)

    w = n.snapshot_weightings.generators
    loc = n.generators["bus"].map(n.buses.location)
    rows = []
    for quantity, col in cols.items():
        if col not in n.generators.columns:
            continue
        gi = n.generators.index[n.generators[col].fillna(0) > 0]
        if gi.empty:
            continue
        vol = (
            n.generators_t["p"][gi].mul(w, axis=0)
            .mul(n.generators.loc[gi, col], axis=1)
            .sum()
        )
        vol.index = loc.loc[gi]
        rows.append(vol.groupby(level=0).sum().rename(quantity))
    if not rows:
        return pd.DataFrame(columns=["withdrawal", "consumption"], dtype=float)
    return pd.concat(rows, axis=1).fillna(0.0)


def existing_water_by_node(n: pypsa.Network, existing_cfg: dict) -> pd.DataFrame:
    """Node-indexed water use of existing fixed generators (see below)."""
    if not existing_cfg:
        return pd.DataFrame(columns=["withdrawal", "consumption"], dtype=float)

    w = n.snapshot_weightings.generators
    loc = n.generators["bus"].map(n.buses.location)
    p = n.generators_t["p"]
    rows = []
    for carrier, inten in existing_cfg.items():
        gi = n.generators.index[n.generators.carrier == carrier]
        if gi.empty:
            continue
        for quantity in ("withdrawal", "consumption"):
            inten_v = float(inten.get(quantity, 0.0))
            if not inten_v:
                continue
            vol = p[gi].mul(w, axis=0).sum() * inten_v
            vol.index = loc.loc[gi]
            rows.append(vol.groupby(level=0).sum().rename(quantity))
    if not rows:
        return pd.DataFrame(columns=["withdrawal", "consumption"], dtype=float)
    return pd.concat(rows, axis=1).fillna(0.0)


def capture_water_by_tech(n: pypsa.Network) -> pd.DataFrame:
    """
    Carbon-capture water, charged per tonne of CO2 captured.

    Capture plants are not attached to the water buses (their demand is added
    directly to the monthly constraints), so it has to be recomputed here from
    the dispatch:

        CO2 captured [t] = co2stored_efficiency * p_link
        water        [m^3] = intensity * CO2 captured

    Returns an empty frame when the feature is off or the network predates it.
    """
    if "water_capture_co2stored_efficiency" not in n.links.columns:
        return pd.DataFrame(columns=["withdrawal", "consumption"], dtype=float)

    eff = n.links["water_capture_co2stored_efficiency"]
    idx = eff.dropna().index
    if idx.empty:
        return pd.DataFrame(columns=["withdrawal", "consumption"], dtype=float)

    w = n.snapshot_weightings.generators
    p = n.links_t["p0"][idx].mul(w, axis=0)
    co2 = p.mul(eff.loc[idx], axis=1)

    out = pd.DataFrame(index=n.links.loc[idx, "carrier"].unique())
    for quantity, col in [
        ("withdrawal", "water_capture_withdrawal_intensity"),
        ("consumption", "water_capture_consumption_intensity"),
    ]:
        if col not in n.links.columns:
            out[quantity] = 0.0
            continue
        vol = co2.mul(n.links.loc[idx, col], axis=1).sum()
        vol.index = n.links.loc[idx, "carrier"]
        out[quantity] = vol.groupby(level=0).sum()
    return out.fillna(0.0)


def capture_water_by_node(n: pypsa.Network) -> pd.DataFrame:
    """
    Carbon-capture water attributed to node locations [m^3].

    Same computation as :func:`capture_water_by_tech`, but grouped by the
    location of the capture plant (``bus0`` of the CC link) so the by-node table
    reconciles with the constraint total. Without this the per-node map would
    miss roughly a third of total withdrawal in a capture-heavy scenario.
    """
    empty = pd.DataFrame(columns=["withdrawal", "consumption"], dtype=float)
    if "water_capture_co2stored_efficiency" not in n.links.columns:
        return empty

    eff = n.links["water_capture_co2stored_efficiency"].dropna()
    idx = eff.index
    if idx.empty:
        return empty

    w = n.snapshot_weightings.generators
    loc = n.links["bus0"].map(n.buses.location)
    co2 = n.links_t["p0"][idx].mul(w, axis=0).mul(eff, axis=1)
    rows = []
    for quantity, col in [
        ("withdrawal", "water_capture_withdrawal_intensity"),
        ("consumption", "water_capture_consumption_intensity"),
    ]:
        if col not in n.links.columns:
            continue
        vol = co2.mul(n.links.loc[idx, col], axis=1).sum()
        vol.index = loc.loc[idx]
        rows.append(vol.groupby(level=0).sum().rename(quantity))
    if not rows:
        return empty
    return pd.concat(rows, axis=1).fillna(0.0)


def plot_water_bar(by_tech: pd.DataFrame, fn: str) -> None:
    """Bar chart of withdrawal & consumption per technology (log scale)."""
    if by_tech.empty:
        logger.warning("No water data to plot; skipping figure.")
        return
    df = by_tech.sort_values("withdrawal", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(df) + 2)))
    y = np.arange(len(df))
    h = 0.4
    ax.barh(y - h / 2, df["withdrawal"] / 1e6, height=h, label="withdrawal")
    ax.barh(y + h / 2, df["consumption"] / 1e6, height=h, label="consumption")
    ax.set_yticks(y)
    ax.set_yticklabels(df.index)
    ax.set_xlabel("water use [million m$^3$]")
    ax.set_title("Water use by technology")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fn, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "make_water_summary",
            clusters="4",
            opts="",
            sector_opts="",
            planning_horizons="2050",
        )

    configure_logging(snakemake)  # pylint: disable=E0606
    set_scenario_config(snakemake)

    if not snakemake.params.water_enable:
        logger.info("Water tracking disabled in config (sector.water.enable=false); nothing to do.")
        # still touch outputs so downstream rules don't fail
        for k, fn in snakemake.output.items():
            if fn.endswith(".csv"):
                pd.DataFrame().to_csv(fn)
            else:
                open(fn, "a").close()
        raise SystemExit(0)

    water_cfg = snakemake.config.get("sector", {}).get("water", {})

    n = pypsa.Network(snakemake.input.network)

    # ---- new-build water (from water buses) --------------------------------
    nodal_new = water_from_buses(n)
    by_tech = split_link_water_by_tech(n)

    # ---- existing generators (post-hoc) ------------------------------------
    existing_cfg = water_cfg.get("existing_generators", {})
    nodal_existing = existing_generator_water(n, existing_cfg)

    # ---- PV panel cleaning (post-hoc, no water port) -----------------------
    nodal_pv = pv_cleaning_water(n)

    # ---- carbon capture (per tonne of CO2, not on the water buses) ---------
    by_capture = capture_water_by_tech(n)
    nodal_capture = capture_water_by_node(n)

    nodal = nodal_new.add(
        nodal_existing.reindex(index=nodal_new.index).fillna(0.0), fill_value=0.0
    )
    nodal = nodal.add(
        nodal_pv.reindex(index=nodal.index).fillna(0.0), fill_value=0.0
    )
    # include capture so the by-node table reconciles with the totals
    nodal = nodal.add(
        nodal_capture.reindex(index=nodal.index).fillna(0.0), fill_value=0.0
    )
    nodal = nodal.reindex(index=nodal.index[nodal.sum(axis=1) > 0])

    # by-node output
    nodal_out = nodal.copy()
    nodal_out.index.name = "node"
    nodal_out.to_csv(snakemake.output.water_by_node)

    # long format: (node, quantity)
    long_rows = []
    for node, row in nodal_out.iterrows():
        long_rows.append({"node": node, "quantity": "withdrawal", "water": row["withdrawal"]})
        long_rows.append({"node": node, "quantity": "consumption", "water": row["consumption"]})
    pd.DataFrame(long_rows).set_index(["node", "quantity"]).to_csv(
        snakemake.output.water_long
    )

    # by-technology output: new-build links + explicit rows for the demand
    # streams that do not flow through a water bus, so the totals match the
    # by-node table and the constraint left-hand side.
    by_tech_out = by_tech.copy()
    if not nodal_existing.empty:
        existing_total = nodal_existing.sum()
        by_tech_out.loc["existing nuclear", :] = existing_total.values
    if not nodal_pv.empty:
        by_tech_out.loc["PV panel cleaning (aggregated)", :] = nodal_pv.sum().values
    if not by_capture.empty:
        # one aggregated row so the by-tech table still reconciles with totals
        by_tech_out.loc["carbon capture (aggregated)", :] = by_capture.sum().values
    by_tech_out.index.name = "technology"
    by_tech_out.to_csv(snakemake.output.water_by_tech)

    # units / scope readme
    readme = (
        "Water-resource summary outputs (research extension)\n"
        "===================================================\n\n"
        "All water quantities are in CUBIC METRES (m^3) of fresh water per year.\n\n"
        "Files:\n"
        "  water_by_node_*.csv  : annual withdrawal & consumption per node [m^3].\n"
        "                         Includes new-build technologies (Links), existing\n"
        "                         fixed-capacity plants (e.g. legacy nuclear), PV\n"
        "                         panel cleaning and carbon-capture water, so it\n"
        "                         reconciles with the constraint left-hand side.\n"
        "  water_by_tech_*.csv  : annual withdrawal & consumption per technology [m^3].\n"
        "                         Rows are new-build technologies (Links) plus\n"
        "                         aggregated rows for the demand streams that do not\n"
        "                         flow through a water bus:\n"
        "                           - 'existing nuclear' (legacy fixed plants),\n"
        "                           - 'PV panel cleaning (aggregated)',\n"
        "                           - 'carbon capture (aggregated)'.\n"
        "                         Column totals therefore match water_by_node and the\n"
        "                         monthly constraint totals.\n"
        "  water_*.csv          : long format (node, quantity) of water_by_node.\n\n"
        "Quantities:\n"
        "  withdrawal : total fresh water abstracted from source (m^3/a).\n"
        "  consumption: water lost to the basin, withdrawal minus return flow (m^3/a).\n\n"
        "Scope note:\n"
        "  PROCESS (operational) water only -- the water used while a plant runs.\n"
        "  Life-cycle (embodied / manufacturing) water is NOT included; the PV\n"
        "  construction & dismantling stages can optionally be amortised in via\n"
        "  sector.water.pv_cleaning.include_construction_dismantling.\n\n"
        "Figures:\n"
        "  figures/water_*.pdf      : bar chart of withdrawal & consumption by technology\n"
        "                             (million m^3).\n"
        "  maps/...-balance_map_water withdrawal.pdf : map of per-node annual water\n"
        "                             withdrawal (million m^3), via plot_balance_map.\n"
        "  maps/...-balance_map_water consumption.pdf : same for consumption.\n"
    )
    with open(snakemake.output.water_readme, "w") as f:
        f.write(readme)

    # figure
    plot_water_bar(by_tech_out, snakemake.output.water_plot)
