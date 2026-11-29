# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Extract the monthly water scarcity shadow prices from a solved sector network.

When ``sector.water.availability.shadow_prices`` is enabled, every monthly
per-bus water constraint is registered as a row of ``n.global_constraints``
named ``water_<quantity>_limit_m<month>_<bus>`` (see
``scripts/water/custom_extra_functionality.py`` for why the ``GlobalConstraint-`` prefix
is required). Its ``mu`` holds the dual in EUR/m^3:

* ``mu == 0``  -> the constraint is slack, i.e. water is not scarce at that
  bus in that month (the marginal MWh there is not water-limited).
* ``mu < 0``   -> the cap binds. ``|mu|`` is the marginal cost of the water
  constraint: the system cost would fall by ``|mu|`` EUR for every extra m^3 of
  water made available in that bus and month.

Outputs (one set per solved network):

* ``<prefix>/csvs/individual/water_shadow_prices_<...>.csv`` -- long table with
  columns bus, quantity, month, mu, limit, used, utilisation.
* ``<prefix>/csvs/individual/water_scarcity_summary_<...>.csv`` -- per bus and
  quantity: annual mean marginal water value, the number of binding months, and
  which month is scarcest.
"""

if __package__:
    from ._bootstrap import REPO  # noqa: F401
else:
    from _bootstrap import REPO  # noqa: F401

import logging

import numpy as np
import pandas as pd
import pypsa
from scripts._helpers import configure_logging, set_scenario_config
from scripts.water.tracking import water_config

logger = logging.getLogger(__name__)

GC_PREFIX = "GlobalConstraint-"

# Duals below this magnitude (EUR/m^3) are treated as zero. The barrier solver is
# typically run without crossover (see `solving.solver_options.gurobi-default`),
# which leaves tiny non-zero duals (~1e-10) on otherwise slack constraints. A
# 1e-6 EUR/m^3 threshold is far below any economically meaningful water value but
# comfortably above that numerical noise.
MU_TOL = 1e-6


def binding_mask(df):
    """Require a meaningful dual and an active primal cap, including zero budgets."""
    active = (df["utilisation"] > 1 - 1e-4) | (
        df["limit"].eq(0) & df["used"].abs().le(1e-4)
    )
    return df["mu"].abs().gt(MU_TOL) & active


def parse_water_rows(n: pypsa.Network) -> pd.DataFrame:
    """Turn the ``water_*_limit_m*`` global-constraint rows into a tidy table."""
    rows = []
    for name, row in n.global_constraints.iterrows():
        bare = name[len(GC_PREFIX) :] if name.startswith(GC_PREFIX) else name
        if not bare.startswith("water_") or "_limit_m" not in bare:
            continue
        # water_<quantity>_limit_m<month>_<bus with underscores>
        head, bus = bare.split("_limit_m", 1)
        quantity = head.replace("water_", "", 1)
        month, _, bus = bus.partition("_")
        rows.append(
            {
                "bus": bus.replace("_", " "),
                "quantity": quantity,
                "month": int(month),
                "mu": row.get("mu", np.nan),
                "limit": row.get("constant", np.nan),
                "baseline": row.get("water_baseline", 0.0),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["bus", "quantity", "month", "mu", "limit"])
    return pd.DataFrame(rows).sort_values(["quantity", "bus", "month"])


def _monthly_water_use(n, quantity):
    """
    Recompute monthly water use per bus location [m^3/month].

    This mirrors the left-hand side that ``custom_extra_functionality`` builds,
    which has three parts:

    1. dispatch of the water supply generator (the bookkeeping source that all
       link ports and the PV/capture terms feed through),
    2. PV panel-cleaning water, added directly on the solar generators,
    3. water used by existing fixed-capacity plants (e.g. the nuclear fleet),
       which are single-bus Generators without a water port, and
    4. carbon-capture water, charged per tonne of CO2 captured.

    Parts 2-4 are added symbolically to the constraint and therefore never
    appear as supply-generator dispatch. Ignoring them understates utilisation.
    """
    weights = n.snapshot_weightings.generators
    month = n.snapshots.month

    def by_location(weighted, index, loc):
        """
        Aggregate an ALREADY weight-and-intensity-scaled time series onto its
        bus location and month. `weighted` must not be scaled again here.
        """
        if len(index) == 0:
            return pd.DataFrame(0.0, index=range(1, 13), columns=[])
        ts = weighted[index]
        ts = ts.set_axis(loc.reindex(index).values, axis=1)
        ts = ts.T.groupby(level=0).sum().T
        return pd.DataFrame({m: ts.loc[month == m].sum() for m in range(1, 13)}).T

    gen_loc = n.generators["bus"].map(n.buses.location)
    link_loc = n.links["bus0"].map(n.buses.location)

    # 1) water supply generators (the bookkeeping source)
    gen = n.generators.index[n.generators.carrier == f"water {quantity} supply"]
    gen_weighted = n.generators_t.p.mul(weights, axis=0)
    use = by_location(gen_weighted, gen, gen_loc)

    # 2) PV panel cleaning
    pv_col = f"water_cleaning_{quantity}_intensity"
    if pv_col in n.generators.columns:
        pv = n.generators.index[n.generators[pv_col].fillna(0) > 0]
        if len(pv):
            pv_weighted = gen_weighted.mul(n.generators[pv_col], axis=1)
            use = use.add(by_location(pv_weighted, pv, gen_loc), fill_value=0.0)

    # 3) existing fixed-capacity plants (no water port)
    ex_col = f"water_existing_{quantity}_intensity"
    if ex_col in n.generators.columns:
        ex = n.generators.index[n.generators[ex_col].fillna(0) > 0]
        if len(ex):
            ex_weighted = gen_weighted.mul(n.generators[ex_col], axis=1)
            use = use.add(by_location(ex_weighted, ex, gen_loc), fill_value=0.0)

    # 4) carbon-capture water
    cap_eff_col = "water_capture_co2stored_efficiency"
    cap_col = f"water_capture_{quantity}_intensity"
    if cap_eff_col in n.links.columns and cap_col in n.links.columns:
        eff = n.links[cap_eff_col].dropna()
        links = eff.index
        if len(links):
            link_weighted = (
                (
                    n.links_t.p0.mul(weights, axis=0)
                    .mul(eff, axis=1)
                    .mul(n.links[cap_col], axis=1)
                )
                if links.empty
                else (
                    n.links_t.p0[links]
                    .mul(weights, axis=0)
                    .mul(eff, axis=1)
                    .mul(n.links.loc[links, cap_col], axis=1)
                )
            )
            use = use.add(by_location(link_weighted, links, link_loc), fill_value=0.0)

    return use.fillna(0.0)


def _constraint_exclusions(n):
    """Carriers / existing generators left out of the cap (see custom_extra_functionality)."""
    avail = (water_config(n).get("sector", {}).get("water", {}) or {}).get("availability", {}) or {}
    scope = avail.get("constraint_scope", "all")
    excluded = list(avail.get("constraint_exclude_carriers", []) or [])
    if scope == "emerging":
        excluded += list(avail.get("conventional_carriers", []) or [])
    return tuple(dict.fromkeys(excluded)), scope != "emerging"


def _excluded_water_use(n, quantity, carriers, include_existing):
    """Monthly water [m^3] by location that is tracked but not in the cap's left-hand side."""
    weights = n.snapshot_weightings.generators
    month = n.snapshots.month
    out = pd.DataFrame(0.0, index=range(1, 13), columns=[])
    port = 5 if quantity == "withdrawal" else 6
    bus_col, eff_col = f"bus{port}", f"efficiency{port}"
    if carriers and bus_col in n.links.columns:
        eff = pd.to_numeric(n.links[eff_col], errors="coerce")
        idx = n.links.index[n.links.carrier.isin(carriers) & n.links[bus_col].ne("")
                            & n.links[bus_col].notna() & eff.lt(0)]
        if len(idx):
            w = n.links_t.p0[idx].mul(weights, axis=0).mul(-eff.loc[idx], axis=1)
            w = w.set_axis(n.links.loc[idx, bus_col].map(n.buses.location).values, axis=1)
            w = w.T.groupby(level=0).sum().T
            out = out.add(pd.DataFrame({m: w.loc[month == m].sum() for m in range(1, 13)}).T, fill_value=0.0)
    ex_col = f"water_existing_{quantity}_intensity"
    if not include_existing and ex_col in n.generators.columns:
        ex = n.generators.index[n.generators[ex_col].fillna(0) > 0]
        if len(ex):
            w = n.generators_t.p[ex].mul(weights, axis=0).mul(n.generators.loc[ex, ex_col], axis=1)
            w = w.set_axis(n.generators.loc[ex, "bus"].map(n.buses.location).values, axis=1)
            w = w.T.groupby(level=0).sum().T
            out = out.add(pd.DataFrame({m: w.loc[month == m].sum() for m in range(1, 13)}).T, fill_value=0.0)
    return out.fillna(0.0)


def constraint_water_use(n, quantity, rules_from=None):
    """
    Left-hand side of the monthly cap before the fixed baseline is subtracted.

    ``rules_from`` applies another network's exclusion rules, e.g. to measure an
    uncapped twin on the capped run's constraint basis.
    """
    use = _monthly_water_use(n, quantity)
    carriers, include_existing = _constraint_exclusions(rules_from if rules_from is not None else n)
    if carriers or not include_existing:
        use = use.sub(_excluded_water_use(n, quantity, carriers, include_existing), fill_value=0.0)
    return use


def add_utilisation(n, df, snapshots_month):
    """Attach the modelled use and utilisation ratio, including PV and capture."""
    if df.empty:
        return df
    cache = {q: constraint_water_use(n, q) for q in df["quantity"].unique()}

    used = []
    for _, r in df.iterrows():
        table = cache[r["quantity"]]
        if r["bus"] in table.columns and r["month"] in table.index:
            used.append(float(table.at[r["month"], r["bus"]]))
        else:
            used.append(np.nan)
    df = df.copy()
    df["gross_used"] = used
    df["baseline"] = df.get("baseline", pd.Series(0., index=df.index)).fillna(0.)
    df["used"] = df["gross_used"] - df["baseline"]
    df["effective_total_limit"] = df["limit"] + df["baseline"]
    df["utilisation"] = df["used"] / df["limit"].replace(0, np.nan)
    return df


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "make_water_shadow_prices",
            clusters="39",
            opts="",
            sector_opts="",
            planning_horizons="2050",
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    # Nothing to do when the water extension or the cap is switched off.
    if not (
        snakemake.params.water_enable
        and snakemake.params.availability_enable
        and snakemake.params.shadow_prices_enable
    ):
        logger.info(
            "Water shadow prices disabled "
            "(needs sector.water.enable, availability.enable and "
            "availability.shadow_prices); writing empty outputs."
        )
        pd.DataFrame().to_csv(snakemake.output.shadow_prices, index=False)
        pd.DataFrame().to_csv(snakemake.output.scarcity_summary, index=False)
        raise SystemExit(0)

    n = pypsa.Network(snakemake.input.network)
    df = parse_water_rows(n)

    if df.empty:
        logger.warning(
            "No water shadow-price rows found. Enable "
            "sector.water.availability.shadow_prices and re-solve."
        )
        pd.DataFrame().to_csv(snakemake.output.shadow_prices, index=False)
        pd.DataFrame().to_csv(snakemake.output.scarcity_summary, index=False)
        raise SystemExit(0)

    # Recompute the water actually used, including the PV-cleaning and
    # carbon-capture terms that `custom_extra_functionality` adds to the
    # constraint but that do NOT flow through the water supply generator. Using
    # the supply generator alone understates use on every bus that has PV or
    # capture, and would make genuinely binding rows look slack.
    df = add_utilisation(n, df, np.asarray(n.snapshots.month))

    # zero out numerical noise from the barrier solver (see MU_TOL)
    df["mu"] = df["mu"].where(df["mu"].abs() > MU_TOL, 0.0)

    # A row is binding only if the cap actually restricts use. Recording a
    # non-zero dual is necessary but not sufficient: the barrier solver leaves
    # small-but-above-tolerance duals (1e-6..1e-3 EUR/m^3, i.e. sub-micro-cent)
    # on rows whose utilisation is only ~0.5, which are economically slack.
    # Requiring utilisation ~ 1 reproduces the LP complementarity condition.
    df["binding"] = binding_mask(df)

    binding = df[df["binding"]]

    over = df[df["utilisation"] > 1 + 1e-4]
    if len(over):
        logger.warning(
            "Water: %d constraint rows exceed their limit by more than 1e-4 "
            "(max utilisation %.6f). This indicates an infeasible or "
            "inaccurately solved model rather than active scarcity.",
            len(over),
            over["utilisation"].max(),
        )

    logger.info(
        "Water shadow prices: %d bus-month-quantity rows, of which %d are truly "
        "binding (%.1f%%: |mu| > %g EUR/m^3 AND utilisation > %g). Max "
        "marginal water value: %.4f EUR/m^3.",
        len(df),
        len(binding),
        100 * len(binding) / len(df),
        MU_TOL,
        1 - 1e-4,
        df["mu"].abs().max(),
    )

    df.to_csv(snakemake.output.shadow_prices, index=False)

    # per-bus summary
    summ = (
        df.groupby(["bus", "quantity"])
        .agg(
            mean_abs_mu=("mu", lambda s: s.abs().mean()),
            max_abs_mu=("mu", lambda s: s.abs().max()),
            binding_months=("binding", "sum"),
            max_utilisation=("utilisation", "max"),
        )
        .reset_index()
    )
    summ["binding_months"] = summ["binding_months"].astype(int)
    scarcest = (
        binding.sort_values("mu")
        .groupby(["bus", "quantity"])["month"]
        .first()
        .rename("scarcest_month")
    )
    summ = summ.merge(scarcest, on=["bus", "quantity"], how="left").sort_values(
        ["binding_months", "max_abs_mu"], ascending=False
    )
    summ.to_csv(snakemake.output.scarcity_summary, index=False)

    logger.info(
        "Wrote %s and %s.",
        snakemake.output.shadow_prices,
        snakemake.output.scarcity_summary,
    )
