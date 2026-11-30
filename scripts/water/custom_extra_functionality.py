# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Custom extra functionality constraints.

Implements the monthly water-availability constraints for the water-resource
research extension. Two quantities are constrained independently, per water bus
and per calendar month:

* **consumption** -- water lost to the basin (evaporation). Main scarcity driver.
* **withdrawal**  -- water abstracted from the source (environmental-flow and
  licensing limits).

Whichever of the two binds first determines the feasible dispatch.

For every water bus and month we enforce:

    sum_{t in month} p(bus supply gen, t) * weighting(t)          [bus inflow]
  + sum_{t in month} p(pv gen, t) * pv_intensity * weighting(t)   [PV cleaning]
        <= limit(bus, month)

The limits per bus and month (m^3/month) are written onto the water-supply
generators by ``scripts.water.tracking.add_water_tracking`` (columns
``water_consumption_limit_<month>`` / ``water_withdrawal_limit_<month>``).

Snapshots are grouped by their calendar month. Coarse intervals can straddle
month boundaries; formal monthly accounting uses hourly snapshots.

Shadow prices
-------------
When ``availability.shadow_prices: true``, each per-bus constraint name is
prefixed with ``GlobalConstraint-`` and a matching row is registered in
``n.global_constraints``. This is the only mechanism PyPSA offers for persisting
a *scalar* constraint dual to the network: ``pypsa.optimization.assign_duals``
splits the name on ``-``, requires the prefix to be the component name, and then
stores the dual in the matching row of that component's table. The row is
exported with the network, so the water shadow price survives to the solved
``.nc`` and can be read from ``n.global_constraints`` just like ``CO2Limit``.

Sign convention: mirroring PyPSA's ``CO2Limit``, a binding ``<=`` constraint
carries a NEGATIVE ``mu`` (EUR/m^3), i.e. the system cost would *fall* if the cap
were relaxed.
"""

# Loaded by solve_network as a top-level module from this directory, or
# imported as scripts.water.custom_extra_functionality.
if __package__:
    from ._bootstrap import REPO  # noqa: F401
else:
    from _bootstrap import REPO  # noqa: F401

import logging

import numpy as np
import pandas as pd

from scripts.water.water_baseline import attach_water_baseline, baseline_at
from scripts.water.water_intensities import validate_intensity_source

logger = logging.getLogger(__name__)

# Model variables accessed for the non-port water terms.
LINK_P = "Link-p"

# Row type used for the water shadow-price rows. Deliberately NOT one of the
# types PyPSA knows how to build, so `create_model` ignores it; we only use the
# table as a container for the dual values.
GC_TYPE = "water_shadow_price"


def _bare_name(quantity, month, bus):
    """Row name in `n.global_constraints` (must not contain a hyphen)."""
    return f"water_{quantity}_limit_m{month}_{str(bus).replace(' ', '_')}"


def _existing_intensity_col(quantity):
    """Generator column holding the existing-plant intensity for a quantity."""
    return f"water_existing_{quantity}_intensity"


def _register_shadow_price_row(n, bare, quantity, month, bus, limit, baseline=0.0):
    """Create the placeholder row that will receive the dual after the solve."""
    n.global_constraints.loc[bare, "type"] = GC_TYPE
    n.global_constraints.loc[bare, "carrier_attribute"] = f"water_{quantity}"
    n.global_constraints.loc[bare, "sense"] = "<="
    n.global_constraints.loc[bare, "constant"] = float(limit)
    n.global_constraints.loc[bare, "mu"] = np.nan
    n.global_constraints.loc[bare, "water_baseline"] = float(baseline)


def _component_dim(expr):
    """The non-snapshot dimension of a linopy expression ('name' in PyPSA 1.x)."""
    dims = [d for d in expr.dims if d not in ("snapshot", "period", "timestep") and not d.startswith("_")]
    if len(dims) != 1:
        raise ValueError(f"Unexpected dimensions {expr.dims}")
    return dims[0]


def _sum_over(expr, names):
    dim = _component_dim(expr)
    return expr.sel({dim: names}).sum(dim)


def _capture_water(n, month_sns, w_m, intensity_col, loc_of, excluded_carriers=()):
    """
    Water consumed/withdrawn by carbon-capture plants during ``month_sns``.

    Returns a Series indexed by water-bus location (m^3). Uses the *modelled*
    capture rate so the term is paid only when the model chooses to capture:

        capture [t/h] = co2stored_efficiency * p_link
        water   [m^3] = intensity [m^3/t] * capture * weighting

    (p_link > 0 draws from bus0, and for an outgoing port p_k = -eff_k * p_link,
    so the captured mass flow is simply eff_k * p_link.)
    """
    if intensity_col not in n.links.columns:
        return None
    inten = n.links[intensity_col]
    # capture water of carriers excluded from the cap is tracked, not counted
    idx = n.links.index[
        inten.notna()
        & (inten > 0)
        & n.links["water_capture_co2stored_efficiency"].notna()
        & ~n.links.carrier.isin(set(excluded_carriers))
    ]
    if idx.empty:
        return None
    eff = n.links.loc[idx, "water_capture_co2stored_efficiency"]
    p = n.model[LINK_P]
    # per-link water over the month
    per_link = ((p.loc[month_sns, idx] * eff * inten.loc[idx]) * w_m).sum("snapshot")
    # aggregate onto the water bus each capture link belongs to, keeping the
    # terms symbolic (a dict of LinearExpression/float) so numpy never has to
    # coerce them into a numeric array.
    bus_loc = loc_of.reindex(idx)
    out = {}
    for loc in bus_loc.unique():
        names = idx[bus_loc.values == loc]
        out[loc] = _sum_over(per_link, names) if len(names) else 0.0
    return out


def _excluded_link_water(n, month_sns, w_m, port, carriers):
    """
    Water drawn through ``bus{port}`` by Links of the excluded ``carriers``.

    Returns {water bus: expression [m^3]}. Used for constraint_exclude_carriers
    and constraint_scope 'emerging': the water of these technologies stays in the accounting (it flows
    through the water bus and its supply generator) but is removed from the
    left-hand side, because the background withdrawal (CwatM atotww) already
    contains it. PyPSA port flow is -efficiency{port} * p, so the water is
    -efficiency{port} * p * weighting.
    """
    if not carriers or f"bus{port}" not in n.links.columns:
        return {}
    bus_col, eff_col = f"bus{port}", f"efficiency{port}"
    eff = pd.to_numeric(n.links[eff_col], errors="coerce")
    idx = n.links.index[n.links.carrier.isin(carriers) & n.links[bus_col].ne("")
                        & n.links[bus_col].notna() & eff.lt(0)]
    if idx.empty:
        return {}
    p = n.model[LINK_P]
    per_link = ((p.loc[month_sns, idx] * (-eff.loc[idx])) * w_m).sum("snapshot")
    out = {}
    buses = n.links.loc[idx, bus_col]
    for bus in buses.unique():
        names = idx[buses.values == bus]
        out[bus] = _sum_over(per_link, names)
    return out


def _add_monthly_water_constraint(
    n,
    snapshots,
    quantity,
    gen_carrier,
    limit_prefix,
    pv_intensity_col=None,
    capture_intensity_col=None,
    shadow_prices=False,
    excluded_carriers=(),
    include_existing=True,
):
    """
    Add monthly per-bus water constraints for a set of water-supply generators.

    Parameters
    ----------
    n : pypsa.Network
        Network with the linopy model created and custom limit columns set.
    snapshots : pd.DatetimeIndex
        Snapshots to constrain.
    quantity : str
        'consumption' or 'withdrawal' (used for naming/logging).
    gen_carrier : str
        Carrier of the supply generators to constrain.
    limit_prefix : str
        Prefix of the per-month limit columns, e.g. 'water_consumption_limit'.
    pv_intensity_col : str, optional
        Generator column with the PV cleaning intensity for this quantity
        (m^3/MWh_el); PV dispatch is then added to the constraint.
    shadow_prices : bool
        Register ``n.global_constraints`` rows and prefix the constraint names
        so that the duals are stored on the network.
    excluded_carriers : iterable of str
        Link carriers whose water-port flow is removed from the left-hand side
        (constraint_exclude_carriers / scope 'emerging'); they are still tracked.
    include_existing : bool
        Whether the existing fixed-capacity generators (e.g. the nuclear fleet)
        count towards the limit.
    """
    gens = n.generators.index[n.generators.carrier == gen_carrier]
    if gens.empty:
        raise ValueError(f"Water constraint has no supply generators: {gen_carrier}")

    limit_cols = [
        f"{limit_prefix}_{m}"
        for m in range(1, 13)
        if f"{limit_prefix}_{m}" in n.generators.columns
    ]
    required = [f"{limit_prefix}_{m}" for m in pd.DatetimeIndex(snapshots).month.unique()]
    missing = set(required).difference(limit_cols)
    if missing:
        raise ValueError(f"Missing monthly water limits: {sorted(missing)}")
    values = n.generators.loc[gens, required].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Invalid {quantity} limits: every water node/month needs a finite nonnegative budget")

    sns = pd.DatetimeIndex(snapshots)
    weights = n.snapshot_weightings.generators
    p = n.model["Generator-p"]

    # PV cleaning water (m^3/MWh_el) by water-bus location
    pv = pd.Index([])
    if pv_intensity_col and pv_intensity_col in n.generators.columns:
        pv = n.generators.index[n.generators[pv_intensity_col].fillna(0) > 0]

    # Existing fixed-capacity thermal plants (e.g. the nuclear fleet) are
    # single-bus Generators and so cannot carry a water port. Their intensity
    # column is on the same per-MWh_el basis as the Generator variable, so the
    # dispatch enters the constraint directly.
    ex_col = _existing_intensity_col(quantity)
    existing = pd.Index([])
    if include_existing and ex_col and ex_col in n.generators.columns:
        existing = n.generators.index[n.generators[ex_col].fillna(0) > 0]

    loc_of = n.generators["bus"].map(n.buses.location)
    pv_loc = loc_of.loc[pv] if len(pv) else pd.Series(dtype=object)
    ex_loc = loc_of.loc[existing] if len(existing) else pd.Series(dtype=object)
    link_loc = n.links["bus0"].map(n.buses.location)

    n_added = 0
    for m in range(1, 13):
        col = f"{limit_prefix}_{m}"
        if col not in n.generators.columns:
            continue
        limit = n.generators.loc[gens, col]
        active = limit[limit.notna() & (limit >= 0)]
        if active.empty:
            continue

        month_sns = sns[sns.month == m]
        if month_sns.empty:
            continue
        w_m = weights.loc[month_sns]

        # carbon-capture water for this month, by water-bus location
        capture_by_loc = _capture_water(
            n, month_sns, w_m, capture_intensity_col, link_loc, excluded_carriers
        )
        port = 5 if quantity == "withdrawal" else 6
        excluded_by_bus = _excluded_link_water(n, month_sns, w_m, port, set(excluded_carriers))

        for g in active.index:
            bus = loc_of[g]

            # water supplied to this bus over the month [m^3]
            lhs = (p.loc[month_sns, g] * w_m).sum()

            # minus conventional technologies already in the background demand
            water_bus = n.generators.at[g, "bus"]
            if water_bus in excluded_by_bus:
                lhs = lhs - excluded_by_bus[water_bus]

            # plus PV panel-cleaning water consumed at the same location
            if len(pv):
                pv_here = pv[pv_loc.values == bus]
                if len(pv_here):
                    lhs = lhs + (
                        p.loc[month_sns, pv_here]
                        * n.generators.loc[pv_here, pv_intensity_col]
                        * w_m
                    ).sum()

            # plus water used by existing (fixed-capacity) plants at the same
            # location, which have no water port
            if len(existing):
                ex_here = existing[ex_loc.values == bus]
                if len(ex_here):
                    lhs = lhs + (
                        p.loc[month_sns, ex_here]
                        * n.generators.loc[ex_here, ex_col]
                        * w_m
                    ).sum()

            # plus carbon-capture water at the same location
            if capture_by_loc and bus in capture_by_loc:
                lhs = lhs + capture_by_loc[bus]

            bare = _bare_name(quantity, m, bus)
            baseline = baseline_at(n, g, quantity, m)
            if shadow_prices:
                _register_shadow_price_row(n, bare, quantity, m, bus, float(active[g]), baseline)
                cname = f"GlobalConstraint-{bare}"
            else:
                cname = bare

            # Subtract a fixed reference, never an endogenous legacy-plant
            # dispatch term. Legacy redispatch therefore still counts.
            n.model.add_constraints(lhs - baseline <= float(active[g]), name=cname)
        n_added += 1

    logger.info(
        "Water constraint: added monthly %s limits for %d water buses across "
        "%d months%s%s%s%s%s.",
        quantity,
        len(gens),
        n_added,
        f" (incl. PV cleaning on {len(pv)} generators)" if len(pv) else "",
        f" (incl. {len(existing)} existing fixed generators)" if len(existing) else "",
        " (incl. carbon-capture water)" if capture_by_loc else "",
        f" (excl. process water of {len(set(excluded_carriers))} carriers)"
        if excluded_carriers else "",
        " [shadow prices recorded in global_constraints]" if shadow_prices else "",
    )


def custom_extra_functionality(n, snapshots, snakemake):
    """Add the monthly water-availability constraints."""
    water_cfg = n.config.get("sector", {}).get("water", {})
    avail_cfg = water_cfg.get("availability", {})
    if not water_cfg.get("enable", False):
        return

    # refuse stale coefficients if the intensity workbook changed after composing
    validate_intensity_source(n, water_cfg)
    # incremental accounting: the reference built by rule build_water_thermal_reference
    # (or a fixed availability.baseline_file); None for total accounting
    baseline = getattr(snakemake.input, "water_baseline", None) if snakemake else None
    attach_water_baseline(n, avail_cfg, path=baseline, intensity_level=water_cfg.get("sensitivity", {}).get("level", "average"),
                          methodology_version=water_cfg.get("methodology_version"),
                          intensity_sha256=n.meta.get("water_intensity_snapshot", {}).get("source", {}).get("sha256"))
    if not avail_cfg.get("enable", False):
        return

    pv_on = water_cfg.get("pv_cleaning", {}).get("enable", False)
    capture_on = water_cfg.get("carbon_capture", {}).get("enable", False)
    shadow = bool(avail_cfg.get("shadow_prices", False))
    do_consumption = bool(avail_cfg.get("constrain_consumption", True))
    do_withdrawal = bool(avail_cfg.get("constrain_withdrawal", True))

    # 'all': every tracked energy water use counts (v1-v6).
    # 'emerging': the background withdrawal already contains present-day
    # conventional plants (CwatM atotww includes thermal cooling), so only
    # emerging technologies count; conventional ones stay tracked only.
    scope = avail_cfg.get("constraint_scope", "all")
    if scope not in ("all", "emerging"):
        raise ValueError("water.availability.constraint_scope must be 'all' or 'emerging'")
    # constraint_exclude_carriers are tracked but never count towards the cap,
    # whatever the scope (e.g. industrial SMR / Haber-Bosch already contained
    # in the background withdrawal without a reference-year credit).
    excluded = tuple(avail_cfg.get("constraint_exclude_carriers", []) or [])
    if scope == "emerging":
        excluded = excluded + tuple(avail_cfg.get("conventional_carriers", []) or [])
        if not avail_cfg.get("conventional_carriers"):
            raise ValueError("constraint_scope 'emerging' requires availability.conventional_carriers")
    excluded = tuple(dict.fromkeys(excluded))
    unknown = set(excluded).difference(n.links.carrier.unique())
    if unknown:
        logger.info("Water: excluded carriers without links in this network: %s", sorted(unknown))
    include_existing = scope == "all"
    if excluded or not include_existing:
        logger.info("Water: constraint scope %r; excluded from the limit (still tracked): %s%s.", scope,
                    sorted(excluded), " and existing fixed generators" if not include_existing else "")

    # `availability.enable: true` with BOTH quantity switches off is almost
    # certainly a mistake: it prepares the whole availability machinery (24
    # monthly limit columns on the water-bus generators) but adds no constraint
    # at all, so the run silently degrades to tracking-only. That is
    # indistinguishable in the outputs from a genuine "no water limit" run, so
    # it is called out explicitly.
    if not do_consumption and not do_withdrawal:
        logger.warning(
            "Water: availability.enable is TRUE but both constrain_consumption "
            "and constrain_withdrawal are FALSE, so NO water constraint will "
            "be added. The network will only track water use. Set "
            "sector.water.availability.enable = false if that is intentional."
        )
        return

    logger.info(
        "Water: adding monthly constraints for %s.",
        " AND ".join(
            q
            for q, flag in (
                ("consumption", do_consumption),
                ("withdrawal", do_withdrawal),
            )
            if flag
        ),
    )

    if do_consumption:
        _add_monthly_water_constraint(
            n,
            snapshots,
            quantity="consumption",
            gen_carrier="water consumption supply",
            limit_prefix="water_consumption_limit",
            pv_intensity_col="water_cleaning_consumption_intensity" if pv_on else None,
            capture_intensity_col=(
                "water_capture_consumption_intensity" if capture_on else None
            ),
            shadow_prices=shadow,
            excluded_carriers=excluded,
            include_existing=include_existing,
        )

    if do_withdrawal:
        _add_monthly_water_constraint(
            n,
            snapshots,
            quantity="withdrawal",
            gen_carrier="water withdrawal supply",
            limit_prefix="water_withdrawal_limit",
            pv_intensity_col="water_cleaning_withdrawal_intensity" if pv_on else None,
            capture_intensity_col=(
                "water_capture_withdrawal_intensity" if capture_on else None
            ),
            shadow_prices=shadow,
            excluded_carriers=excluded,
            include_existing=include_existing,
        )
