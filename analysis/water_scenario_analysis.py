# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Scenario analysis: what does the water availability constraint actually DO?

Compares two solved sector networks that differ ONLY in whether the monthly
per-node water availability cap is enforced:

* ``capped`` -- water tracked AND capped (the research scenario)
* ``nocap``  -- water tracked but the cap switched off (counterfactual)

Water tracking itself is pure bookkeeping on both sides (the water supply
generators carry the same flat ``supply_cost`` in both runs), so:

* the OBJECTIVE difference isolates the cost of the water constraint,
* the technology-mix differences show how the system reroutes around scarce
  water,
* the per-node difference shows WHERE the constraint bites.

Sectors are defined by BUS CARRIER (energy injected into a sector's bus), which
is unambiguous, rather than by fuzzy technology-name matching. Final demand is
read from the Loads.

Usage
-----
    python scripts/water_scenario_analysis.py \
        capped=results/water_sens/9-yes-nonetwork-0-140-nopolicy-high \
        nocap=results/water_nocap_high/9-yes-nonetwork-0-140-nopolicy-nocap \
        -o results/water_scenario_analysis

Each argument is ``label=run_directory``; the directory may contain
``networks/*.nc`` or be a direct ``.nc`` path. The FIRST label is the reference
towards which ``delta`` is measured.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa

logger = logging.getLogger(__name__)

# Sector definitions by BUS CARRIER (energy injected into these buses).
SECTOR_BUSES = {
    "electricity": ["AC", "low voltage"],
    "heat": ["urban central heat", "urban decentral heat", "rural heat"],
    "hydrogen": ["H2"],
    "liquid fuel": [
        "kerosene for aviation",
        "shipping oil",
        "shipping methanol",
        "fossil oil",
        "oil primary",
        "oil primary 2",
        "HVC for industry",
        "non-sequestered HVC",
        "naphtha for industry",
        "industry methanol",
        "methanol",
        "green oil",
    ],
}

# Final-demand Load carriers belonging to each sector.
SECTOR_DEMAND = {
    "electricity": [
        "electricity",
        "industry electricity",
        "agriculture electricity",
        "land transport EV",
    ],
    "heat": [
        "urban central heat",
        "urban decentral heat",
        "rural heat",
        "agriculture heat",
        "low-temperature heat for industry",
    ],
    "hydrogen": ["H2 for industry", "NH3"],
    "liquid fuel": [
        "kerosene for aviation",
        "shipping oil",
        "shipping methanol",
        "HVC for industry",
        "industry methanol",
        "agriculture machinery oil",
    ],
}

# Bucket rules: (pattern, bucket), evaluated in order, case-insensitive.
BUCKETS = {
    "electricity": [
        ("offwind", "offshore wind"),
        ("onwind", "onshore wind"),
        ("solar", "solar PV"),
        ("ror", "run-of-river"),
        ("hydro", "hydro reservoir"),
        ("nuclear", "nuclear"),
        ("CCGT", "gas CCGT"),
        ("OCGT", "gas OCGT"),
        ("allam", "gas (Allam)"),
        ("coal", "coal"),
        ("lignite", "lignite"),
        ("waste", "waste CHP"),
        ("biomass", "biomass CHP"),
        ("BioSNG", "biomass CHP"),
        ("battery discharger", "battery discharge"),
        ("fuel cell", "H2 re-electrification"),
        ("H2", "H2 re-electrification"),
        ("oil", "oil"),
    ],
    "heat": [
        # Exothermic synthesis steps reject heat INTO the district-heating
        # network, so they legitimately appear as heat supply. They are
        # labelled "(by-product heat)" to distinguish them from genuine heat
        # generators -- otherwise the table looks like fuel conversion leaking
        # into the heat sector.
        ("biomass to liquid", "biomass-to-liquid (by-product heat)"),
        ("biomass-to-liquid", "biomass-to-liquid (by-product heat)"),
        ("electrobiofuels", "biomass-to-liquid (by-product heat)"),
        ("biogas to methanol", "methanol synthesis (by-product heat)"),
        ("biomass-to-methanol", "methanol synthesis (by-product heat)"),
        ("e-biomethanol", "methanol synthesis (by-product heat)"),
        ("methanolisation", "methanol synthesis (by-product heat)"),
        ("methanol steam", "methanol reforming (by-product heat)"),
        ("Fischer-Tropsch", "Fischer-Tropsch (by-product heat)"),
        ("Haber-Bosch", "Haber-Bosch (by-product heat)"),
        ("Electrolysis", "electrolysis (waste heat)"),
        ("bioSNG", "BioSNG (by-product heat)"),
        ("BioSNG", "BioSNG (by-product heat)"),
        ("heat pump", "heat pumps"),
        ("gas boiler", "gas boilers"),
        ("gas CHP", "gas CHP"),
        ("biomass boiler", "biomass boilers"),
        ("biomass CHP", "biomass CHP"),
        ("waste CHP", "waste CHP"),
        ("oil boiler", "oil boilers"),
        ("resistive", "resistive heaters"),
        ("solar thermal", "solar thermal"),
        ("H2 boiler", "H2 boilers"),
        ("hydrogen boiler", "H2 boilers"),
        ("water tanks discharger", "thermal storage (discharge)"),
        ("water pits discharger", "thermal storage (discharge)"),
        ("water tanks charger", "thermal storage (charge)"),
        ("water pits", "thermal storage (charge)"),
        ("gas for", "gas direct use"),
        ("biomass for", "biomass direct use"),
        ("electricity", "electric boilers"),
    ],
    "hydrogen": [
        ("Electrolysis", "electrolysis"),
        ("SMR", "SMR (fossil)"),
        ("bioH2", "biomass gasification"),
        ("methanol steam", "methanol reforming"),
        ("methanol", "methanol reforming"),
        ("biogas", "biogas reforming"),
    ],
    "liquid fuel": [
        ("Fischer-Tropsch", "Fischer-Tropsch"),
        ("methanolisation", "methanol synthesis"),
        ("biomass to liquid", "biomass-to-liquid"),
        ("biomass-to-liquid", "biomass-to-liquid"),
        ("electrobiofuels", "biomass-to-liquid"),
        ("oil refining", "oil refining"),
        ("refining-oil", "oil refining"),
        ("kerosene", "kerosene"),
        ("HVC", "naphtha / HVC"),
        ("naphtha", "naphtha / HVC"),
        ("methanol", "methanol"),
        ("oil", "oil"),
    ],
}


def resolve_network(run):
    """Return the solved ``.nc`` path for a run directory (or the path itself)."""
    p = Path(run)
    if p.is_file() and p.suffix == ".nc":
        return p
    cands = sorted(p.glob("networks/*.nc")) if p.is_dir() else []
    if not cands:
        cands = sorted(p.glob("**/networks/*.nc"))
    if not cands:
        raise FileNotFoundError(f"No solved network (*.nc) found under {run}")
    if len(cands) > 1:
        logger.warning("%s: %d networks found, using %s", run, len(cands), cands[0])
    return cands[0]


def _bucket(carrier, sector):
    """Map a carrier name to a display bucket within a sector."""
    c = str(carrier)
    for pattern, bucket in BUCKETS.get(sector, []):
        if pattern.lower() in c.lower():
            return bucket
    return c  # keep the raw name so nothing is silently merged away


def supply_by_sector(n, sector):
    """Energy injected into a sector's buses, per bucket [MWh/yr]."""
    eb = n.statistics.energy_balance(
        groupby=["carrier", "bus_carrier"], nice_names=False
    )
    buses = SECTOR_BUSES[sector]
    try:
        pos = eb[eb > 0].loc[:, :, buses].groupby(level=["component", "carrier"]).sum()
    except KeyError:
        return pd.Series(dtype=float)

    rows = {}
    for (_, carrier), val in pos.items():
        b = _bucket(carrier, sector)
        rows[b] = rows.get(b, 0.0) + float(val)
    out = pd.Series(rows, dtype=float).sort_values(ascending=False)
    return out[out.abs() > 1e-6]


def demand_by_sector(n):
    """Final energy demand per sector [MWh/yr]."""
    w = n.snapshot_weightings.generators
    served = n.loads_t.p.mul(w, axis=0).sum()
    out = {}
    for sector, carriers in SECTOR_DEMAND.items():
        idx = n.loads.index[n.loads.carrier.isin(carriers)]
        out[sector] = float(served.reindex(idx).fillna(0.0).sum())
    return pd.Series(out, dtype=float)


def _has_port(n, name, k):
    col = f"bus{k}"
    if col not in n.links.columns:
        return False
    v = n.links.at[name, col]
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return False
    return str(v).strip() != ""


def water_by_tech(n, quantity):
    """Water use per technology [m^3/yr] for a quantity."""
    w = n.snapshot_weightings.generators
    out = {}

    port = {"withdrawal": "efficiency5", "consumption": "efficiency6"}[quantity]
    names = [x for x in n.links.index if _has_port(n, x, int(port[-1]))]
    if names:
        vol = (
            n.links_t.p0[names].mul(w, axis=0).mul(n.links.loc[names, port], axis=1).sum()
        )
        vol.index = n.links.loc[names, "carrier"]
        for carrier, v in vol.groupby(level=0).sum().items():
            out[carrier] = out.get(carrier, 0.0) + abs(float(v))

    for col, label in (
        (f"water_cleaning_{quantity}_intensity", "PV panel cleaning"),
        (f"water_existing_{quantity}_intensity", "existing fixed plants"),
    ):
        if col not in n.generators.columns:
            continue
        gi = n.generators.index[n.generators[col].fillna(0) > 0]
        if gi.empty:
            continue
        out[label] = out.get(label, 0.0) + float(
            (
                n.generators_t.p[gi]
                .mul(w, axis=0)
                .mul(n.generators.loc[gi, col], axis=1)
            ).to_numpy().sum()
        )

    if "water_capture_co2stored_efficiency" in n.links.columns:
        eff = n.links["water_capture_co2stored_efficiency"].dropna()
        col = f"water_capture_{quantity}_intensity"
        if len(eff) and col in n.links.columns:
            out["carbon capture"] = out.get("carbon capture", 0.0) + float(
                (
                    n.links_t.p0[eff.index]
                    .mul(w, axis=0)
                    .mul(eff, axis=1)
                    .mul(n.links.loc[eff.index, col], axis=1)
                ).to_numpy().sum()
            )

    return pd.Series(out, dtype=float).sort_values(ascending=False)


def water_by_node(n, quantity):
    """
    Water use per bus location [m^3/yr], as a POSITIVE volume.

    A Link's water port has NEGATIVE efficiency (``p_k = -eff_k * p0``), so the
    raw product ``p0 * efficiency5`` is negative. Left as-is it would cancel
    against the positive PV/existing/capture terms and produce meaningless --
    even negative -- per-node totals. The absolute value is taken here.

    Attribution follows the constraint: the port's bus (``bus5`` / ``bus6``)
    carries the water bus, whose location is where the monthly cap is
    registered. That is also what ``prepare_sector_network.attach`` uses, so the
    per-node numbers line up with the constraint rather than with the fuel-side
    ``bus0`` (which for some node adapters sits on the EU bus).
    """
    w = n.snapshot_weightings.generators
    loc = n.buses.location
    total = pd.Series(dtype=float)

    def accumulate(frame, locator):
        nonlocal total
        if frame.shape[1] == 0:
            return
        frame = frame.copy()
        frame.columns = locator.values
        total = total.add(frame.T.groupby(level=0).sum().T.sum(), fill_value=0.0)

    port = {"withdrawal": "efficiency5", "consumption": "efficiency6"}[quantity]
    bus_col = {"withdrawal": "bus5", "consumption": "bus6"}[quantity]
    names = [x for x in n.links.index if _has_port(n, x, int(port[-1]))]
    if names:
        # locate by the water bus itself (bus5/bus6), not the fuel bus
        water_bus = n.links.loc[names, bus_col]
        accumulate(
            n.links_t.p0[names]
            .mul(w, axis=0)
            .mul(n.links.loc[names, port].abs(), axis=1),
            water_bus.map(loc),
        )

    for col in (
        f"water_cleaning_{quantity}_intensity",
        f"water_existing_{quantity}_intensity",
    ):
        if col not in n.generators.columns:
            continue
        gi = n.generators.index[n.generators[col].fillna(0) > 0]
        if gi.empty:
            continue
        accumulate(
            n.generators_t.p[gi].mul(w, axis=0).mul(n.generators.loc[gi, col], axis=1),
            n.generators.loc[gi, "bus"].map(loc),
        )

    if "water_capture_co2stored_efficiency" in n.links.columns:
        eff = n.links["water_capture_co2stored_efficiency"].dropna()
        col = f"water_capture_{quantity}_intensity"
        if len(eff) and col in n.links.columns:
            accumulate(
                n.links_t.p0[eff.index]
                .mul(w, axis=0)
                .mul(eff, axis=1)
                .mul(n.links.loc[eff.index, col], axis=1),
                n.links.loc[eff.index, "bus0"].map(loc),
            )

    return total.fillna(0.0)


def scarcity(n):
    """Water-constraint rows and the subset that actually binds."""
    gc = n.global_constraints
    rows = [i for i in gc.index if str(i).startswith("water_") and "_limit_m" in str(i)]
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    df = pd.DataFrame(
        {
            "mu": gc.loc[rows, "mu"].astype(float),
            "limit": gc.loc[rows, "constant"].astype(float),
        }
    )
    df["bus"] = [
        str(i).split("_limit_m")[1].split("_", 1)[1].replace("_", " ") for i in rows
    ]
    df["quantity"] = [str(i).split("water_")[1].split("_limit")[0] for i in rows]
    df["month"] = [int(str(i).split("_limit_m")[1].split("_")[0]) for i in rows]
    return df, df[df["mu"].abs() > 1e-6]


def co2_captured(n):
    """
    CO2 actually captured [tCO2/yr].

    Recomputed from the capture links (``co2stored_efficiency * p_link``) rather
    than from the ``co2 stored`` bus balance: that balance nets the INFLUX
    against the OUTFLUX to storage/sequestration, so summing it along with the
    other bus-carrier entries double-counts and can come out near zero.
    """
    if "water_capture_co2stored_efficiency" not in n.links.columns:
        return np.nan
    eff = n.links["water_capture_co2stored_efficiency"].dropna()
    if eff.empty:
        return 0.0
    w = n.snapshot_weightings.generators
    return float(
        (
            n.links_t.p0[eff.index].mul(w, axis=0).mul(eff, axis=1)
        ).to_numpy().sum()
    )


def water_bus_opex(n):
    """
    Bookkeeping charge the water buses add to the objective [EUR/yr].

    Every m^3 flowing through a water bus is billed at the supply generator's
    ``marginal_cost`` (~0.51 EUR/m3). Because the withdrawal and consumption
    buses are billed separately, each m^3 is charged roughly twice. That charge
    is a modelling artefact, not a real cost.

    It does NOT cancel between a capped and an uncapped run: the capped run uses
    less water, so it pays LESS. Deducting it from the objective difference
    isolates the part genuinely attributable to the constraint.

    Returns ``(opex_EUR, dispatched_m3)``.
    """
    gen = n.generators
    gi = gen.index[gen.carrier.str.startswith("water ")]
    if gi.empty:
        return 0.0, 0.0
    w = n.snapshot_weightings.generators
    disp = n.generators_t.p[gi].mul(w, axis=0).sum()
    opex = float((disp * gen.loc[gi, "marginal_cost"]).sum())
    return opex, float(disp.sum())


def co2_sequestered(n):
    """
    CO2 sent to permanent storage [tCO2/yr].

    Read from the sequestration link itself (``co2 stored`` -> ``co2
    sequestered``). The ``co2 sequestered`` bus balance nets to zero because
    the Store absorbs the inflow, so a bus-level statistic reports 0.
    """
    links = n.links
    cand = links.index[links.carrier.str.contains("sequest", case=False)]
    if cand.empty:
        return np.nan
    w = n.snapshot_weightings.generators
    vol = 0.0
    for name in cand:
        if name in n.links_t.p0.columns:
            vol += float(n.links_t.p0[name].mul(w).sum())
    return vol


def _unit_cost_group(carrier):
    """
    Coarse grouping for the cost table.

    ``n.statistics.capex/opex(groupby=...)`` returns a ``(component, carrier)``
    indexed Series, so the entries must be aggregated on the CARRIER level --
    grouping on level 0 accidentally sums by component (Store/Link/Generator)
    and hides which technologies actually drove the cost change.
    """
    c = str(carrier).lower()
    rules = [
        # NB: must come BEFORE the generic "water" rule, otherwise PyPSA-Eur's
        # thermal "water tanks" (a heat store) gets mislabelled as water
        # infrastructure.
        (("water tanks", "water pits", "thermal"), "thermal storage"),
        (("onwind", "onshore wind"), "onshore wind"),
        (("offwind", "offshore wind"), "offshore wind"),
        (("solar",), "solar PV"),
        (("hydro", "ror", "reservoir"), "hydro"),
        (("nuclear",), "nuclear"),
        (("heat pump",), "heat pumps"),
        (("boiler",), "boilers"),
        (("CHP",), "CHP"),
        (("electrolysis",), "electrolysis"),
        (("battery", "store", "storage cavern"), "storage"),
        (("fuel cell",), "H2 conversion"),
        ((
            "Fischer-Tropsch", "methanol", "biomass to liquid",
            "electrobiofuels", "Haber-Bosch",
        ), "synthetic fuels"),
        (("sequestration", "process emissions", "co2"), "CO2 infrastructure"),
        # only the water TRACKING carriers, not every carrier containing "water"
        (("water withdrawal", "water consumption"), "water infrastructure"),
        (("grid", "line", "transformer", "cable", "DC", "AC"), "grid"),
        (("gas", "oil pipeline", "biogas"), "gas infrastructure"),
    ]
    for patterns, label in rules:
        if any(p.lower() in c for p in patterns):
            return label
    return str(carrier)


def costs_by_carrier(n):
    """System cost per technology group [EUR/yr] (capex + opex)."""
    total = None
    for fn in ("capex", "opex"):
        try:
            s = getattr(n.statistics, fn)(groupby="carrier")
        except Exception as exc:  # noqa: BLE001
            logger.warning("cost statistic '%s' failed: %s", fn, exc)
            continue
        # keep the carrier level, whatever the other levels happen to be
        s = (
            s.groupby(level="carrier").sum()
            if "carrier" in getattr(s.index, "names", [])
            else s
        )
        total = s if total is None else total.add(s, fill_value=0.0)
    if total is None:
        return pd.Series(dtype=float)
    out = total.groupby(_unit_cost_group).sum()
    return out.sort_values(ascending=False)


def analyse(label, run):
    """Collect every metric for one scenario."""
    path = resolve_network(run)
    logger.info("Reading '%s' from %s", label, path)
    n = pypsa.Network(path)

    rec = {"scenario": label, "network": str(path)}
    rec["objective_EUR"] = float(n.objective)
    try:
        rec["cost_capex_opex_EUR"] = float(
            n.statistics.capex().sum() + n.statistics.opex().sum()
        )
    except Exception:  # noqa: BLE001
        rec["cost_capex_opex_EUR"] = np.nan
    try:
        # CO2 captured at the plants (from the capture links)
        rec["co2_captured_Mt"] = co2_captured(n) / 1e6
    except Exception:  # noqa: BLE001
        rec["co2_captured_Mt"] = np.nan
    try:
        # CO2 delivered to permanent storage
        rec["co2_sequestered_Mt"] = co2_sequestered(n) / 1e6
    except Exception:  # noqa: BLE001
        rec["co2_sequestered_Mt"] = np.nan

    for q in ("withdrawal", "consumption"):
        nodal = water_by_node(n, q)
        rec[f"water_{q}_Mm3"] = float(nodal.sum()) / 1e6
        rec[f"water_{q}_nodes"] = int((nodal.abs() > 1e-3).sum())

    # bookkeeping water charge embedded in the objective (see water_bus_opex)
    try:
        bus_opex, bus_m3 = water_bus_opex(n)
        rec["water_bus_opex_M_EUR"] = bus_opex / 1e6
        rec["water_bus_billed_Mm3"] = bus_m3 / 1e6
        rec["objective_excl_water_bus_EUR"] = float(n.objective) - bus_opex
    except Exception:  # noqa: BLE001
        rec["water_bus_opex_M_EUR"] = np.nan
        rec["objective_excl_water_bus_EUR"] = float(n.objective)

    allrows, binding = scarcity(n)
    rec["water_constraint_rows"] = int(len(allrows))
    rec["water_binding_rows"] = int(len(binding))
    rec["water_binding_buses"] = int(binding["bus"].nunique()) if len(binding) else 0
    rec["water_max_abs_mu"] = float(binding["mu"].abs().max()) if len(binding) else 0.0

    return rec, {
        "supply": {s: supply_by_sector(n, s) for s in SECTOR_BUSES},
        "demand": demand_by_sector(n),
        "water_consumption": water_by_tech(n, "consumption"),
        "water_withdrawal": water_by_tech(n, "withdrawal"),
        "cost": costs_by_carrier(n),
        "water_node": water_by_node(n, "consumption"),
        "binding": binding,
    }


def _merge_over_index(series_map, index):
    """Build a DataFrame from ``{label: Series}`` aligned on a common index."""
    return pd.DataFrame(
        {lab: [s.get(k, 0.0) for k in index] for lab, s in series_map.items()},
        index=index,
    )


def _add_delta(df, ref, other, scale=1.0):
    """
    Add absolute and relative deltas, sorted by |delta|.

    ``scale`` divides the columns first (e.g. 1e6 for TWh) so that the printed
    numbers and the percentage column refer to the SAME units; deriving the
    percentage from the unscaled values while printing scaled ones made the
    relative column look nonsensical.
    """
    df = df.copy() / scale
    df["delta"] = df[other] - df[ref]
    # Percentages are only meaningful when the reference is non-negligible
    # RELATIVE TO THE ROW ITSELF. Using a global floor would blank out most of
    # the table; using no floor lets a jump from 1e-4 to 0.3 explode to
    # "+200000%". The row-relative rule keeps genuinely comparable changes and
    # suppresses only the near-zero baselines.
    baseline = df[ref].abs()
    row_scale = df[[ref, other]].abs().max(axis=1)
    df["delta_pct"] = np.where(
        (row_scale > 0) & (baseline >= 0.01 * row_scale),
        100 * df["delta"] / baseline,
        np.nan,
    )
    return df.reindex(df["delta"].abs().sort_values(ascending=False).index)


def _significant(df, abs_floor, ref, other):
    """
    Keep only material rows.

    A row is material when it is large in absolute terms on either side, or
    when its CHANGE is large in absolute terms. Relative change alone is NOT
    sufficient: on a near-zero baseline (e.g. a gas CCGT that is effectively
    unused) a relative swing of -74% still means nothing, and keeping those
    rows buries the real result in numerical dust.
    """
    keep = (df[[ref, other]].abs().max(axis=1) >= abs_floor) | (
        df["delta"].abs() >= abs_floor
    )
    return df[keep]


def main():
    parser = argparse.ArgumentParser(
        description="Compare a water-capped run against a cap-free counterfactual."
    )
    parser.add_argument(
        "runs",
        nargs="+",
        metavar="LABEL=RUNDIR",
        help="label=run-directory pairs; the FIRST is the reference",
    )
    parser.add_argument(
        "-o",
        "--output-prefix",
        default="results/water_scenario_analysis",
        help="prefix for the output CSVs",
    )
    parser.add_argument(
        "--top", type=int, default=6, help="rows in the headline node table"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    records, data = [], {}
    for item in args.runs:
        if "=" not in item:
            parser.error(f"expected LABEL=RUNDIR, got '{item}'")
        label, run = item.split("=", 1)
        rec, bundle = analyse(label, run)
        records.append(rec)
        data[label] = bundle

    labels = [r["scenario"] for r in records]
    pair = len(labels) == 2
    ref, other = (labels[0], labels[1]) if pair else (labels[0], labels[-1])

    summary = pd.DataFrame(records).set_index("scenario")
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 90)

    print("\n" + "=" * 100)
    print("1. HEADLINE: SYSTEM COST AND WATER")
    print("=" * 100)
    # Printed in human units and one row per scenario, so the table stays
    # readable regardless of how many scenarios are passed.
    view = pd.DataFrame(index=summary.index)
    view["system cost [bn EUR]"] = summary["objective_EUR"] / 1e9
    view["water-bus bookkeeping [M EUR]"] = summary["water_bus_opex_M_EUR"]
    view["cost excl. water bus [bn EUR]"] = (
        summary["objective_excl_water_bus_EUR"] / 1e9
    )
    view["water withdrawal [Mm3]"] = summary["water_withdrawal_Mm3"]
    view["water consumption [Mm3]"] = summary["water_consumption_Mm3"]
    if "co2_captured_Mt" in summary.columns:
        view["co2 captured [Mt]"] = summary["co2_captured_Mt"]
    if "co2_sequestered_Mt" in summary.columns:
        view["co2 sequestered [Mt]"] = summary["co2_sequestered_Mt"]
    view["water constraints [-]"] = summary["water_constraint_rows"]
    view["binding constraints [-]"] = summary["water_binding_rows"]
    view["buses with binding [-]"] = summary["water_binding_buses"]
    print(view.T.to_string(float_format=lambda x: f"{x:,.3f}"))

    if pair and "water_constraint_rows" in summary.columns:
        # Identify which run is actually constrained, instead of assuming the
        # argument order, so the cost attribution below cannot be inverted.
        rows_by_label = summary["water_constraint_rows"]
        capped_lbl = rows_by_label.idxmax()
        nocap_lbl = rows_by_label.idxmin()
        if rows_by_label[capped_lbl] > 0 and rows_by_label[nocap_lbl] == 0:
            c, k = capped_lbl, nocap_lbl
            dc = summary.loc[c, "objective_EUR"]
            dk = summary.loc[k, "objective_EUR"]
            bc = summary.loc[c, "water_bus_opex_M_EUR"] * 1e6
            bk = summary.loc[k, "water_bus_opex_M_EUR"] * 1e6
            wc = summary.loc[c, "water_consumption_Mm3"]
            wk = summary.loc[k, "water_consumption_Mm3"]
            raw = dc - dk
            bus = bc - bk
            net = raw - bus
            print("\n" + "-" * 100)
            print(f"  CONSTRAINED ({c}) vs COUNTERFACTUAL ({k}, no cap)")
            print(f"  System cost            : {dc/1e9:,.4f} bn EUR vs {dk/1e9:,.4f} bn EUR")
            print(f"  Raw objective difference       : {raw/1e6:+,.1f} M EUR")
            print(
                f"  - water-bus bookkeeping        : {bus/1e6:+,.1f} M EUR "
                "(artefact: each m3 billed on BOTH water buses)"
            )
            print(
                f"  = CONSTRAINT COST              : {net/1e6:+,.1f} M EUR "
                f"({100*net/abs(dc):+.4f}% of the constrained objective)"
            )
            print(
                f"  Water consumption              : {wk:,.1f} -> {wc:,.1f} Mm3/yr "
                f"({100*(wc-wk)/wk:+.2f}%)"
            )
            if abs(wk - wc) > 1e-6:
                print(
                    f"  Implied value of avoided water : {abs(net)/abs((wk-wc)*1e6):,.2f} "
                    "EUR per m3 not used (system-average, not a basin price)"
                )
            print("-" * 100)

    out = Path(args.output_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(f"{args.output_prefix}_summary.csv")

    for sector in SECTOR_BUSES:
        series = {lab: data[lab]["supply"][sector] for lab in labels}
        keys = sorted({k for s in series.values() for k in s.index})
        if not keys:
            continue
        raw = _merge_over_index(series, keys)
        df = _add_delta(raw, ref, other, scale=1e6) if pair else raw / 1e6
        if pair:
            # show the material rows (>= 0.1 TWh or a >= 1% change), not the
            # numerical dust of a large LP
            df = _significant(df, 0.1, ref, other)
        print(f"\n=== {sector.upper()} SUPPLY (TWh/yr) ===")
        print(df.round(3).to_string())
        (df * 1e6).to_csv(f"{args.output_prefix}_{sector.replace(' ', '_')}_supply.csv")

    keys = sorted({k for lab in labels for k in data[lab]["demand"].index})
    raw = _merge_over_index({lab: data[lab]["demand"] for lab in labels}, keys)
    df = _add_delta(raw, ref, other, scale=1e6) if pair else raw / 1e6
    print("\n=== FINAL ENERGY DEMAND (TWh/yr) ===")
    print(df.round(3).to_string())
    (df * 1e6).to_csv(f"{args.output_prefix}_final_demand.csv")

    for q in ("consumption", "withdrawal"):
        series = {lab: data[lab][f"water_{q}"] for lab in labels}
        keys = sorted({k for s in series.values() for k in s.index})
        raw = _merge_over_index(series, keys)
        df = _add_delta(raw, ref, other, scale=1e6) if pair else raw / 1e6
        if pair:
            df = _significant(df, 0.001, ref, other)
        print(f"\n=== WATER {q.upper()} BY TECHNOLOGY (Mm3/yr) ===")
        print(df.round(4).to_string())
        (df * 1e6).to_csv(f"{args.output_prefix}_water_{q}_by_tech.csv")

    series = {lab: data[lab]["water_node"] for lab in labels}
    keys = sorted({k for s in series.values() for k in s.index})
    raw = _merge_over_index(series, keys)
    df = _add_delta(raw, ref, other, scale=1e6) if pair else raw / 1e6
    print(
        f"\n=== WATER CONSUMPTION BY NODE (Mm3/yr) -- top {args.top} by |delta| ==="
    )
    print(df.head(args.top).round(4).to_string())
    (df * 1e6).to_csv(f"{args.output_prefix}_water_consumption_by_node.csv")

    bind = data[ref]["binding"]
    if len(bind):
        print(
            f"\n=== BINDING WATER CONSTRAINTS IN '{ref}' "
            "(EUR/m3, negative = cap binds) ==="
        )
        show = (
            bind.assign(abs_mu=bind["mu"].abs())
            .sort_values("abs_mu", ascending=False)
            .drop(columns="abs_mu")
        )
        print(show.head(15).round(4).to_string(index=False))
        bind.to_csv(f"{args.output_prefix}_binding_constraints_{ref}.csv", index=False)

    series = {lab: data[lab]["cost"] for lab in labels}
    keys = sorted({k for s in series.values() for k in s.index})
    if keys:
        raw = _merge_over_index(series, keys)
        df = _add_delta(raw, ref, other, scale=1e9) if pair else raw / 1e9
        if pair:
            df = _significant(df, 0.05, ref, other)
        print("\n=== SYSTEM COST BY TECHNOLOGY GROUP (bn EUR/yr, capex + opex) ===")
        print(df.round(3).to_string())
        (df * 1e9).to_csv(f"{args.output_prefix}_cost_by_carrier.csv")

    print(f"\nWrote outputs with prefix: {args.output_prefix}_*")


if __name__ == "__main__":
    main()
