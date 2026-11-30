# SPDX-License-Identifier: MIT
"""
Reference-year water use of the operating thermal power fleet (v7 incremental case).

CwatM ``atotww`` (ISIMIP3b, 2015soc) already contains the cooling water of the
thermal power plants operating in the socio-economic reference year. In the
incremental accounting of v7 the model therefore counts ALL energy water use
and subtracts this fixed reference: growth above the reference uses the
remaining availability, a decline (retirements) is credited as recovered water.

    baseline(node, month) = sum_fuel G(country, fuel) * s(country, fuel, month)
                            * a(node | country, fuel) * intensity(fuel, node)

* G   -- official gross electricity production (Eurostat nrg_bal_c, GEP, the
         same file upstream retrieves); Switzerland (not in nrg_bal_c):
         Eurostat monthly net generation.
* s   -- monthly shape from Eurostat ``nrg_cb_pem`` (net generation, same year).
* a   -- share of the node in the country's capacity of that fuel: the
         powerplantmatching fleet operating in the reference year (DateIn <= year,
         DateOut >= year), without the model's ``powerplants_filter``, assigned to
         the model regions with upstream ``map_to_country_bus``.
* intensity -- the model's own resolved intensities (same Excel workbook and
         level as the 2050 network), so reference and 2050 use are consistent.
         Natural gas is split by the node's CHP / non-CHP gas capacity.

Biogas and liquid biofuel generation (engines) is given no cooling water.
The EU aggregate water bus gets a zero baseline.
"""

if __package__:
    from ._bootstrap import REPO
else:
    from _bootstrap import REPO
import hashlib
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = range(1, 13)
KTOE_TO_MWH = 11630.0
QUANTITIES = ("withdrawal", "consumption")
METHOD = "Reference-year water use of the operating thermal power fleet (v7 incremental case)."
SOURCE = REPO / "scripts/water/build_water_thermal_reference.py"  # snakemake runs a copy

# fuel -> (nrg_bal_c GEP SIEC codes (+), (-), monthly nrg_cb_pem SIEC codes, ppm Fueltypes)
# (the old April-2023 balance-sheet columns: Nuclear heat; Lignite + Brown coal
# briquettes; Solid fossil fuels + Manufactured gases - lignite; Natural gas; Oil and
# petroleum products; Primary solid biofuels + Renewable + Non-renewable waste)
FUELS = {
    "nuclear": (["N900H"], [], ["N9000"], ["Nuclear"]),
    "lignite": (["C0220", "C0330"], [], ["C0000"], ["Lignite"]),
    "coal": (["C0000X0350-0370", "C0350-0370"], ["C0220", "C0330"], ["C0000"], ["Hard Coal"]),
    "gas": (["G3000"], [], ["G3000"], ["Natural Gas"]),
    "oil": (["O4000XBIO"], [], ["O4000XBIO"], ["Oil"]),
    "solid_biomass_waste": (["R5110-5150_W6000RI", "W6210", "W6100_6220"], [],
                            ["CF_R", "CF_NR_OTH"], ["Solid Biomass", "Waste"]),
}
# Switzerland: monthly net generation codes per fuel (no balance file)
CH_CODES = {"nuclear": ["N9000"], "coal": ["C0000"], "gas": ["G3000"], "oil": ["O4000XBIO"],
            "solid_biomass_waste": ["CF_R", "CF_NR_OTH"]}


def relpath(path):
    """Path relative to the repository (not resolved: data/water may be a symlink)."""
    return os.path.relpath(os.path.abspath(path), REPO)


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_monthly(path, year):
    """Eurostat JSON-stat nrg_cb_pem -> DataFrame[geo, siec, month] GWh."""
    d = json.loads(Path(path).read_text())
    dims, size = d["id"], d["size"]
    cats = {k: list(d["dimension"][k]["category"]["index"]) for k in dims}
    rows = []
    for flat, value in d["value"].items():
        idx, rem = [], int(flat)
        for s in reversed(size):
            idx.append(rem % s)
            rem //= s
        idx = dict(zip(dims, reversed(idx)))
        t = cats["time"][idx["time"]]
        if not t.startswith(str(year)):
            continue
        rows.append(dict(geo=cats["geo"][idx["geo"]], siec=cats["siec"][idx["siec"]],
                         month=int(t[-2:]), GWh=float(value)))
    return pd.DataFrame(rows).set_index(["geo", "siec", "month"]).GWh


def read_gep(balances_file, year):
    """Gross electricity production [MWh] by (Eurostat geo code, fuel) from nrg_bal_c."""
    raw = pd.read_csv(balances_file, sep="\t", dtype=str)
    key = raw.columns[0]
    raw[["freq", "nrg_bal", "siec", "unit", "geo"]] = raw[key].str.split(",", expand=True)
    raw.columns = [c.strip() for c in raw.columns]
    raw = raw[(raw.nrg_bal == "GEP") & (raw.unit == "GWH")]
    if str(year) not in raw:
        raise ValueError(f"{balances_file}: no data for {year}")
    # values like "123.000 ", ": m", "45.0 p": keep the number, missing -> 0
    value = pd.to_numeric(raw[str(year)].str.extract(r"([-\d.]+)")[0], errors="coerce").fillna(0.0)
    table = pd.Series(value.to_numpy() * 1e3, index=pd.MultiIndex.from_arrays([raw.geo, raw.siec])).unstack()
    out = {}
    for fuel, (plus, minus, _, _) in FUELS.items():
        missing = [c for c in plus + minus if c not in table]
        if missing:
            raise ValueError(f"{balances_file}: missing GEP SIEC codes {missing}")
        out[fuel] = (table[plus].fillna(0).sum(axis=1) - table[minus].fillna(0).sum(axis=1)).clip(lower=0.0)
    return pd.DataFrame(out)


def read_fleet(powerplants_file, regions, year):
    """powerplantmatching units operating in ``year``, with the model bus in ``bus``."""
    import geopandas as gpd
    import powerplantmatching  # noqa: F401  (DataFrame.powerplant accessor)

    from scripts.build_powerplants import map_to_country_bus

    ppl = pd.read_csv(powerplants_file, index_col=0).powerplant.convert_country_to_alpha2()
    fueltypes = sum((v[3] for v in FUELS.values()), [])
    ppl = ppl[ppl.Fueltype.isin(fueltypes)
              & (ppl.DateIn.isna() | (ppl.DateIn <= year))
              & (ppl.DateOut.isna() | (ppl.DateOut >= year))].dropna(subset=["lat", "lon"])
    ppl = gpd.GeoDataFrame(ppl, geometry=gpd.points_from_xy(ppl.lon, ppl.lat), crs=4326)
    regions = regions.assign(country=regions["name"].str[:2]).set_index("name")
    ppl = map_to_country_bus(ppl, regions)
    return pd.DataFrame(ppl.drop(columns="geometry")).dropna(subset=["bus"])


def monthly_shape(monthly, geo, codes):
    s = sum(monthly.reindex(pd.MultiIndex.from_product([[geo], [c], MONTHS])).fillna(0.0).to_numpy()
            for c in codes)
    s = np.clip(np.asarray(s, dtype=float), 0.0, None)
    return (s / s.sum(), "nrg_cb_pem") if s.sum() > 0 else (np.full(12, 1 / 12), "flat_fallback")


def build(water, year, powerplants_file, balances_file, monthly_file, regions_file, output):
    import geopandas as gpd

    from scripts.water.water_intensities import intensity_path, read_intensity_workbook, resolve_water_intensities

    resolved = resolve_water_intensities(water)
    level = str((water.get("sensitivity") or {}).get("level", "average")).lower()
    workbook = read_intensity_workbook(intensity_path(water["intensity_file"]))
    fib = resolved.get("fuel_input_based", {})
    intensity = {}
    for q in QUANTITIES:
        intensity[q] = dict(
            nuclear=resolved["existing_generators"]["nuclear"][q],
            lignite=resolved[q]["lignite"], coal=resolved[q]["coal"], oil=resolved[q]["oil"],
            gas_chp=resolved[q]["urban central gas CHP"], gas_other=resolved[q]["CCGT"],
            solid_biomass_waste=fib[q]["urban central solid biomass CHP"])

    regions = gpd.read_file(regions_file)
    nodes = regions["name"].tolist()
    country_of = {n: n[:2] for n in nodes}
    countries = sorted(set(country_of.values()))

    fleet = read_fleet(powerplants_file, regions, year)
    gep = read_gep(balances_file, year)
    monthly = read_monthly(monthly_file, year)

    records, detail = [], []
    for country in countries:
        code = {"GR": "EL", "GB": "UK"}.get(country, country)
        if country == "CH":
            gen = {f: float(sum(monthly.reindex(pd.MultiIndex.from_product([["CH"], [c], MONTHS]))
                                .fillna(0.0).sum() for c in CH_CODES.get(f, []))) * 1e3 for f in FUELS}
            gen_source = "Eurostat nrg_cb_pem monthly net generation (no balance file)"
        else:
            if code not in gep.index:
                raise ValueError(f"{balances_file}: no GEP data for {code}")
            gen = gep.loc[code].to_dict()
            gen_source = "Eurostat nrg_bal_c GEP (gross)"
        cnodes = [n for n in nodes if country_of[n] == country]
        cfleet = fleet[fleet.Country == country]
        for fuel, (_, _, codes, fueltypes) in FUELS.items():
            if gen[fuel] <= 0:
                continue
            shape, shape_src = monthly_shape(monthly, code, codes)
            f = cfleet[cfleet.Fueltype.isin(fueltypes)]
            cap = f.groupby("bus").Capacity.sum().reindex(cnodes).fillna(0.0)
            alloc_src = "fleet_capacity"
            if cap.sum() <= 0:
                cap = cfleet[cfleet.Fueltype.isin(sum((v[3] for v in FUELS.values()), []))] \
                    .groupby("bus").Capacity.sum().reindex(cnodes).fillna(0.0)
                alloc_src = "all_thermal_capacity"
            if cap.sum() <= 0:
                cap = pd.Series(1.0, index=cnodes)
                alloc_src = "equal_split"
            share = cap / cap.sum()
            for node in cnodes:
                if share[node] == 0:
                    continue
                if fuel == "gas":
                    g = f[f.bus == node]
                    chp = float(g.loc[g.Set.eq("CHP"), "Capacity"].sum() / g.Capacity.sum()) if g.Capacity.sum() > 0 else 0.0
                    parts = [("gas_chp", chp), ("gas_other", 1.0 - chp)]
                else:
                    parts = [(fuel, 1.0)]
                for tech, frac in parts:
                    if frac <= 0:
                        continue
                    mwh = gen[fuel] * share[node] * frac * shape
                    detail.append(dict(node=node, country=country, fuel=fuel, technology=tech,
                                       generation_MWh=float(mwh.sum()), generation_source=gen_source,
                                       monthly_shape=shape_src, node_allocation=alloc_src,
                                       withdrawal_intensity=intensity["withdrawal"][tech],
                                       consumption_intensity=intensity["consumption"][tech]))
                    for q in QUANTITIES:
                        for m in MONTHS:
                            records.append(dict(node=node, quantity=q, month=m,
                                                value=float(mwh[m - 1] * intensity[q][tech])))
    table = (pd.DataFrame(records).groupby(["node", "quantity", "month"]).value.sum()
             .reindex(pd.MultiIndex.from_product([nodes + ["EU"], QUANTITIES, MONTHS],
                                                 names=["node", "quantity", "month"]), fill_value=0.0)
             .rename("baseline_m3").reset_index())
    table["baseline_year"] = year
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    pd.DataFrame(detail).to_csv(output.with_suffix(".detail.csv"), index=False)
    meta = dict(
        scope="reference-year operating thermal power fleet (cooling + process water)",
        interpretation="estimate from official generation x model intensities; reference water already "
                       "contained in CwatM atotww (2015soc)",
        baseline_year=year, diagnostic_only=False, intensity_level=level,
        intensity_source_sha256=workbook["source"]["sha256"],
        water=dict(methodology_version=water.get("methodology_version")),
        sources={relpath(f): sha256(f) for f in (balances_file, monthly_file, powerplants_file, regions_file)},
        intensities=intensity, method=METHOD,
        totals_km3={q: float(table.loc[table.quantity.eq(q), "baseline_m3"].sum() / 1e9) for q in QUANTITIES},
        code_sha256=sha256(SOURCE))
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return table, pd.DataFrame(detail)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake("build_water_thermal_reference")
    from scripts._helpers import configure_logging, set_scenario_config

    configure_logging(snakemake)
    set_scenario_config(snakemake)
    water = snakemake.params.water
    year = int(water["availability"].get("baseline_year", 2015))
    table, detail = build(water, year, snakemake.input.powerplants, snakemake.input.eurostat_balances,
                          snakemake.input.monthly_generation, snakemake.input.regions_onshore,
                          snakemake.output.baseline)
    import logging
    logger = logging.getLogger(__name__)
    logger.info("Reference-year generation [TWh]:\n%s",
                detail.groupby("technology").generation_MWh.sum().div(1e6).round(1))
    logger.info("Reference-year water use [km3]:\n%s",
                (table.groupby("quantity").baseline_m3.sum() / 1e9).round(2))
