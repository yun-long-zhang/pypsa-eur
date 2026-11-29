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

* G   -- official gross electricity production (Eurostat energy balances, GEP);
         Switzerland (no balance file): Eurostat monthly net generation.
* s   -- monthly shape from Eurostat ``nrg_cb_pem`` (net generation, same year).
* a   -- share of the node in the country's capacity of that fuel (operating
         fleet with DateIn <= year; the 2020 stock table lacks units retired
         between the reference year and 2020, which only affects multi-node
         countries).
* intensity -- the model's own resolved intensities (same Excel workbook and
         level as the 2050 network), so reference and 2050 use are consistent.
         Natural gas is split by the node's CHP / non-CHP gas capacity.

Biogas and liquid biofuel generation (engines) is given no cooling water.
The EU aggregate water bus gets a zero baseline.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
MONTHS = range(1, 13)
KTOE_TO_MWH = 11630.0
QUANTITIES = ("withdrawal", "consumption")

# fuel -> (balance GEP columns (+), (-), monthly SIEC codes, fleet Fueltypes)
FUELS = {
    "nuclear": (["Nuclear heat"], [], ["N9000"], ["Nuclear"]),
    "lignite": (["Lignite", "Brown coal briquettes"], [], ["C0000"], ["Lignite"]),
    "coal": (["Solid fossil fuels", "Manufactured gases"], ["Lignite", "Brown coal briquettes"], ["C0000"],
             ["Hard Coal"]),
    "gas": (["Natural gas"], [], ["G3000"], ["Natural Gas"]),
    "oil": (["Oil and petroleum products"], [], ["O4000XBIO"], ["Oil"]),
    "solid_biomass_waste": (["Primary solid biofuels", "Renewable municipal waste", "Non-renewable waste"], [],
                            ["CF_R", "CF_NR_OTH"], ["Bioenergy", "Waste"]),
}
# Switzerland: monthly net generation codes per fuel (no balance file)
CH_CODES = {"nuclear": ["N9000"], "coal": ["C0000"], "gas": ["G3000"], "oil": ["O4000XBIO"],
            "solid_biomass_waste": ["CF_R", "CF_NR_OTH"]}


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


def annual_gep(balances_dir, code, year):
    """Gross electricity production by fuel [MWh] from the Eurostat balance sheet."""
    path = Path(balances_dir) / f"{code}-Energy-balance-sheets-April-2023-edition.xlsb"
    frame = pd.read_excel(path, engine="pyxlsb", sheet_name=str(year), skiprows=4, index_col=list(range(4)))
    row = frame.loc[frame.eq("GEP").any(axis=1)]
    if len(row) != 1:
        raise ValueError(f"{path}: expected exactly one GEP row")
    values = pd.to_numeric(row.iloc[0].replace("Z", 0), errors="coerce").fillna(0.0)
    out = {}
    for fuel, (plus, minus, _, _) in FUELS.items():
        missing = [c for c in plus + minus if c not in values.index]
        if missing:
            raise ValueError(f"{path}: missing GEP columns {missing}")
        out[fuel] = max(0.0, float(values[plus].sum() - values[minus].sum())) * KTOE_TO_MWH
    return out, path


def monthly_shape(monthly, geo, codes):
    s = sum(monthly.reindex(pd.MultiIndex.from_product([[geo], [c], MONTHS])).fillna(0.0).to_numpy()
            for c in codes)
    s = np.clip(np.asarray(s, dtype=float), 0.0, None)
    return (s / s.sum(), "nrg_cb_pem") if s.sum() > 0 else (np.full(12, 1 / 12), "flat_fallback")


def build(config, year, fleet_file, balances_dir, monthly_file, regions_file, output):
    import geopandas as gpd

    if __package__:
        from .water_intensities import read_intensity_workbook, resolve_water_intensities, intensity_path
    else:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from water_intensities import read_intensity_workbook, resolve_water_intensities, intensity_path

    cfg = yaml.safe_load(Path(config).read_text())
    water = cfg["sector"]["water"]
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

    fleet = pd.read_csv(fleet_file, index_col=0)
    fleet = fleet[fleet.DateIn.isna() | (fleet.DateIn <= year)]
    monthly = read_monthly(monthly_file, year)

    records, detail, provenance = [], [], {}
    for country in countries:
        code = {"GR": "EL", "GB": "UK"}.get(country, country)
        if country == "CH":
            gen = {f: float(sum(monthly.reindex(pd.MultiIndex.from_product([["CH"], [c], MONTHS]))
                                .fillna(0.0).sum() for c in CH_CODES.get(f, []))) * 1e3 for f in FUELS}
            gen_source = "Eurostat nrg_cb_pem monthly net generation (no balance file)"
        else:
            gen, path = annual_gep(balances_dir, code, year)
            provenance[str(path.relative_to(REPO))] = sha256(path)
            gen_source = "Eurostat energy balance GEP (gross)"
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
        sources=dict(balances=provenance, monthly={str(Path(monthly_file).resolve().relative_to(REPO)): sha256(monthly_file)},
                     fleet={str(Path(fleet_file).resolve().relative_to(REPO)): sha256(fleet_file)}),
        intensities=intensity, method=__doc__.strip().splitlines()[0],
        totals_km3={q: float(table.loc[table.quantity.eq(q), "baseline_m3"].sum() / 1e9) for q in QUANTITIES},
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return table, pd.DataFrame(detail)


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--config", type=Path, default=REPO / "config/config_water.yaml")
    p.add_argument("--year", type=int, default=2015)
    p.add_argument("--fleet", type=Path, default=REPO / "resources/water/reference_2020/powerplants_s_39_2020.csv")
    p.add_argument("--balances", type=Path, default=REPO / "data/eurostat/Balances-April2023")
    p.add_argument("--monthly", type=Path, default=REPO / "data/eurostat/thermal_reference_2015/nrg_cb_pem_GWH_2015.json")
    p.add_argument("--regions", type=Path, default=REPO / "resources/regions_onshore_base_s_39.geojson")
    p.add_argument("--output", type=Path, default=REPO / "resources/water/baselines/thermal_2015_s_39_v7.csv")
    a = p.parse_args()
    table, detail = build(a.config, a.year, a.fleet, a.balances, a.monthly, a.regions, a.output)
    print(a.output)
    print(detail.groupby("technology")[["generation_MWh"]].sum().div(1e6).round(1).rename(columns={"generation_MWh": "TWh"}))
    print((table.groupby("quantity").baseline_m3.sum() / 1e9).round(2))


if __name__ == "__main__":
    main()
