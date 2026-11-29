# SPDX-License-Identifier: MIT
"""Check that saved networks carry the PV cleaning water their own settings imply.

Used by validate_water_run (model package). The study's coverage audit CLI
(results analysis folder, audit_water_coverage.py) imports it from here.
"""
import numpy as np
import pandas as pd

from scripts.water.water_intensities import resolve_water_intensities
from scripts.water.tracking import water_config


def missing_pv_water(n, scenario):
    """Compare saved coefficients with this network's own PV settings."""
    cfg = resolve_water_intensities(water_config(n)["sector"]["water"],
        snapshot=n.meta.get("water_intensity_snapshot"))["pv_cleaning"]
    rows = []
    if not cfg.get("enable"):
        return pd.DataFrame()
    assets = n.generators.index[n.generators.carrier.isin(cfg["carriers"])]
    loc = n.generators.loc[assets, "bus"].map(n.buses.location)
    factors = cfg.get("country_factor", {})
    for q, share in (("withdrawal", cfg.get("withdraw_share", 1.)),
                     ("consumption", cfg.get("consumption_share", 1.))):
        base = cfg.get("base_consumption_intensity", cfg["base_intensity"]) if q == "consumption" else cfg["base_intensity"]
        intensity = loc.str[:2].map(lambda country: base * factors.get(country, factors.get("default", 1.)))
        if cfg.get("include_construction_dismantling"):
            construction = cfg.get("construction_consumption_intensity", cfg.get("construction_intensity", .0178)) if q == "consumption" else cfg.get("construction_intensity", .0178)
            dismantling = cfg.get("dismantling_consumption_intensity", cfg.get("dismantling_intensity", .0010)) if q == "consumption" else cfg.get("dismantling_intensity", .0010)
            intensity += (construction + dismantling) / cfg["lifetime"]
        col = f"water_cleaning_{q}_intensity"
        saved = n.generators.get(col, pd.Series(0., index=n.generators.index)).reindex(assets).fillna(0.)
        expected = intensity * share
        difference = (expected - saved).clip(lower=0.)
        difference = difference.mask(np.isclose(expected, saved, rtol=1e-6, atol=1e-9), 0.)
        for asset in assets[difference.gt(1e-10)]:
            for month in range(1, 13):
                weights = n.snapshot_weightings.generators.where(n.snapshots.month == month, 0.)
                generation = float(n.generators_t.p[asset].mul(weights).sum())
                rows.append(dict(scenario=scenario, node=loc.at[asset], month=month, quantity=q,
                    asset=asset, technology=n.generators.at[asset, "carrier"], generation_MWh=generation,
                    saved_m3_per_MWh=float(saved.at[asset]), expected_m3_per_MWh=float(expected.at[asset]),
                    omitted_water_m3=generation * difference.at[asset]))
    return pd.DataFrame(rows)
