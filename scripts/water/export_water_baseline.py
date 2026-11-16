# SPDX-License-Identifier: MIT
"""Export a frozen monthly baseline from a solved reference (never re-optimises)."""

if __package__:
    from ._bootstrap import REPO, STUDY
else:
    from _bootstrap import REPO, STUDY
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pypsa

from water.water_shadow_prices import _monthly_water_use
from water.water_reference import validate_reference_fuel_sources


def installed_share(frame):
    """Pro-rata legacy dispatch share: input p_nom / optimised total capacity.

    Fixed assets are wholly existing if their input capacity is positive.
    Expandable aggregates cannot identify vintage-specific dispatch; explicitly
    assume equal utilisation of old and new capacity within the aggregate.
    """
    initial = frame.p_nom.clip(lower=0)
    denominator = frame.get("p_nom_opt", initial).where(frame.p_nom_extendable, initial)
    if (frame.p_nom_extendable & (denominator + 1e-6 < initial)).any():
        raise ValueError("Optimised capacity below input installed capacity; inspect asset classification")
    share = initial.div(denominator.replace(0., np.nan)).fillna(0.).clip(0, 1)
    reconstructed = frame.get("water_reference_reconstructed_heat", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    # These are a reconstruction of missing 2020 stock, not future assets.
    return share.mask(reconstructed & denominator.gt(1e-6), 1.)


def monthly_reference(n, scope="existing_assets"):
    if scope == "all_assets":
        return {q: _monthly_water_use(n, q) for q in ("withdrawal", "consumption")}
    if scope != "existing_assets":
        raise ValueError("scope must be existing_assets or all_assets")
    ref = n.copy()
    gen_share, link_share = installed_share(n.generators), installed_share(n.links)
    ref.generators_t.p = n.generators_t.p.mul(gen_share, axis=1)
    ref.links_t.p0 = n.links_t.p0.mul(link_share, axis=1)
    # Rebuild ledger dispatch from legacy link water ports. The ledger's own
    # nominal capacity is bookkeeping and is not evidence of a legacy asset.
    for quantity, port in (("withdrawal", 5), ("consumption", 6)):
        supply = ref.generators.index[ref.generators.carrier.eq(f"water {quantity} supply")]
        ref.generators_t.p.loc[:, supply] = 0.
        bus_col, eff_col = f"bus{port}", f"efficiency{port}"
        if bus_col not in n.links or eff_col not in n.links:
            continue
        links = n.links.index[n.links[bus_col].isin(ref.generators.loc[supply, "bus"])
                              & n.links[eff_col].lt(0)]
        flows = ref.links_t.p0[links].mul(-n.links.loc[links, eff_col], axis=1)
        flows.columns = n.links.loc[links, bus_col]
        by_bus = flows.T.groupby(level=0).sum().T
        for generator in supply:
            bus = ref.generators.at[generator, "bus"]
            if bus in by_bus:
                ref.generators_t.p.loc[:, generator] = by_bus[bus]
    return {q: _monthly_water_use(ref, q) for q in ("withdrawal", "consumption")}


def export(network, output, scope, reference_year=None, diagnostic=False, intensity_level=None):
    n = pypsa.Network(network)
    reference = n.meta.get("sector", {}).get("water", {}).get("reference_run", {})
    if reference.get("diagnostic_only", False) and not diagnostic:
        raise ValueError("Diagnostic reference runs cannot be exported as a formal water baseline")
    if diagnostic and "diagnostics" not in Path(output).parts:
        raise ValueError("Diagnostic baseline exports require a diagnostics directory")
    standard_source = (reference.get("inventory_source") == "pypsa_default"
                       and reference.get("inventory_status") == "standard_source_accepted")
    if reference.get("enable") and reference.get("inventory_status") != "validated" and not standard_source:
        raise ValueError("Reference inventory has not been reconciled and validated; cannot freeze a formal baseline")
    if reference_year is not None:
        horizon = n.meta.get("wildcards", {}).get("planning_horizons")
        if str(horizon) != str(reference_year):
            raise ValueError(
                f"Requested {reference_year} stock baseline but source network horizon is {horizon}; "
                f"a 2050 network's surviving assets cannot represent the {reference_year} fleet"
            )
    if n.meta.get("sector", {}).get("water", {}).get("availability", {}).get("enable", False):
        raise ValueError("Use a water-cap-free reference; capped dispatch is not the counterfactual")
    objective = getattr(n, "objective", None)
    if objective is None or not np.isfinite(objective):
        raise ValueError("A successfully solved reference with a finite objective is required")
    validate_reference_fuel_sources(n)
    if intensity_level is not None:
        from water.water_reference import refresh_reference_water
        options = copy.deepcopy(n.meta["sector"])
        if n.meta.get("water_intensity_snapshot"):
            options["water"]["_intensity_snapshot"] = n.meta["water_intensity_snapshot"]
        options["water"]["sensitivity"]["level"] = intensity_level
        refresh_reference_water(n, pd.DataFrame(), options)
        n.meta["sector"]["water"] = options["water"]
    tables = monthly_reference(n, scope)
    rows = []
    for quantity, table in tables.items():
        supply = n.generators.index[n.generators.carrier.eq(f"water {quantity} supply")]
        locations = n.generators.loc[supply, "bus"].map(n.buses.location).unique()
        for node in locations:
            for month in range(1, 13):
                value = float(table.at[month, node]) if node in table else 0.
                if not np.isfinite(value) or value < -1e-4:
                    raise ValueError(f"Invalid reference at {node}/{quantity}/{month}")
                row = dict(node=node, quantity=quantity, month=month, baseline_m3=max(value, 0.))
                if reference_year is not None:
                    row["baseline_year"] = int(reference_year)
                rows.append(row)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    with Path(network).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance = dict(reference_network=str(Path(network).resolve()), sha256=digest,
                      scope=scope, interpretation="model counterfactual, not historical observed use",
                      dispatch_allocation="input p_nom / p_nom_opt for expandable aggregates; approved reconstructed heating counts fully as inferred reference stock",
                      wildcards=n.meta.get("wildcards"), water=n.meta.get("sector", {}).get("water"))
    provenance["baseline_year"] = reference_year
    provenance["water_intensity_snapshot"] = n.meta.get("water_intensity_snapshot")
    provenance["intensity_source_sha256"] = n.meta.get("water_intensity_snapshot", {}).get("source", {}).get("sha256")
    provenance["intensity_level"] = intensity_level or n.meta.get("sector", {}).get("water", {}).get("sensitivity", {}).get("level", "average")
    provenance["activity_reoptimised_for_intensity"] = False
    provenance["diagnostic_only"] = bool(diagnostic or reference.get("diagnostic_only", False))
    provenance["resolution_sector"] = n.meta.get("clustering", {}).get("temporal", {}).get("resolution_sector")
    provenance["inventory"] = n.meta.get("water_reference_inventory")
    provenance["heating_reconstruction"] = n.meta.get("water_reference_heating")
    output.with_suffix(".json").write_text(json.dumps(provenance, indent=2))
    shares = pd.concat({"Generator": installed_share(n.generators),
                        "Link": installed_share(n.links)}, names=["component", "asset"])
    asset_audit = shares.rename("existing_dispatch_share").to_frame()
    asset_audit["reference_asset_class"] = np.where(shares.gt(0), "recorded_existing_share", "outside_reference")
    reconstructed = n.links.get("water_reference_reconstructed_heat", pd.Series(False, index=n.links.index)).fillna(False).astype(bool)
    for asset in n.links.index[reconstructed]:
        asset_audit.loc[("Link", asset), "reference_asset_class"] = "reconstructed_heating"
    asset_audit.to_csv(output.with_suffix(".assets.csv"))
    print(f"Wrote {output} with provenance and asset-classification audit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scope", choices=["existing_assets", "all_assets"], default="existing_assets")
    parser.add_argument("--reference-year", type=int, help="require this planning year in the source network")
    parser.add_argument("--diagnostic", action="store_true", help="export a coarse baseline only into a diagnostics directory")
    parser.add_argument("--intensity-level", choices=["low", "average", "high"], help="recompute water at this intensity with the same cap-free reference dispatch")
    args = parser.parse_args()
    export(args.network, args.output, args.scope, args.reference_year, args.diagnostic, args.intensity_level)
