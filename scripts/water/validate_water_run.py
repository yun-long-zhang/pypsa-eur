# SPDX-License-Identifier: MIT
"""Validate solved artifacts against the requested water experiment, read-only.

Layout (v2026.11): results/<prefix>/<scenario>/networks/solved_<horizon>.nc,
resources/<prefix>/<scenario>/water/{potentials_<q>,budget}_<horizon>.*,
results/<prefix>/<scenario>/csvs/water_by_tech_<horizon>.csv. Water resources
must not be shared between scenarios (run.shared_resources.exclude: [water/]).
"""

if __package__:
    from ._bootstrap import REPO  # noqa: F401
else:
    from _bootstrap import REPO  # noqa: F401
import argparse
import copy
import json
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pypsa
import yaml

from scripts.water.model_inputs import deep_update_config
from scripts.water.water_shadow_prices import _monthly_water_use, parse_water_rows, add_utilisation
from scripts.water.water_baseline import attach_water_baseline
from scripts.water.audit_water_coverage import missing_pv_water
from scripts.water.model_inputs import read_budget_table
from scripts.water.water_intensities import validate_intensity_source
from scripts.water.tracking import water_config


def validate(config_path):
    cfg = yaml.safe_load(Path(config_path).read_text())
    scenarios = yaml.safe_load(Path(cfg["run"]["scenarios"]["file"]).read_text())
    records = []
    for name, overrides in scenarios.items():
        expected = deep_update_config(copy.deepcopy(cfg), overrides)
        root = Path("results") / cfg["run"]["prefix"] / name
        paths = sorted((root / "networks").glob("solved_*.nc"))
        horizons = cfg["planning_horizons"]
        expected_count = len(horizons) if isinstance(horizons, list) else 1
        if len(paths) != expected_count:
            raise ValueError(f"{root}: expected {expected_count} networks, found {len(paths)}")
        for path in paths:
            n = pypsa.Network(path)
            water = expected["sector"]["water"]
            validate_intensity_source(n, water)
            if water_config(n).get("sector", {}).get("water") != water:
                raise ValueError(f"{path}: stored water configuration differs from requested experiment")
            # Network metadata is JSON: integer year keys round-trip as strings.
            actual_ccs = water_config(n).get("sector", {}).get("co2_sequestration_potential")
            expected_ccs = expected["sector"].get("co2_sequestration_potential")
            if json.loads(json.dumps(actual_ccs)) != json.loads(json.dumps(expected_ccs)):
                raise ValueError(f"{path}: CO2 sequestration scenario differs")
            avail = water["availability"]
            if water.get("methodology_version", 0) >= 5:
                omitted = missing_pv_water(n, name)
                if not omitted.empty and omitted.omitted_water_m3.sum() > 1.:
                    raise ValueError(f"{path}: PV cleaning water is missing from the saved coefficients")
            if avail.get("accounting", "total") == "total":
                persisted = n.generators.filter(regex=r"^water_(withdrawal|consumption)_baseline_\d+$")
                if not np.allclose(persisted.fillna(0.), 0.):
                    raise ValueError(f"{path}: total accounting retains a historical water allowance")
            if avail.get("accounting", "total") == "incremental":
                # Compare the persisted reference with the declared file; do not
                # merely trust matching paths in saved configuration metadata.
                expected_n = n.copy()
                attach_water_baseline(expected_n, avail, intensity_level=water.get("sensitivity", {}).get("level", "average"),
                                      methodology_version=water.get("methodology_version"),
                                      intensity_sha256=n.meta.get("water_intensity_snapshot", {}).get("source", {}).get("sha256"))
                for col in expected_n.generators.filter(regex=r"^water_(withdrawal|consumption)_baseline_\d+$"):
                    if col not in n.generators or not np.allclose(
                            n.generators[col].fillna(0), expected_n.generators[col].fillna(0)):
                        raise ValueError(f"{path}: fixed baseline differs from requested source")
            rows = parse_water_rows(n)
            if len(rows):
                rows = add_utilisation(n, rows, n.snapshots.month)
            summary = {"network": str(path), "objective_EUR": float(n.objective)}
            for q in ("withdrawal", "consumption"):
                gi = n.generators.index[n.generators.carrier.eq(f"water {q} supply")]
                if not len(gi) or not np.allclose(n.generators.loc[gi, "marginal_cost"], 0):
                    raise ValueError(f"{path}: missing water supply or nonzero bookkeeping cost")
                qrows = rows[rows.quantity.eq(q)] if len(rows) else rows
                capped = avail["enable"] and avail.get(f"constrain_{q}", True)
                required = len(gi) * len(set(n.snapshots.month)) if capped else 0
                if len(qrows) != required:
                    raise ValueError(f"{path}: expected {required} {q} constraints, got {len(qrows)}")
                if capped:
                    # Check the actual embedded limits against this run's own
                    # source file, never the last file left in shared resources.
                    horizon = water_config(n)["wildcards"]["horizon"]
                    water_dir = Path("resources") / cfg["run"]["prefix"] / name / "water"
                    potential = water_dir / f"potentials_{q}_{horizon}.csv"
                    source = pd.read_csv(potential, index_col=0)
                    source.columns = source.columns.astype(int)
                    if water.get("methodology_version", 0) >= 5:
                        table_path = water_dir / f"budget_{horizon}.csv"
                        provenance = n.meta.get("water_input_provenance", {})
                        if hashlib.sha256(table_path.read_bytes()).hexdigest() != provenance.get("table_sha256"):
                            raise ValueError(f"{path}: model-ready budget SHA256 disagrees with saved provenance")
                        long_source = read_budget_table(table_path, q, list(source.index), avail)
                        if not np.allclose(long_source, source.reindex(long_source.index), rtol=1e-12, atol=1e-6):
                            raise ValueError(f"{path}: model-ready budget and wide view disagree")
                    for m in range(1, 13):
                        embedded = n.generators.loc[gi, f"water_{q}_limit_{m}"]
                        locations = n.generators.loc[gi, "bus"].map(n.buses.location)
                        if not np.allclose(embedded, source.loc[locations, m], rtol=1e-9, atol=1e-5):
                            raise ValueError(f"{path}: {q} limits disagree with {potential}")
                    tolerance = 1.0 + qrows.limit.abs() * 1e-6
                    if (qrows.used - qrows.limit > tolerance).any():
                        raise ValueError(f"{path}: water constraint violation")
                use = _monthly_water_use(n, q)
                total = float(use.sum().sum())
                csv = root / "csvs" / f"water_by_tech_{path.stem.removeprefix('solved_')}.csv"
                reported = pd.read_csv(csv, index_col=0)[q].sum()
                if not np.isclose(total, reported, rtol=1e-7, atol=1):
                    raise ValueError(f"{path}: {q} summary {reported} differs from constraint accounting {total}")
                summary[f"{q}_Mm3"] = total / 1e6
                summary[f"{q}_EU_Mm3"] = float(use.get("EU", pd.Series(dtype=float)).sum()) / 1e6
                summary[f"{q}_constraint_rows"] = len(qrows)
                baseline_cols = [f"water_{q}_baseline_{m}" for m in range(1, 13)]
                baseline = float(n.generators.loc[gi, baseline_cols].sum().sum()) if set(baseline_cols).issubset(n.generators) else 0.
                summary[f"{q}_baseline_Mm3"] = baseline / 1e6
                summary[f"{q}_increment_Mm3"] = (total - baseline) / 1e6
            records.append(summary)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    args = parser.parse_args()
    for record in validate(args.config):
        print(json.dumps(record))
