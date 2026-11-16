# SPDX-License-Identifier: MIT
"""Compile an audited 2020 stock/activity/intensity dataset into a fixed water baseline.

Stock: node,technology,capacity_mw,year.
Activity: node,technology,month,output_mwh,year (all 12 months explicitly).
Intensity: node,technology,withdrawal,consumption [m3/MWh_output].
Nodes: node (all model water locations, including EU).
These are prepared inputs; this tool never invents utilisation hours or cooling shares.
"""

if __package__:
    from ._bootstrap import REPO, STUDY
else:
    from _bootstrap import REPO, STUDY
import argparse
import calendar
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compile_baseline(stock, activity, intensity, nodes):
    keys = ["node", "technology"]
    for name, frame in (("stock", stock), ("activity", activity)):
        if "year" not in frame or frame.empty or not frame.year.eq(2020).all():
            raise ValueError(f"{name} must identify year=2020 explicitly")
    if stock.duplicated(keys).any() or intensity.duplicated(keys).any():
        raise ValueError("Aggregate stock and intensity to one row per node/technology first")
    if activity.duplicated(keys + ["month"]).any() or not activity.month.isin(range(1, 13)).all():
        raise ValueError("Invalid or duplicate activity month")
    if len(set(nodes)) != len(nodes) or not set(stock.node).issubset(nodes):
        raise ValueError("Stock nodes must belong to the unique model water-node list")
    for frame, columns in ((stock, ["capacity_mw"]), (activity, ["output_mwh"]),
                           (intensity, ["withdrawal", "consumption"])):
        values = frame[columns].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Stock, activity and water intensity must be finite and nonnegative")
    if (intensity.consumption > intensity.withdrawal).any():
        raise ValueError("2020 consumption intensity cannot exceed withdrawal")
    index = pd.MultiIndex.from_product([stock.index, range(1, 13)], names=["asset", "month"])
    expected = stock.loc[index.get_level_values("asset"), keys].reset_index(drop=True)
    expected["month"] = index.get_level_values("month")
    merged = expected.merge(activity[keys + ["month", "output_mwh"]],
                            on=keys + ["month"], how="outer", indicator=True, validate="one_to_one")
    if not merged._merge.eq("both").all():
        raise ValueError("Activity must cover exactly the 2020 stock and all 12 months, including zeros")
    merged = merged.drop(columns="_merge").merge(stock[keys + ["capacity_mw"]], on=keys)
    merged = merged.merge(intensity[keys + ["withdrawal", "consumption"]], on=keys,
                           how="left", validate="many_to_one")
    if merged[["withdrawal", "consumption"]].isna().any(axis=None):
        raise ValueError("Missing 2020 intensity; no future or average coefficient is substituted")
    hours = merged.month.map(lambda m: calendar.monthrange(2020, int(m))[1] * 24)
    if (merged.output_mwh > merged.capacity_mw * hours + 1e-3).any():
        raise ValueError("2020 activity exceeds capacity times calendar hours; check power/output units")
    rows = []
    for quantity in ("withdrawal", "consumption"):
        volume = (merged.output_mwh * merged[quantity]).groupby([merged.node, merged.month]).sum()
        volume = volume.reindex(pd.MultiIndex.from_product([nodes, range(1, 13)], names=["node", "month"]), fill_value=0.)
        frame = volume.rename("baseline_m3").reset_index()
        frame["quantity"] = quantity
        frame["baseline_year"] = 2020
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)[["node", "quantity", "month", "baseline_m3", "baseline_year"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("stock", "activity", "intensity", "nodes", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = compile_baseline(pd.read_csv(args.stock), pd.read_csv(args.activity),
                               pd.read_csv(args.intensity), pd.read_csv(args.nodes).node.tolist())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    sources = {}
    for key in ("stock", "activity", "intensity", "nodes"):
        path = getattr(args, key)
        with path.open("rb") as stream:
            sources[key] = dict(path=str(path.resolve()), sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    args.output.with_suffix(".json").write_text(json.dumps(dict(
        baseline_year=2020, method="2020 output_mwh multiplied by 2020 m3/MWh_output intensity",
        sources=sources, covered_technologies=pd.read_csv(args.stock).technology.unique().tolist(),
        aqueduct_alignment="assumed correspondence to historical monthly pressure, not observed 2020 Aqueduct data"
    ), indent=2))
    print(f"Wrote {args.output}; no 2050 activity or assumed cooling shares used")
