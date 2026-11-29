# SPDX-License-Identifier: MIT
"""Read and persist fixed monthly reference water use for incremental caps."""

if __package__:
    from ._bootstrap import REPO  # noqa: F401
else:
    from _bootstrap import REPO  # noqa: F401
import numpy as np
import pandas as pd
import json
from pathlib import Path


def attach_water_baseline(n, availability, path=None, intensity_level=None, methodology_version=None, intensity_sha256=None):
    """Store reference m3/month on supply generators, independently of dispatch.

    The long CSV must contain every (node, quantity, month) explicitly, including
    zero rows. This function never guesses missing baseline values.
    """
    mode = availability.get("accounting", "total")
    if mode not in ("total", "incremental"):
        raise ValueError("water.availability.accounting must be total or incremental")
    if mode == "total":
        for col in n.generators.filter(regex=r"^water_(withdrawal|consumption)_baseline_\d+$"):
            n.generators[col] = 0.0
        return
    path = path or availability.get("baseline_file")
    if not path:
        raise ValueError("Incremental water accounting requires a fixed baseline_file")
    provenance = Path(path).with_suffix(".json")
    if intensity_sha256 is not None:
        if not provenance.is_file() or json.loads(provenance.read_text()).get("intensity_source_sha256") != intensity_sha256:
            raise ValueError("Frozen water baseline was not produced with this Excel intensity dataset; rebuild/export the matching reference")
    if provenance.is_file():
        metadata = json.loads(provenance.read_text())
        if metadata.get("diagnostic_only", False) and not availability.get("diagnostic_only", False):
            raise ValueError("Diagnostic water baseline requires availability.diagnostic_only=true")
        source_level = metadata.get("intensity_level", metadata.get("water", {}).get("sensitivity", {}).get("level"))
        if intensity_level is not None and source_level is not None and source_level != intensity_level:
            raise ValueError(f"Baseline intensity level {source_level} differs from scenario {intensity_level}")
        source_version = metadata.get("water", {}).get("methodology_version")
        if methodology_version is not None and source_version is not None and source_version != methodology_version:
            raise ValueError(f"Baseline methodology v{source_version} differs from model v{methodology_version}; rebuild the reference")
    frame = pd.read_csv(path)
    reference_year = availability.get("baseline_year")
    if reference_year is not None:
        if "baseline_year" not in frame or not frame.baseline_year.eq(int(reference_year)).all():
            raise ValueError(f"Water baseline must explicitly identify baseline_year={reference_year}")
    required = {"node", "quantity", "month", "baseline_m3"}
    if not required.issubset(frame):
        raise ValueError(f"Water baseline requires columns {sorted(required)}")
    if frame.duplicated(["node", "quantity", "month"]).any():
        raise ValueError("Duplicate node/quantity/month in water baseline")
    if (not frame.quantity.isin(["withdrawal", "consumption"]).all()
            or not frame.month.isin(range(1, 13)).all()
            or not np.isfinite(frame.baseline_m3).all()
            or frame.baseline_m3.lt(0).any()):
        raise ValueError("Water baseline needs finite nonnegative values and valid quantities/months")
    table = frame.set_index(["node", "quantity", "month"]).baseline_m3
    for quantity in ("withdrawal", "consumption"):
        gi = n.generators.index[n.generators.carrier.eq(f"water {quantity} supply")]
        loc = n.generators.loc[gi, "bus"].map(n.buses.location)
        for month in range(1, 13):
            keys = pd.MultiIndex.from_arrays([loc, [quantity] * len(gi), [month] * len(gi)])
            values = table.reindex(keys)
            if values.isna().any():
                raise ValueError(f"Missing {quantity} month {month} water baseline for {loc.tolist()}")
            n.generators.loc[gi, f"water_{quantity}_baseline_{month}"] = values.to_numpy()


def baseline_at(n, generator, quantity, month):
    """Return the persisted allowance; zero is the total-accounting legacy default."""
    col = f"water_{quantity}_baseline_{month}"
    if col not in n.generators:
        return 0.0
    value = float(n.generators.at[generator, col])
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"Invalid frozen water baseline for {generator}, month {month}")
    return value
