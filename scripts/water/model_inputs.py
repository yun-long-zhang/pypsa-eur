# SPDX-License-Identifier: MIT
"""Read and validate the model-ready monthly water budget table."""
import numpy as np
import pandas as pd

QUANTITIES = ("withdrawal", "consumption")


def quantity_fields(spec=None):
    """One pressure-field mapping shared by preprocessing and model validation."""
    defaults = {"withdrawal": "bws", "consumption": "bwd"}
    if spec is None:
        return defaults
    if isinstance(spec, str):
        spec = {q: spec for q in QUANTITIES}
    if not isinstance(spec, dict):
        raise ValueError("competition_field must be bws/bwd or a quantity mapping")
    out = {}
    for q in QUANTITIES:
        other = "consumption" if q == "withdrawal" else "withdrawal"
        field = spec.get(q)
        if field is None:
            field = spec.get(other) or defaults[q]
        if field not in ("bws", "bwd"):
            raise ValueError(f"competition_field[{q}] must be bws or bwd, got {field!r}")
        out[q] = field
    return out


def read_budget_table(path, quantity, nodes, availability=None):
    """Require a complete node × quantity × month table, with explicit units.

    This is the optimisation interface. Raw Aqueduct ratios and runoff are
    never interpreted as budgets by the network builder.
    """
    frame = pd.read_csv(path)
    keys = ["node", "quantity", "month"]
    required = {*keys, "budget_m3", "unit"}
    if not required.issubset(frame):
        raise ValueError(f"Water budget table requires {sorted(required)}: {path}")
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate node/quantity/month in water budget: {path}")
    if (not frame.quantity.isin(QUANTITIES).all()
            or not frame.month.isin(range(1, 13)).all()
            or not frame.unit.eq("m3/month").all()
            or not np.isfinite(frame.budget_m3).all()
            or frame.budget_m3.lt(0).any()):
        raise ValueError(f"Invalid water budget values, keys or units: {path}")
    expected = pd.MultiIndex.from_product([nodes, QUANTITIES, range(1, 13)], names=keys)
    if len(expected.difference(pd.MultiIndex.from_frame(frame[keys]))):
        raise ValueError(f"Incomplete water budget: all nodes, both quantities and 12 months are required: {path}")
    if availability and availability.get("data_source") == "cwatm":
        cw = availability.get("cwatm", {}) or {}
        years = tuple(int(y) for y in cw.get("years", (2036, 2065)))
        expected_values = {
            "data_source": "cwatm",
            "scenario": cw.get("ssp", "SSP126"),
            "cwatm_years": f"{years[0]}-{years[1]}",
            "gcm_statistic": cw.get("gcm_statistic", "median"),
            "environmental_flow_share": float(availability.get("environmental_flow_share", 0.6)),
            "energy_sector_share": float(availability.get("energy_sector_share", 1.0)),
        }
        for key, value in expected_values.items():
            if key not in frame:
                raise ValueError(f"Water budget lacks scenario provenance {key}: {path}")
            matches = (np.isclose(frame[key], value).all()
                       if isinstance(value, float) else frame[key].astype(str).eq(str(value)).all())
            if not matches:
                raise ValueError(f"Water budget {key} differs from requested configuration: {path}")
        if quantity == "consumption" and availability.get("constrain_consumption", True):
            raise ValueError(f"CwatM budget has no consumption data; consumption must not be constrained: {path}")
    elif availability:
        # A scenario must not silently reuse a table made with another EF,
        # climate pathway or pressure mapping.
        for key in ("scenario", "reference_scenario", "environmental_flow_share",
                    "energy_sector_share", "stress_cap", "stress_exponent", "include_other_sector_demand",
                    "pressure_method"):
            if key not in availability:
                continue
            if key not in frame:
                raise ValueError(f"Water budget lacks scenario provenance {key}: {path}")
            value = availability[key]
            matches = (np.isclose(frame[key], value).all()
                       if isinstance(value, (int, float)) else frame[key].eq(value).all())
            if not matches:
                raise ValueError(f"Water budget {key} differs from requested configuration: {path}")
        fields = quantity_fields(availability.get("competition_field"))
        for q in QUANTITIES:
            expected_field = fields[q]
            if "pressure_field" not in frame or not frame.loc[frame.quantity.eq(q), "pressure_field"].eq(expected_field).all():
                raise ValueError(f"Water budget pressure field differs for {q}: {path}")
    return (frame[frame.quantity.eq(quantity)].pivot(index="node", columns="month", values="budget_m3")
            .reindex(index=nodes, columns=range(1, 13)))


def deep_update_config(config, scenario_config):
    """Recursively apply a scenario override to a config dict (in place)."""
    for k, v in scenario_config.items():
        if isinstance(v, dict) and k in config and isinstance(config[k], dict):
            deep_update_config(config[k], v)
        else:
            config[k] = v
    return config
