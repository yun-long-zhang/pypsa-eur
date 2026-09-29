# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Resolve the water-intensity uncertainty level into concrete coefficients.

This is the RUNTIME half of the water sensitivity machinery: it is imported by
``prepare_sector_network.py`` (inside ``add_water_tracking``) so that a network
can be BUILT at a chosen uncertainty level. It must therefore stay dependency
light -- only the standard library and ``yaml``-free logic.

The other half -- generating the per-level / per-variant config files that
select a level -- lives in ``analysis/water_sensitivity.py`` and imports
``resolve_water_intensities`` from here.

Convention
----------
``level: average`` MUST reproduce the values written literally under
``withdrawal`` / ``consumption`` / ``pv_cleaning`` / ``carbon_capture``. The
``low`` and ``high`` values live only under ``sensitivity`` so the main tables
stay directly readable against the literature.

Ranges for technologies WITHOUT an explicit entry under ``sensitivity.ranges``
fall back to a uniform proportional perturbation of +/- ``sensitivity.magnitude``.
"""

import copy
import logging

logger = logging.getLogger(__name__)

LEVELS = ("low", "average", "high")

# Tables of scalar int-tensities understood by `add_water_tracking`, so the
# resolver cannot silently miss one.
_DIRECT_TABLES = ("withdrawal", "consumption")
_FUEL_TABLES = ("withdrawal", "consumption")


def _pick(spec, level, base, magnitude):
    """
    Resolve one intensity.

    ``spec`` is either a dict of ``{low, average, high}`` (explicit literature
    range) or None/empty (no explicit range -> uniform perturbation).
    """
    base = float(base)
    if isinstance(spec, dict) and any(k in spec for k in LEVELS):
        if level not in spec:
            raise ValueError(
                f"Water sensitivity: level '{level}' missing from explicit "
                f"range {sorted(spec)}. Provide all of {list(LEVELS)}."
            )
        return float(spec[level])
    # no explicit range: fall back to the uniform proportional perturbation
    if level == "average" or not magnitude:
        return base
    factor = 1.0 + magnitude if level == "high" else 1.0 - magnitude
    return base * factor


def resolve_water_intensities(water_cfg):
    """
    Return a copy of ``sector.water`` with intensities resolved for the level.

    The returned dict is structurally identical to the input, so the rest of
    ``add_water_tracking`` is unchanged; only the numeric values differ.
    """
    sens = water_cfg.get("sensitivity") or {}
    level = str(sens.get("level", "average")).lower()
    if level not in LEVELS:
        raise ValueError(
            f"Water sensitivity: level must be one of {list(LEVELS)}, got '{level}'."
        )
    magnitude = float(sens.get("magnitude", 0.0))
    if not 0.0 <= magnitude < 1.0:
        raise ValueError(
            f"Water sensitivity: magnitude must be in [0, 1), got {magnitude}."
        )

    cfg = copy.deepcopy(water_cfg)
    ranges = sens.get("ranges") or {}

    def spec_for(table_name, tech):
        """Explicit range dict for a tech, if the user gave one."""
        entry = ranges.get(tech)
        if not isinstance(entry, dict):
            return None
        return entry.get(table_name)

    def resolve_container(container, table_name, explicit=None):
        """Resolve every intensity inside a {tech: value} table in place."""
        if not isinstance(container, dict):
            return
        for tech in list(container):
            spec = (
                explicit.get(tech)
                if explicit is not None
                else spec_for(table_name, tech)
            )
            try:
                container[tech] = _pick(spec, level, container[tech], magnitude)
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Water sensitivity: leaving %s.%s at %r (%s).",
                    table_name,
                    tech,
                    container[tech],
                    exc,
                )

    # 1) direct technology tables (withdrawal / consumption)
    for table_name in _DIRECT_TABLES:
        resolve_container(cfg.get(table_name), table_name)

    # 2) fuel-input-based tables (biomass / waste CHP and boilers)
    fuel = cfg.get("fuel_input_based") or {}
    for table_name in _FUEL_TABLES:
        resolve_container(fuel.get(table_name), table_name)

    # 3) existing (fixed) generators, e.g. nuclear
    existing = cfg.get("existing_generators") or {}
    for tech, table in existing.items():
        if not isinstance(table, dict):
            continue
        explicit = (sens.get("existing_generators") or {}).get(tech) or {}
        for qty in ("withdrawal", "consumption"):
            if qty not in table:
                continue
            spec = explicit.get(qty)
            table[qty] = _pick(spec, level, table[qty], magnitude)

    # 4) PV panel cleaning (single base intensity, scaled by country factor)
    pv = cfg.get("pv_cleaning") or {}
    if pv:
        spec = (sens.get("pv_cleaning") or {}).get("base_intensity")
        pv["base_intensity"] = _pick(
            spec, level, pv.get("base_intensity", 0.0), magnitude
        )

    # 5) carbon-capture water, charged per tonne of CO2 captured
    cc_int = (cfg.get("carbon_capture") or {}).get("intensity") or {}
    cc_sens = sens.get("carbon_capture") or {}
    for qty in ("withdrawal", "consumption"):
        if qty in cc_int:
            cc_int[qty] = _pick(cc_sens.get(qty), level, cc_int[qty], magnitude)

    return cfg


__all__ = ["LEVELS", "resolve_water_intensities"]
