# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Water uncertainty / sensitivity CONFIG GENERATION (research extension).

This is the CONFIG-GENERATION half of the water sensitivity machinery: it
writes the per-level and per-cap-variant PyPSA-Eur config files. The RUNTIME
half -- turning `sector.water.sensitivity.level` into concrete coefficients
while a network is being built -- lives in `scripts/water/water_intensities.py`,
because `prepare_sector_network.py` imports it and it must therefore stay in
the workflow's script directory.

Both halves select `sector.water.sensitivity.level`; active coefficients and
explicit intervals are read from the configured Excel workbook. Archived
inline YAML configs remain supported. The shared resolver is:

* `resolve_water_intensities()`  (scripts/water/water_intensities.py, runtime)
  resolves the `low` / `average` / `high` level into concrete intensities.

* this module writes config files that SELECT a level, plus the meta-variants
  that vary the AVAILABILITY side and which quantity is constrained.

Run with no flags to print the intensity sensitivity table.

Convention
----------
``level: average`` selects the workbook central-value columns. ``low`` and
``high`` select its other explicit columns; there is no automatic midpoint.

Only legacy inline configs use sensitivity.ranges and its percentage fallback.
Workbook range_basis annotations distinguish sourced and assumed intervals.
"""

if __package__:
    from ._bootstrap import REPO, STUDY
else:
    from _bootstrap import REPO, STUDY

import copy
import logging
import sys
from pathlib import Path

import yaml

# The runtime half lives in the workflow's script directory. Import it rather
# than duplicating it, so the two can never disagree on what a level means.
# (`_DIRECT_TABLES` / `_FUEL_TABLES` are redefined below as part of the
# availability-constant block, so they are deliberately not imported.)
from water.water_intensities import (  # noqa: E402
    LEVELS,
    resolve_water_intensities,
    hydrate_water_intensities,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# AVAILABILITY-SIDE (CAP) SENSITIVITY
#
# The `low/average/high` levels above perturb the INTENSITY tables, i.e. how
# much water each technology uses. This block perturbs the other side of the
# constraint: how much water is AVAILABLE. Those parameters are not resolved
# at run time -- they are baked into
# `resources/water_potentials_s_{clusters}_{planning_horizons}.csv` by
# `build_water_potentials.py` -- so every variant needs its own potentials file
# and its own `run.prefix` (the filename cannot carry a tag without touching
# the Snakemake wildcards).
#
# Parameter choices are deliberate and NOT a full cross product:
#
#   * environmental_flow_share (EF) -- the single biggest lever. Availability
#     is exactly linear in (1 - EF), so EF=0.50 vs 0.70 changes the resource by
#     a factor 5/3. Baseline 0.50 (see below), bounds 0.30 / 0.70.
#   * competition_field -- which Aqueduct stress field the cap is compared
#     against. `bws` = withdrawal / available, `bwd` = consumption / available.
#     These are the SAME quantities the model caps, so the default config pairs
#     them per quantity:
#         withdrawal  cap -> bws
#         consumption cap -> bwd
#     `bws >= bwd` always, so the withdrawal limit is the more conservative one.
#     A single field can be forced for both with `--avail-field` when a
#     deliberately conservative run is wanted.
#   * climate scenario -- fixed at `opt50` (SSP1-RCP2.6), self-consistent with
#     the net-zero energy scenario. Its effect is small: the 2050/2030 ratio
#     has a median of 1.02, which is why it is held fixed rather than scanned.
#
# The constraint group (`consumption` / `withdrawal` / `both`) selects WHICH cap
# is enforced, not which field is used, so it stays part of the run prefix.
# ---------------------------------------------------------------------

AVAIL_BASE_PREFIX = "water_avail"
AVAIL_GROUPS = ("consumption", "withdrawal", "both")
AVAIL_VARIANTS = ("ef30", "ef50", "ef70")

# constraint group -> (constrain_withdrawal, constrain_consumption)
AVAIL_MODE_FLAGS = {
    "consumption": (False, True),
    "withdrawal": (True, False),
    "both": (True, True),
}

# Per-quantity competition field, mirroring the config default.
DEFAULT_COMPETITION_FIELDS = {"withdrawal": "bws", "consumption": "bwd"}

# Gross-runoff scaling measured from actual builds at EF=0.50, climate opt50 /
# bau30. Availability is exactly linear in (1 - EF), so one anchor per field is
# enough to report the whole EF range without rebuilding anything.
EF_REFERENCE = 0.50
EF_AVAILABILITY_REFERENCE_KM3 = {
    "bws": 487.7,  # withdrawal / available (conservative)
    "bwd": 560.3,  # consumption / available (tighter definition of basin loss)
}
GROSS_RUNOFF_KM3 = 1333.5


# Paths (as nested key tuples) of every scalar water intensity understood by
# `add_water_tracking`, so the resolver cannot silently miss one.
_DIRECT_TABLES = ("withdrawal", "consumption")
_FUEL_TABLES = ("withdrawal", "consumption")


def sensitivity_table(water_cfg, levels=LEVELS):
    """Return a tidy DataFrame of every intensity for all requested levels."""
    import pandas as pd

    water_cfg = hydrate_water_intensities(water_cfg)

    rows = []
    fallback = set()

    for level in levels:
        variant = copy.deepcopy(water_cfg)
        variant["sensitivity"] = dict(water_cfg.get("sensitivity") or {})
        variant["sensitivity"]["level"] = level
        resolved = resolve_water_intensities(variant)
        sens = water_cfg.get("sensitivity") or {}
        explicit = sens.get("ranges") or {}

        def add(group, tech, qty, value, has_range):
            rows.append(
                {
                    "group": group,
                    "technology": tech,
                    "quantity": qty,
                    "level": level,
                    "intensity": value,
                    "explicit_range": has_range,
                }
            )
            if not has_range:
                fallback.add(f"{group}:{tech}:{qty}")

        for table_name in _DIRECT_TABLES:
            base = water_cfg.get(table_name) or {}
            for tech, v in (resolved.get(table_name) or {}).items():
                if tech not in base:
                    continue
                add(
                    "technology",
                    tech,
                    table_name,
                    v,
                    bool(explicit.get(tech, {}).get(table_name)),
                )

        fuel = water_cfg.get("fuel_input_based") or {}
        for table_name in _FUEL_TABLES:
            for tech in fuel.get(table_name) or {}:
                add(
                    "fuel_input_based",
                    tech,
                    table_name,
                    resolved["fuel_input_based"][table_name][tech],
                    bool(explicit.get(tech, {}).get(table_name)),
                )

        for tech, table in (resolved.get("existing_generators") or {}).items():
            for qty in ("withdrawal", "consumption"):
                if qty in table:
                    add(
                        "existing_generators",
                        tech,
                        qty,
                        table[qty],
                        bool(
                            (sens.get("existing_generators") or {})
                            .get(tech, {})
                            .get(qty)
                        ),
                    )

        pv = resolved.get("pv_cleaning") or {}
        if pv:
            add(
                "pv_cleaning",
                "solar (base)",
                "withdrawal",
                pv["base_intensity"],
                bool((sens.get("pv_cleaning") or {}).get("base_intensity")),
            )
            add(
                "pv_cleaning",
                "solar (base)",
                "consumption",
                pv.get("base_consumption_intensity", pv["base_intensity"]),
                bool((sens.get("pv_cleaning") or {}).get("base_intensity")),
            )

        cc = (resolved.get("carbon_capture") or {}).get("intensity") or {}
        for qty in ("withdrawal", "consumption"):
            if qty in cc:
                add(
                    "carbon_capture",
                    "CO2 captured",
                    qty,
                    cc[qty],
                    bool((sens.get("carbon_capture") or {}).get(qty)),
                )

    df = pd.DataFrame(rows)
    if df.empty:
        return df, []
    flag = (
        df.groupby(["group", "technology", "quantity"])["explicit_range"]
        .any()
        .rename("explicit_range")
        .reset_index()
    )
    wide = df.pivot_table(
        index=["group", "technology", "quantity"],
        columns="level",
        values="intensity",
    ).reset_index()
    wide.columns.name = None
    out = wide.merge(flag, on=["group", "technology", "quantity"], how="left")
    return out, sorted(fallback)


def _repo_relative(path, repo_root):
    """
    Express ``path`` relative to ``repo_root`` when possible.

    Snakemake resolves ``run.scenarios.file`` relative to the directory holding
    the Snakefile, NOT relative to the current working directory, so a path
    produced from a ``../`` invocation (e.g. running from ``scripts/``) would be
    misread. Store a repo-root-relative path instead.
    """
    p = Path(path)
    try:
        rel = p.resolve().relative_to(repo_root.resolve())
        return str(rel)
    except ValueError:
        return str(p.resolve())


def generate_variant_configs(
    base_config_path,
    out_dir,
    levels=LEVELS,
    run_prefix="water_sens",
    scenarios_file=None,
):
    """
    Write one ready-to-run PyPSA-Eur config per sensitivity level.

    The three levels must NOT share an output directory, otherwise they
    overwrite each other and the comparison silently reads the same run three
    times. Each generated config therefore sets ``run.prefix`` and gets its own
    scenario file whose entries carry the level override, so results end up in
    ``results/<run_prefix>/<scenario>-<level>/``.

    Parameters
    ----------
    base_config_path : str
        Master water config (e.g. ``config/config_water.yaml``); its
        ``sector.water.sensitivity.ranges`` hold the low/high values.
    out_dir : str
        Directory for the generated configs (created if missing).
    levels : sequence of str
        Levels to emit, e.g. ``('low','average','high')``.
    run_prefix : str
        Written to ``run.prefix`` so each level's results land in their own
        subdirectory. Use ``""`` to disable.
    scenarios_file : str, optional
        Existing scenario definitions (e.g. ``config/scenarios_water.yaml``).
        Each scenario is duplicated once per level with a ``-<level>`` suffix
        and the matching sensitivity override, so the whole low/average/high set
        runs from one snakemake invocation. When omitted, a single scenario per
        level named ``water-<level>`` is generated instead.

    Returns
    -------
    dict
        ``{level: config_path}``
    """
    base_path = Path(base_config_path)
    with open(base_path) as f:
        full = yaml.safe_load(f)

    repo_root = REPO
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if scenarios_file:
        with open(scenarios_file) as f:
            base_scen = yaml.safe_load(f) or {}
    else:
        base_scen = {"water": {}}

    run_cfg = dict(full.get("run") or {})
    run_cfg["prefix"] = run_prefix
    run_cfg["scenarios"] = dict(run_cfg.get("scenarios") or {})
    run_cfg["scenarios"]["enable"] = True
    full["run"] = run_cfg

    written = {}
    for level in levels:
        cfg = copy.deepcopy(full)

        # --- intensities: only the level changes -------------------------
        sens = copy.deepcopy(full["sector"]["water"].get("sensitivity") or {})
        sens["level"] = level
        cfg["sector"]["water"]["sensitivity"] = sens

        # --- per-level scenario file -------------------------------------
        scen_cfg = {}
        for scen_name, overrides in (base_scen or {}).items():
            new_name = f"{scen_name}-{level}"
            entry = copy.deepcopy(overrides) if isinstance(overrides, dict) else {}
            entry.setdefault("sector", {})
            entry["sector"].setdefault("water", {})
            entry["sector"]["water"]["sensitivity"] = {"level": level}
            scen_cfg[new_name] = entry

        stem = Path(scenarios_file).stem if scenarios_file else base_path.stem
        # Must NOT collide with the config filename below, otherwise this file
        # is immediately overwritten by the config write.
        scen_path = out / f"{stem}_scenarios_{level}.yaml"
        with open(scen_path, "w") as f:
            f.write(
                "# AUTOGENERATED -- do not edit.\n"
                f"# Water sensitivity level '{level}': one scenario per base "
                "scenario, with a '-%s' suffix.\n" % level
            )
            yaml.safe_dump(
                scen_cfg,
                f,
                sort_keys=False,
                default_flow_style=False,
                allow_unicode=True,
            )
        cfg["run"]["scenarios"]["file"] = _repo_relative(scen_path, repo_root)

        path = out / f"{base_path.stem}_{level}.yaml"
        header = (
            "# AUTOGENERATED -- do not edit.\n"
            f"# Water sensitivity variant '{level}' (from {base_path.name}).\n"
            "# Intensity tables are resolved at run time by\n"
            "# scripts/water/water_intensities.py::resolve_water_intensities, driven by\n"
            "# sector.water.sensitivity.level. 'average' reproduces the config\n"
            "# values exactly, so it is a valid baseline.\n"
            f"# Results are written under results/{run_prefix}/ so the levels do\n"
            "# not overwrite each other.\n"
            "# Regenerate with:\n"
            f"#   python scripts/water/water_sensitivity.py {base_path} {out_dir} "
            "--generate\n"
        )
        with open(path, "w") as f:
            f.write(header)
            yaml.safe_dump(
                cfg, f, sort_keys=False, default_flow_style=False, allow_unicode=True
            )
        written[level] = str(path)
        logger.info(
            "Wrote water sensitivity config for level '%s': %s (%d scenarios)",
            level,
            path,
            len(scen_cfg),
        )
    return written


def generate_counterfactual_config(base_config_path, out_dir,
                                   scenarios_file=None, level="high",
                                   prefix="water_nocap"):
    """
    Write a config that keeps water TRACKING but removes the monthly CAP.

    This is the counterfactual baseline needed to quantify what the water
    availability constraint actually does to the system. It sets
    ``sector.water.availability.enable: false``, which makes
    ``custom_extra_functionality`` return immediately, so no monthly water
    constraint ever enters the LP. Water buses, ports and the bookkeeping
    supply generators stay in place, so per-technology water use is still
    measurable -- and because bookkeeping water carries a flat
    ``supply_cost`` that is identical in both runs, the only difference in the
    objective is the constraint itself.

    ``level`` must match the level of the run it is compared against (default
    ``high``) so that the two runs differ in the cap and nothing else. Because
    ``prepare_sector_network``'s output path depends only on ``run.prefix``, a
    different prefix is used and the existing prepared network of that level is
    reused as-is.

    Returns the path of the generated config.
    """
    base_path = Path(base_config_path)
    with open(base_path) as f:
        full = yaml.safe_load(f)

    repo_root = REPO
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if scenarios_file:
        with open(scenarios_file) as f:
            base_scen = yaml.safe_load(f) or {}
    else:
        base_scen = {"water": {}}

    # --- keep the requested intensity level, drop the cap -------------------
    full["sector"]["water"].setdefault("sensitivity", {})
    full["sector"]["water"]["sensitivity"]["level"] = level
    full["sector"]["water"]["availability"]["enable"] = False
    full["sector"]["water"]["availability"]["shadow_prices"] = False

    run_cfg = dict(full.get("run") or {})
    run_cfg["prefix"] = prefix
    run_cfg["scenarios"] = dict(run_cfg.get("scenarios") or {})
    run_cfg["scenarios"]["enable"] = True
    full["run"] = run_cfg

    scen_cfg = {}
    for scen_name, overrides in (base_scen or {}).items():
        entry = copy.deepcopy(overrides) if isinstance(overrides, dict) else {}
        entry.setdefault("sector", {})
        entry["sector"].setdefault("water", {})
        entry["sector"]["water"]["sensitivity"] = {"level": level}
        # guarantee the counterfactual is cap-free even if the base scenario
        # file re-enables it
        entry["sector"]["water"]["availability"] = {"enable": False}
        scen_cfg[f"{scen_name}-nocap"] = entry

    stem = Path(scenarios_file).stem if scenarios_file else base_path.stem
    scen_path = out / f"{stem}_nocap.yaml"
    with open(scen_path, "w") as f:
        f.write(
            "# AUTOGENERATED -- do not edit.\n"
            "# Counterfactual: water tracking ON, monthly availability CAP OFF.\n"
        )
        yaml.safe_dump(scen_cfg, f, sort_keys=False,
                       default_flow_style=False, allow_unicode=True)
    full["run"]["scenarios"]["file"] = _repo_relative(scen_path, repo_root)

    path = out / f"{base_path.stem}_nocap.yaml"
    with open(path, "w") as f:
        f.write(
            "# AUTOGENERATED -- do not edit.\n"
            "# Water counterfactual: TRACKING enabled, monthly CAP disabled.\n"
            "# Use as the baseline against the capped runs to isolate the effect\n"
            "# of the water availability constraint.\n"
            f"# Intensities held at level '{level}' so this run differs from the\n"
            f"# capped '{level}' run in the cap ONLY.\n"
            f"# Results are written under results/{prefix}/.\n"
        )
        yaml.safe_dump(full, f, sort_keys=False, default_flow_style=False,
                       allow_unicode=True)
    logger.info("Wrote water counterfactual config (cap OFF, level '%s'): %s",
                level, path)
    return str(path)


# Canonical experiments for separating the two quantities. Order matters only
# for reporting; each entry is (mode-name, withdrawal?, consumption?).
CONSTRAINT_MODES = (
    ("consumption_only", False, True),
    ("withdrawal_only", True, False),
    ("both", True, True),
)


def availability_sensitivity_table(
    avail_cfg, group=None, base_ef=EF_REFERENCE, force_field=None
):
    """
    Availability [km^3/yr] as a function of the environmental-flow share.

    Availability is exactly linear in ``1 - EF`` (everything else is a
    multiplicative factor), so the whole range can be reported from one
    reference point per competition field without rebuilding anything. Each
    capped quantity carries its own field (and so its own anchor), and the table
    reports both.

    ``group`` is accepted for backwards compatibility but no longer changes the
    result: the field is chosen per quantity, not per constraint group.

    Returns
    -------
    (pandas.DataFrame, dict)
        The table (one row per EF in ``AVAIL_VARIANTS``) and the measured
        anchors used, for reporting.
    """
    import pandas as pd

    fields = dict(DEFAULT_COMPETITION_FIELDS)
    if force_field:
        fields = {q: force_field for q in fields}

    # The two quantities have different anchors, so report them side by side.
    # `available_km3_per_year` is the sum over the whole domain for that
    # quantity's own water budget.
    anchors = {q: EF_AVAILABILITY_REFERENCE_KM3[f] for q, f in fields.items()}
    total_anchor = sum(anchors.values())
    rows = []
    for name in AVAIL_VARIANTS:
        ef = int(name[2:]) / 100.0
        row = {
            "variant": name,
            "environmental_flow_share": ef,
            "retention": 1.0 - ef,
        }
        for quantity, field in fields.items():
            row[f"{quantity}_field"] = field
            row[f"{quantity}_km3_per_year"] = (
                anchors[quantity] / (1.0 - base_ef) * (1.0 - ef)
            )
        row["total_km3_per_year"] = total_anchor / (1.0 - base_ef) * (1.0 - ef)
        row["pct_of_gross_runoff"] = 100 * row["total_km3_per_year"] / GROSS_RUNOFF_KM3
        rows.append(row)
    return pd.DataFrame(rows), {
        "fields": fields,
        "anchors_km3": anchors,
        "ef": base_ef,
    }


def generate_availability_configs(
    base_config_path,
    out_dir,
    group,
    scenarios_file=None,
    prefix=None,
    base_ef=EF_REFERENCE,
    level="average",
    climate_scenario="opt50",
    climate_reference="bau30",
    force_field=None,
):
    """
    Write the availability-side (cap) sensitivity configs for one constraint group.

    The CAP side is baked into the water-potentials CSVs at build time, so each
    variant needs its own potentials files and therefore its own ``run.prefix``:
    the filename cannot carry a tag without rewriting the Snakemake wildcards,
    and with a shared ``resources/`` every variant would otherwise overwrite the
    last one.

    ``group`` is ``consumption``, ``withdrawal`` or ``both`` and selects WHICH
    cap is enforced:

      * ``consumption`` -> ``constrain_consumption: true`` only;
      * ``withdrawal``  -> ``constrain_withdrawal: true`` only;
      * ``both``        -> both constraints on.

    It no longer selects the competition field: each capped quantity is compared
    against the Aqueduct field built from that SAME quantity (withdrawal ->
    ``bws``, consumption -> ``bwd``). Pass ``force_field`` to override both with
    a single field for a deliberately conservative run.

    Returns
    -------
    dict
        variant name -> path of the written config.
    """
    base_path = Path(base_config_path)
    with open(base_path) as f:
        full = yaml.safe_load(f)

    if group not in AVAIL_GROUPS:
        raise ValueError(
            f"availability group must be one of {list(AVAIL_GROUPS)}, got {group!r}"
        )

    repo_root = REPO
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if scenarios_file:
        with open(scenarios_file) as f:
            base_scen = yaml.safe_load(f) or {}
    else:
        base_scen = {"water": {}}

    fields = dict(DEFAULT_COMPETITION_FIELDS)
    if force_field:
        fields = {q: force_field for q in fields}
    wd, cs = AVAIL_MODE_FLAGS[group]
    run_prefix = prefix or f"{AVAIL_BASE_PREFIX}_{group}"
    run_cfg = dict(full.get("run") or {})
    run_cfg["prefix"] = run_prefix
    run_cfg["scenarios"] = dict(run_cfg.get("scenarios") or {})
    run_cfg["scenarios"]["enable"] = True

    written = {}
    for name in AVAIL_VARIANTS:
        ef = int(name[2:]) / 100.0
        cfg = copy.deepcopy(full)
        cfg["run"] = dict(run_cfg)

        avail = cfg["sector"]["water"]["availability"]
        avail["enable"] = True
        avail["environmental_flow_share"] = ef
        avail["competition_field"] = dict(fields)
        avail["include_other_sector_demand"] = True
        # cap definition follows the group, so the group is self-contained
        avail["constrain_withdrawal"] = wd
        avail["constrain_consumption"] = cs
        avail["shadow_prices"] = True
        avail["scenario"] = climate_scenario
        avail["reference_scenario"] = climate_reference
        cfg["sector"]["water"]["sensitivity"]["level"] = level

        # scenario names carry the variant so the results land per-variant
        scen_cfg = {}
        for scen_name, overrides in (base_scen or {}).items():
            entry = copy.deepcopy(overrides) if isinstance(overrides, dict) else {}
            entry.setdefault("sector", {})
            entry["sector"]["water"] = {
                "sensitivity": {"level": level},
                "availability": {
                    "enable": True,
                    "environmental_flow_share": ef,
                    "competition_field": dict(fields),
                    "constrain_withdrawal": wd,
                    "constrain_consumption": cs,
                },
            }
            scen_cfg[f"{scen_name}-{name}"] = entry

        stem = Path(scenarios_file).stem if scenarios_file else base_path.stem
        scen_path = out / f"{stem}_avail_{group}_{name}.yaml"
        with open(scen_path, "w") as f:
            f.write(
                "# AUTOGENERATED -- do not edit.\n"
                f"# Availability variant '{name}': environmental_flow_share={ef:.2f}, "
                f"competition fields={fields}\n"
                f"# Constraint group '{group}': constrain_withdrawal={wd}, "
                f"constrain_consumption={cs}\n"
            )
            yaml.safe_dump(scen_cfg, f, sort_keys=False,
                           default_flow_style=False, allow_unicode=True)
        cfg["run"]["scenarios"]["file"] = _repo_relative(scen_path, repo_root)

        path = out / f"{base_path.stem}_avail_{group}_{name}.yaml"
        with open(path, "w") as f:
            f.write(
                "# AUTOGENERATED -- do not edit.\n"
                f"# Water AVAILABILITY (cap-side) variant: {name}\n"
                f"#   environmental_flow_share = {ef:.2f}   (retention {1 - ef:.2f})\n"
                f"#   competition_field        = {fields}"
                f"   (group '{group}')\n"
                f"#   climate scenario         = {climate_scenario}"
                f" (ref {climate_reference})\n"
                f"#   intensities held at '{level}'\n"
                "#\n"
                "# CAP-SIDE parameters are baked into the potentials CSV by\n"
                "# build_water_potentials, so this variant MUST be run under its\n"
                f"# own run.prefix ('{run_prefix}') -- a shared resources/ would\n"
                "# let the variants overwrite each other's potentials file.\n"
                f"# Results are written under results/{run_prefix}/.\n"
                "# Regenerate with:\n"
                f"#   python scripts/water/water_sensitivity.py {base_path} {out_dir} "
                f"--availability --avail-group {group}\n"
            )
            yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False,
                           allow_unicode=True)
        written[name] = str(path)
        logger.info("Wrote availability config '%s' (%s, EF=%.2f, fields=%s): %s",
                    name, group, ef, fields, path)
    return written


def generate_constraint_mode_configs(base_config_path, out_dir,
                                     scenarios_file=None, level="average",
                                     run_prefix="water_modes"):
    """
    Write one config per withdrawal/consumption constraint combination.

    The two quantities share the SAME monthly available volume, so they differ
    only through their intensities. Because withdrawal >= consumption for every
    technology, capping BOTH makes withdrawal binding and hides the consumption
    constraint entirely -- which is why the three runs are needed to see what
    each quantity actually does:

    * ``consumption_only`` -- water lost to the basin; the scarcity/ecological
      limit, and the one hydrologically comparable with the available volume.
    * ``withdrawal_only``  -- gross abstraction, mostly returned; the permitting
      / environmental-flow view.
    * ``both``             -- the default; withdrawal dominates.

    All three share the same intensities (``level``) so the ONLY difference is
    which constraint is added. The prepared network is identical across them
    because ``prepare_sector_network`` now attaches both limit-column sets
    unconditionally.

    Returns
    -------
    dict
        ``{mode: config_path}``
    """
    base_path = Path(base_config_path)
    with open(base_path) as f:
        full = yaml.safe_load(f)

    repo_root = REPO
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if scenarios_file:
        with open(scenarios_file) as f:
            base_scen = yaml.safe_load(f) or {}
    else:
        base_scen = {"water": {}}

    run_cfg = dict(full.get("run") or {})
    run_cfg["prefix"] = run_prefix
    run_cfg["scenarios"] = dict(run_cfg.get("scenarios") or {})
    run_cfg["scenarios"]["enable"] = True
    full["run"] = run_cfg

    written = {}
    for mode, wd, cs in CONSTRAINT_MODES:
        cfg = copy.deepcopy(full)

        sens = copy.deepcopy(full["sector"]["water"].get("sensitivity") or {})
        sens["level"] = level
        cfg["sector"]["water"]["sensitivity"] = sens

        # the actual experiment: which quantity gets a constraint
        avail = cfg["sector"]["water"]["availability"]
        avail["enable"] = True
        avail["constrain_withdrawal"] = wd
        avail["constrain_consumption"] = cs
        avail["shadow_prices"] = True

        scen_cfg = {}
        for scen_name, overrides in (base_scen or {}).items():
            entry = copy.deepcopy(overrides) if isinstance(overrides, dict) else {}
            entry.setdefault("sector", {})
            entry["sector"]["water"] = {
                "sensitivity": {"level": level},
                "availability": {
                    "enable": True,
                    "constrain_withdrawal": wd,
                    "constrain_consumption": cs,
                },
            }
            scen_cfg[f"{scen_name}-{mode}"] = entry

        stem = Path(scenarios_file).stem if scenarios_file else base_path.stem
        scen_path = out / f"{stem}_mode_{mode}.yaml"
        with open(scen_path, "w") as f:
            f.write(
                "# AUTOGENERATED -- do not edit.\n"
                f"# Water constraint mode '{mode}': "
                f"constrain_withdrawal={wd}, constrain_consumption={cs}\n"
            )
            yaml.safe_dump(scen_cfg, f, sort_keys=False,
                           default_flow_style=False, allow_unicode=True)
        cfg["run"]["scenarios"]["file"] = _repo_relative(scen_path, repo_root)

        path = out / f"{base_path.stem}_mode_{mode}.yaml"
        with open(path, "w") as f:
            f.write(
                "# AUTOGENERATED -- do not edit.\n"
                f"# Water constraint mode: {mode}\n"
                f"#   constrain_withdrawal  = {wd}\n"
                f"#   constrain_consumption = {cs}\n"
                f"# Intensities held at level '{level}' so the ONLY difference\n"
                "# between the mode configs is which constraint is added.\n"
                f"# Results go to results/{run_prefix}/<scenario>-{mode}/.\n"
                "# Regenerate with:\n"
                f"#   python scripts/water/water_sensitivity.py {base_path} {out_dir} "
                "--constraint-modes\n"
            )
            yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False,
                           allow_unicode=True)
        written[mode] = str(path)
        logger.info(
            "Wrote constraint-mode config '%s' (withdrawal=%s, consumption=%s): %s",
            mode, wd, cs, path,
        )
    return written


__all__ = [
    "LEVELS",
    "CONSTRAINT_MODES",
    "AVAIL_GROUPS",
    "AVAIL_VARIANTS",
    "resolve_water_intensities",
    "sensitivity_table",
    "generate_variant_configs",
    "generate_counterfactual_config",
    "generate_constraint_mode_configs",
    "generate_availability_configs",
    "availability_sensitivity_table",
]


def generate_research_suite(base_config_path, out_dir, scenarios_file):
    """Generate a versioned, one-factor-at-a-time suite from one master config.

    Historical outputs are kept intact. Only water potentials and the prepared
    sector network are isolated; expensive upstream inputs remain shared.
    """
    full = yaml.safe_load(Path(base_config_path).read_text())
    base_scenarios = yaml.safe_load(Path(scenarios_file).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    repo = REPO
    incremental = full["sector"]["water"]["availability"].get("accounting", "total") == "incremental"
    version = int(full["sector"]["water"].get("methodology_version", 3))
    run_prefix = f"water_v{version}_stock2020" if incremental else f"water_v{version}_total"
    cases = {
        "ef50": {},
        "ef30": {"environmental_flow_share": 0.3},
        "ef70": {"environmental_flow_share": 0.7},
        "low": {}, "high": {}, "nocap": {"enable": False},
        "consumption": {"constrain_withdrawal": False},
        "withdrawal": {"constrain_consumption": False},
        "climate_bau": {"scenario": "bau50", "reference_scenario": "bau30"},
        "climate_pes": {"scenario": "pes50", "reference_scenario": "pes30"},
        "stress100": {"stress_cap": 1.0},
    }
    written = {}
    for tag, overrides in cases.items():
        cfg = copy.deepcopy(full)
        water = cfg["sector"]["water"]
        water["methodology_version"] = version
        water["supply_cost"] = 0.0
        water["sensitivity"]["level"] = tag if tag in ("low", "high") else "average"
        if incremental and version >= 4 and tag in ("low", "high"):
            path = Path(water["availability"]["baseline_file"])
            water["availability"]["baseline_file"] = str(path.with_name(path.stem + f"_{tag}" + path.suffix))
        avail = water["availability"]
        avail.update(enable=True, environmental_flow_share=0.5,
                     constrain_withdrawal=True, constrain_consumption=True,
                     shadow_prices=True, scenario="opt50", reference_scenario="opt30",
                     competition_field=dict(DEFAULT_COMPETITION_FIELDS),
                     synthetic_fallback=False, stress_cap=0.99, stress_exponent=1.0)
        avail.update(overrides)
        if tag == "nocap":
            avail["shadow_prices"] = False
        cfg["run"]["prefix"] = run_prefix
        cfg["run"]["name"] = "all"
        cfg["run"]["shared_resources"] = {
            "policy": True,
            "exclude": ["water_potentials_",
                        "build_water_potentials_", "prepare_sector_network",
                        "networks/base_s_{clusters}_{opts}_{sector_opts}_{planning_horizons}.nc"],
        }
        scenarios = copy.deepcopy(base_scenarios)
        for entry in scenarios.values():
            # The master water block is authoritative for every experiment.
            entry.setdefault("sector", {})["water"] = copy.deepcopy(water)
        scenarios = {f"{name}-{tag}": entry for name, entry in scenarios.items()}
        scen_path = out / f"scenarios_water_{tag}.yaml"
        scen_path.write_text(yaml.safe_dump(scenarios, sort_keys=False))
        cfg["run"]["scenarios"] = {
            "enable": True, "file": _repo_relative(scen_path, repo)
        }
        path = out / f"config_water_{tag}.yaml"
        path.write_text("# Generated from config_water.yaml; historical results are preserved.\n"
                        + yaml.safe_dump(cfg, sort_keys=False))
        written[tag] = str(path)
    return written


def _main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect / generate the water-intensity sensitivity setup."
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="config/config_water.yaml",
        help="master water config (default: config/config_water.yaml)",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        default="config/water_sensitivity",
        help="directory for the generated per-level configs",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="write the per-level config files (otherwise only print the table)",
    )
    parser.add_argument(
        "--research-suite", action="store_true",
        help="generate the consistent v2 suite, including climate and stress-cap sensitivity",
    )
    parser.add_argument(
        "--levels",
        default=",".join(LEVELS),
        help="comma-separated levels to emit (default: low,average,high)",
    )
    parser.add_argument(
        "--run-prefix",
        default="water_sens",
        help="value written to run.prefix so each level gets its own results "
        "subdirectory (default: water_sens; use '' to disable)",
    )
    parser.add_argument(
        "--scenarios",
        default="config/scenarios_water.yaml",
        help="existing scenario file to duplicate per level "
        "(default: config/scenarios_water.yaml; '' for a bare one-scenario "
        "file)",
    )
    parser.add_argument(
        "--counterfactual",
        action="store_true",
        help="additionally emit a cap-free config (water tracking kept, monthly "
        "availability constraint disabled) as the baseline for quantifying the "
        "effect of the water constraint",
    )
    parser.add_argument(
        "--counterfactual-level",
        default="high",
        help="intensity level held constant in the counterfactual "
        "(default: high; must match the capped run it is compared with)",
    )
    parser.add_argument(
        "--constraint-modes",
        action="store_true",
        help="additionally emit one config per withdrawal/consumption "
        "constraint combination (consumption_only / withdrawal_only / both), "
        "to separate what each quantity actually constrains",
    )
    parser.add_argument(
        "--constraint-mode-level",
        default="average",
        help="intensity level held constant across the constraint-mode configs "
        "(default: average)",
    )
    parser.add_argument(
        "--availability",
        action="store_true",
        help="emit the availability-side (cap) sensitivity configs: "
        "environmental_flow_share 0.30/0.50/0.70 with the competition field "
        "matched to --avail-group",
    )
    parser.add_argument(
        "--avail-group",
        default="both",
        choices=list(AVAIL_GROUPS),
        help="which cap is enforced: 'consumption' only, 'withdrawal' only, or "
        "both (default: both). The competition field is NOT chosen here; each "
        "quantity is compared against the Aqueduct field built from that same "
        "quantity (withdrawal -> bws, consumption -> bwd)",
    )
    parser.add_argument(
        "--avail-field",
        default=None,
        choices=["bws", "bwd"],
        help="override both quantities with a single competition field "
        "(default: per-quantity, withdrawal=bws / consumption=bwd)",
    )
    parser.add_argument(
        "--avail-level",
        default="average",
        help="intensity level held constant across the availability variants "
        "(default: average)",
    )
    parser.add_argument(
        "--avail-climate",
        default="opt50",
        help="Aqueduct climate scenario held fixed (default: opt50, "
        "SSP1-RCP2.6, self-consistent with a net-zero energy scenario)",
    )
    parser.add_argument(
        "--avail-climate-reference",
        default="bau30",
        help="Aqueduct reference scenario for the climate factor "
        "(default: bau30)",
    )
    args = parser.parse_args()

    if args.research_suite:
        for tag, path in generate_research_suite(args.config, args.out_dir, args.scenarios).items():
            print(f"{tag}: {path}")
        return

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    with open(args.config) as f:
        full = yaml.safe_load(f)
    water = full["sector"]["water"]

    levels = tuple(x.strip() for x in args.levels.split(",") if x.strip())
    df, fallback = sensitivity_table(water, levels)

    import pandas as pd

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 300)
    print(
        "\n=== Water intensity sensitivity table "
        "(m3/MWh unless noted; PV/CC in m3/MWh, m3/tCO2) ==="
    )
    print(df.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(
        f"\n{len(df)} intensity entries; "
        f"{int(df['explicit_range'].sum())} with explicit three-level values; "
        "check the workbook range_basis columns for literature versus scenario assumptions."
    )
    if fallback:
        print(
            f"\n{len(fallback)} entries fall back to the uniform "
            f"+/-{water.get('sensitivity', {}).get('magnitude', 0)} "
            "perturbation (no explicit range yet):"
        )
        for name in fallback[:40]:
            print(f"  - {name}")
        if len(fallback) > 40:
            print(f"  ... and {len(fallback) - 40} more")

    if args.generate:
        # Resolve the scenario file against both the current directory and the
        # repository root, so the documented default works regardless of where
        # the command is launched from.
        scenarios = None
        if args.scenarios:
            cand = Path(args.scenarios)
            if not cand.is_absolute() and not cand.exists():
                repo_root = REPO
                alt = repo_root / args.scenarios
                if alt.exists():
                    cand = alt
            if cand.exists():
                scenarios = str(cand)
            else:
                logging.warning(
                    "Scenario file '%s' not found; generating a bare scenario "
                    "per level instead.",
                    args.scenarios,
                )
        written = generate_variant_configs(
            args.config,
            args.out_dir,
            levels,
            run_prefix=args.run_prefix,
            scenarios_file=scenarios,
        )
        print("\nGenerated configs:")
        for level, path in written.items():
            print(f"  {level:8s} -> {path}")
        print(
            "\nRun all levels (each config already points at its own "
            "per-level scenario file):"
        )
        for level, path in written.items():
            print(f"  snakemake --configfile {path} -c all")

        # Build the exact run directories the comparison should read, so the
        # hint cannot drift from the scenario naming.
        base_scen = {}
        if scenarios:
            with open(scenarios) as f:
                base_scen = yaml.safe_load(f) or {}
        if not base_scen:
            base_scen = {"water": {}}
        scen_names = list(base_scen)
        print(f"\nThen compare, e.g. for scenario '{scen_names[0]}':")
        runs = " ".join(
            f"{lv}=results/{args.run_prefix}/{scen_names[0]}-{lv}" for lv in written
        )
        print(
            f"  python scripts/water/water_sensitivity_compare.py \\\n      {runs} "
            "--technologies"
        )

    if args.counterfactual:
        scenarios = None
        if args.scenarios:
            cand = Path(args.scenarios)
            if not cand.is_absolute() and not cand.exists():
                alt = REPO / args.scenarios
                if alt.exists():
                    cand = alt
            if cand.exists():
                scenarios = str(cand)
        cf_level = args.counterfactual_level
        cf_prefix = f"water_nocap_{cf_level}"
        path = generate_counterfactual_config(
            args.config,
            args.out_dir,
            scenarios_file=scenarios,
            level=cf_level,
            prefix=cf_prefix,
        )
        scen_name = "9-yes-nonetwork-0-140-nopolicy"
        if scenarios:
            with open(scenarios) as f:
                names = list(yaml.safe_load(f) or {})
            if names:
                scen_name = names[0]
        print("\nCounterfactual (cap OFF) config:")
        print(f"  -> {path}")
        print(f"\nRun it:  snakemake --configfile {path} -c all")
        print("\nThen compare the capped vs uncapped system, holding the "
              f"intensities at level '{cf_level}':")
        print(
            "  python scripts/water/water_scenario_analysis.py \\\n"
            f"      capped=results/water_sens/{scen_name}-{cf_level} \\\n"
            f"      nocap=results/{cf_prefix}/{scen_name}-nocap"
        )

    if args.constraint_modes:
        scenarios = None
        if args.scenarios:
            cand = Path(args.scenarios)
            if not cand.is_absolute() and not cand.exists():
                alt = REPO / args.scenarios
                if alt.exists():
                    cand = alt
            if cand.exists():
                scenarios = str(cand)
        mode_level = args.constraint_mode_level
        mode_prefix = f"water_modes_{mode_level}"
        written = generate_constraint_mode_configs(
            args.config,
            args.out_dir,
            scenarios_file=scenarios,
            level=mode_level,
            run_prefix=mode_prefix,
        )
        scen_name = "9-yes-nonetwork-0-140-nopolicy"
        if scenarios:
            with open(scenarios) as f:
                names = list(yaml.safe_load(f) or {})
            if names:
                scen_name = names[0]

        print("\nConstraint-mode configs (same intensities, different caps):")
        for mode, path in written.items():
            print(f"  {mode:18s} -> {path}")
        print("\nRun all three (each writes to its own run directory):")
        for _, path in written.items():
            print(f"  snakemake --configfile {path} -c all")
        print("\nThen compare. `both` is the reference; `nocap` is the "
              "unconstrained baseline:")
        runs = " ".join(
            f"{mode}=results/{mode_prefix}/{scen_name}-{mode}"
            for mode in written
        )
        nocap = f"results/water_nocap_{mode_level}/{scen_name}-nocap"
        print(
            "  python scripts/water/water_scenario_analysis.py \\\n"
            f"      both=results/{mode_prefix}/{scen_name}-both \\\n"
            f"      nocap={nocap}"
        )
        print("  python scripts/water/water_scenario_analysis.py \\\n"
              f"      consumption_only="
              f"results/{mode_prefix}/{scen_name}-consumption_only \\\n"
              f"      withdrawal_only="
              f"results/{mode_prefix}/{scen_name}-withdrawal_only")
        print(f"\n  (all modes:  {runs})")

    if args.availability:
        avail_df, anchor = availability_sensitivity_table(
            water, args.avail_group, force_field=args.avail_field
        )
        print(
            "\n=== Water availability (cap-side) sensitivity "
            f"[cap: {args.avail_group}] ==="
        )
        print(avail_df.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
        print(
            "\nAvailability is linear in (1 - EF). Anchors measured at "
            f"EF={anchor['ef']:.2f}: "
            + ", ".join(
                f"{q}={v:.1f} km3/yr ({anchor['fields'][q]})"
                for q, v in anchor["anchors_km3"].items()
            )
            + f". Gross runoff {GROSS_RUNOFF_KM3:.1f} km3/yr."
        )

        scenarios = None
        if args.scenarios:
            cand = Path(args.scenarios)
            if not cand.is_absolute() and not cand.exists():
                alt = REPO / args.scenarios
                if alt.exists():
                    cand = alt
            if cand.exists():
                scenarios = str(cand)

        written = generate_availability_configs(
            args.config,
            args.out_dir,
            args.avail_group,
            scenarios_file=scenarios,
            level=args.avail_level,
            climate_scenario=args.avail_climate,
            climate_reference=args.avail_climate_reference,
            force_field=args.avail_field,
        )

        prefix = f"{AVAIL_BASE_PREFIX}_{args.avail_group}"
        print("\nAvailability configs (cap-side; EF varies, intensities fixed):")
        for name, path in written.items():
            print(f"  {name:8s} -> {path}")
        print(
            "\nIMPORTANT: each variant writes its own monthly potentials file "
            "for the SAME shared resources/ path, so run them ONE AT A TIME in "
            "the order below. Nothing later depends on these files."
        )
        for name, path in written.items():
            print(f"  snakemake --configfile {path} -c all")
            print(f"      # -> resources/water_potentials_s_39_2050.csv"
                  f"  (used by results/{prefix}/)")

        scen_name = "9-yes-nonetwork-0-140-nopolicy"
        if scenarios:
            with open(scenarios) as f:
                names = list(yaml.safe_load(f) or {})
            if names:
                scen_name = names[0]
        runs = " ".join(
            f"{name}=results/{prefix}/{scen_name}-{name}" for name in written
        )
        print("\nThen compare the three EF variants against each other:")
        print(
            "  python scripts/water/water_sensitivity_compare.py \\\n      "
            + runs
        )

    if args.availability and not (args.generate or args.counterfactual
                                  or args.constraint_modes):
        return


if __name__ == "__main__":
    _main()
