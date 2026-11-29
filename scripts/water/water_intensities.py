# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Read the editable water-intensity workbook and resolve low/average/high.

The active configuration points to data/water/parameters/water_intensities.xlsx.
Every quantity has three explicit values; spreadsheet input has no hidden
percentage fallback. Units and physical quantity pairs are validated before
building water ports. Lazy openpyxl imports preserve legacy config support.

Saved networks freeze parameter values, source annotations and the workbook
SHA256. Analysis uses those snapshots, never a modified present-day workbook.
Legacy archived configs with embedded coefficients retain their original
resolution rules, including their explicitly declared sensitivity magnitude.
"""

if __package__:
    from ._bootstrap import REPO  # noqa: F401
else:
    from _bootstrap import REPO  # noqa: F401

import copy
import logging
import math
import hashlib
import io
from pathlib import Path
from scripts.water.tracking import water_config

logger = logging.getLogger(__name__)

LEVELS = ("low", "average", "high")

# Tables of scalar int-tensities understood by `add_water_tracking`, so the
# resolver cannot silently miss one.
_DIRECT_TABLES = ("withdrawal", "consumption")
_FUEL_TABLES = ("withdrawal", "consumption")

GROUP_UNITS = {
    "technology": "m3/MWh_output",
    "fuel_input_based": "m3/MWh_output",
    "existing_generators": "m3/MWh_electricity",
    "carbon_capture": "m3/tCO2",
    "carbon_capture_override": "m3/tCO2",
    "pv_cleaning": "m3/MWh_electricity",
    "pv_construction": "m3/MWh_electricity",
    "pv_dismantling": "m3/MWh_electricity",
}
VALUE_COLUMNS = [f"{q}_{level}" for q in _DIRECT_TABLES for level in LEVELS]


def _expected_unit(group, technology):
    return "m3/tCO2" if group == "technology" and technology == "DAC" else GROUP_UNITS.get(group)


def intensity_path(value):
    """Resolve model paths relative to the checkout, independently of cwd."""
    path = Path(value)
    return path if path.is_absolute() else REPO / path


def _sheet_records(book, name, required):
    if name not in book.sheetnames:
        raise ValueError(f"Water intensity workbook is missing sheet {name!r}")
    rows = list(book[name].values)
    if not rows:
        raise ValueError(f"Empty water intensity sheet: {name}")
    headers = list(rows[0])
    if len(headers) != len(set(headers)) or not set(required).issubset(headers):
        raise ValueError(f"Sheet {name} requires unique columns {required}")
    return [dict(zip(headers, row)) for row in rows[1:] if any(v is not None for v in row)]


def read_intensity_workbook(path):
    """Read explicit low/average/high coefficients, preserving source provenance.

    Values must be populated numbers; there is no implicit ±30% fallback for
    Excel inputs. Cross-quantity consistency is checked for the selected level
    by the resolver so the known invalid high endpoint does not prevent average
    or low runs. Reference-only water footprints are not model coefficients.
    """
    import openpyxl
    path = intensity_path(path)
    payload = path.read_bytes()
    book = openpyxl.load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    try:
        rows = _sheet_records(book, "intensities", ["group", "technology", "unit", *VALUE_COLUMNS])
        catalog = _sheet_records(book, "catalog", ["group", "technology", "unit"])
        keys = [(row["group"], row["technology"]) for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate group/technology in intensity workbook")
        processes = [row["technology"] for row in rows if row["group"] in ("technology", "fuel_input_based")]
        if len(processes) != len(set(processes)):
            raise ValueError("A process technology cannot occur in both technology and fuel_input_based groups")
        missing = {(r["group"], r["technology"]) for r in catalog}.difference(keys)
        if missing:
            raise ValueError(f"Missing registered water-intensity rows: {sorted(missing)}")
        if not rows:
            raise ValueError("Water intensity table has no data")
        parameters = {"withdrawal": {}, "consumption": {}, "fuel_input_based": {q: {} for q in _DIRECT_TABLES},
            "existing_generators": {}, "carbon_capture": {"intensity": {}, "by_carrier": {}},
            "pv_cleaning": {}, "sensitivity": {"magnitude": 0., "ranges": {}, "existing_generators": {},
                "carbon_capture": {}, "pv_cleaning": {}}}
        singletons = {}
        for row in rows:
            group, tech = row["group"], row["technology"]
            if group not in GROUP_UNITS or row["unit"] != _expected_unit(group, tech) or not isinstance(tech, str) or not tech.strip():
                raise ValueError(f"Invalid group, technology or unit: {group}/{tech}")
            for q in _DIRECT_TABLES:
                values = [row[f"{q}_{level}"] for level in LEVELS]
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
                    raise ValueError(f"{group}/{tech}/{q}: fill all three cells with finite nonnegative numbers; save/recalculate Excel formulas first")
                if not values[0] <= values[1] <= values[2]:
                    raise ValueError(f"{group}/{tech}/{q}: require low <= average <= high")
                spec = dict(zip(LEVELS, map(float, values)))
                if group in ("technology", "fuel_input_based"):
                    target = parameters if group == "technology" else parameters[group]
                    target[q][tech] = spec["average"]
                    parameters["sensitivity"]["ranges"].setdefault(tech, {})[q] = spec
                elif group == "existing_generators":
                    parameters[group].setdefault(tech, {})[q] = spec["average"]
                    parameters["sensitivity"][group].setdefault(tech, {})[q] = spec
                elif group == "carbon_capture":
                    parameters[group]["intensity"][q] = spec["average"]
                    parameters["sensitivity"][group][q] = spec
                elif group == "carbon_capture_override":
                    parameters["carbon_capture"]["by_carrier"].setdefault(tech, {})[q] = spec
                else:
                    key = {"pv_cleaning": "base_intensity", "pv_construction": "construction_intensity",
                           "pv_dismantling": "dismantling_intensity"}[group]
                    if q == "consumption":
                        key = key.replace("intensity", "consumption_intensity")
                    parameters["pv_cleaning"][key] = spec["average"]
                    parameters["sensitivity"]["pv_cleaning"][key] = spec
            if group in ("carbon_capture", "pv_cleaning", "pv_construction", "pv_dismantling"):
                singletons[group] = singletons.get(group, 0) + 1
        if any(singletons.get(group) != 1 for group in ("carbon_capture", "pv_cleaning", "pv_construction", "pv_dismantling")):
            raise ValueError("Workbook needs exactly one default capture row and one row for each PV water component")
        factors = _sheet_records(book, "pv_country_factors", ["country", "factor"])
        country = {}
        for row in factors:
            key, value = row["country"], row["factor"]
            if (key in country or not isinstance(key, str) or (key != "default" and (len(key) != 2 or key != key.upper()))
                    or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid/duplicate PV country factor: {key}/{value}")
            country[key] = float(value)
        if "default" not in country:
            raise ValueError("PV factors require an explicit default row")
        parameters["pv_cleaning"]["country_factor"] = country
    finally:
        book.close()
    metadata_rows = [{k: v if isinstance(v, (str, int, float, bool, type(None))) else str(v)
                      for k, v in row.items()} for row in rows]
    return {"schema_version": 1, "source": {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()},
            "parameters": parameters, "data_rows": metadata_rows,
            "pv_factor_rows": [{"country": row["country"], "factor": float(row["factor"]),
                                "notes": str(row.get("notes") or "")} for row in factors]}


def hydrate_water_intensities(water_cfg, *, snapshot=None):
    """Expand the workbook (or an archived snapshot) into the existing API.

    Legacy saved configs with embedded coefficients remain self-contained.
    Snapshot reads never consult a possibly edited present-day workbook.
    """
    cfg = copy.deepcopy(water_cfg)
    snapshot = snapshot or cfg.get("_intensity_snapshot")
    if snapshot is None and cfg.get("intensity_file"):
        inline = [key for key in ("withdrawal", "consumption", "fuel_input_based", "existing_generators") if cfg.get(key)]
        inline += ["carbon_capture.intensity"] if cfg.get("carbon_capture", {}).get("intensity") else []
        inline += ["pv_cleaning.base_intensity"] if "base_intensity" in cfg.get("pv_cleaning", {}) else []
        if inline:
            raise ValueError(f"Excel intensity_file and inline coefficients are ambiguous: {inline}. Edit the workbook only.")
        snapshot = read_intensity_workbook(cfg["intensity_file"])
    if snapshot is None:
        return cfg
    if snapshot.get("schema_version") != 1 or "parameters" not in snapshot:
        raise ValueError("Unsupported frozen water-intensity snapshot")
    parameters = copy.deepcopy(snapshot["parameters"])
    for key in ("withdrawal", "consumption", "fuel_input_based", "existing_generators"):
        cfg[key] = parameters[key]
    for key in ("carbon_capture", "pv_cleaning"):
        cfg.setdefault(key, {}).update(parameters[key])
    cfg.setdefault("sensitivity", {}).update(parameters["sensitivity"])
    cfg["_intensity_snapshot"] = copy.deepcopy(snapshot)
    return cfg


def validate_intensity_source(n, water_cfg):
    """Refuse to optimise stale coefficients after the Excel file was edited."""
    if not water_cfg.get("enable", False) or not water_cfg.get("intensity_file"):
        return
    source = n.meta.get("water_intensity_snapshot", {}).get("source", {})
    actual = hashlib.sha256(intensity_path(water_cfg["intensity_file"]).read_bytes()).hexdigest()
    if source.get("sha256") != actual:
        raise ValueError("Water intensity workbook changed or was not frozen in this network. Rebuild prepare_sector_network before solving.")
    prepared_level = water_config(n).get("sector", {}).get("water", {}).get("sensitivity", {}).get("level", "average")
    requested_level = water_cfg.get("sensitivity", {}).get("level", "average")
    if str(prepared_level).lower() != str(requested_level).lower():
        raise ValueError("Water intensity level changed. Rebuild prepare_sector_network before solving.")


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


def resolve_water_intensities(water_cfg, *, snapshot=None):
    """
    Return a copy of ``sector.water`` with intensities resolved for the level.

    The returned dict is structurally identical to the input, so the rest of
    ``add_water_tracking`` is unchanged; only the numeric values differ.
    """
    water_cfg = hydrate_water_intensities(water_cfg, snapshot=snapshot)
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
    if cfg.get("renewables", {}).get("enable_renewables", False):
        raise ValueError("renewables.enable_renewables is not implemented in the water constraints; "
                         "hydropower evaporation requires a separate basin-specific treatment")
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
            container[tech] = _pick(spec, level, container[tech], magnitude)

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
        for key in ("base_consumption_intensity", "construction_intensity", "construction_consumption_intensity",
                    "dismantling_intensity", "dismantling_consumption_intensity"):
            if key in pv:
                pv[key] = _pick((sens.get("pv_cleaning") or {}).get(key), level, pv[key], 0.)

    # 5) carbon-capture water, charged per tonne of CO2 captured
    cc_int = (cfg.get("carbon_capture") or {}).get("intensity") or {}
    cc_sens = sens.get("carbon_capture") or {}
    for qty in ("withdrawal", "consumption"):
        if qty in cc_int:
            cc_int[qty] = _pick(cc_sens.get(qty), level, cc_int[qty], magnitude)
    for values in (cfg.get("carbon_capture", {}).get("by_carrier") or {}).values():
        for qty in ("withdrawal", "consumption"):
            if isinstance(values.get(qty), dict):
                values[qty] = _pick(values[qty], level, 0., 0.)

    # A CC twin retains the parent's process-water demand; capture-island
    # water is separate. Resolve the parent first so uncertainty is coherent.
    for twin, parent in (cfg.get("process_intensity_inheritance") or {}).items():
        for qty in ("withdrawal", "consumption"):
            if parent not in cfg.get(qty, {}):
                raise ValueError(f"Water intensity parent {parent!r} missing for {twin!r}")
            if twin not in cfg[qty]:
                cfg[qty][twin] = cfg[qty][parent]
    for label, tables in (("technology", cfg), ("fuel_input_based", fuel)):
        wd, cs = tables.get("withdrawal", {}), tables.get("consumption", {})
        for tech in set(wd) | set(cs):
            a, b = float(wd.get(tech, 0.)), float(cs.get(tech, 0.))
            if not 0 <= b <= a or not all(map(math.isfinite, (a, b))):
                raise ValueError(f"Water {label} {tech!r} ({level}): require 0 <= consumption <= withdrawal; got {b}, {a}. Supply paired literature values.")
    pairs = {f"existing generator {tech}": values for tech, values in existing.items()}
    pairs["carbon capture"] = cc_int
    for tech, overrides in (cfg.get("carbon_capture", {}).get("by_carrier") or {}).items():
        pairs[f"capture override {tech}"] = {**cc_int, **overrides}
    for label, values in pairs.items():
        a, b = float(values.get("withdrawal", 0.)), float(values.get("consumption", 0.))
        if not all(map(math.isfinite, (a, b))) or not 0 <= b <= a:
            raise ValueError(f"Water {label}: require finite 0 <= consumption <= withdrawal; got {b}, {a}")
    if pv:
        for key in ("base_intensity", "construction_intensity", "dismantling_intensity"):
            if pv.get(key.replace("intensity", "consumption_intensity"), pv.get(key, 0.)) > pv.get(key, 0.):
                raise ValueError(f"PV {key}: consumption intensity exceeds withdrawal")
        a, b = float(pv.get("withdraw_share", 1.)), float(pv.get("consumption_share", 1.))
        if not all(map(math.isfinite, (a, b))) or not 0 <= b <= a:
            raise ValueError("PV cleaning shares require finite 0 <= consumption_share <= withdraw_share")
        coefficients = [pv.get("base_intensity", 0.), *(pv.get("country_factor") or {}).values()]
        if any(not math.isfinite(float(v)) or float(v) < 0 for v in coefficients):
            raise ValueError("PV cleaning intensity and country factors must be finite and nonnegative")
    return cfg


def export_legacy_workbook(water_cfg, output, *, source_notes=""):
    """One-time migration; preserve literal endpoints, including flagged pairs."""
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill, Protection
    from openpyxl.worksheet.table import Table, TableStyleInfo
    if water_cfg.get("intensity_file"):
        raise ValueError("Export expects a legacy configuration with embedded coefficients")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite the editable parameter workbook: {output}")
    cfg = copy.deepcopy(water_cfg)
    sens = cfg.get("sensitivity", {})
    magnitude = float(sens.get("magnitude", 0.))
    rows = []

    def add(group, tech, bases, specs=None, note=""):
        row = dict(group=group, technology=tech, unit=_expected_unit(group, tech))
        for q in _DIRECT_TABLES:
            spec = (specs or {}).get(q)
            for level in LEVELS:
                row[f"{q}_{level}"] = _pick(spec, level, bases.get(q, 0.), magnitude)
            row[f"{q}_range_basis"] = "原配置显式区间" if spec else f"原模型假设 ±{magnitude:.0%}；非文献极值"
        row.update(source="原 config/config_water.yaml；原始注释见 source_notes", notes=note)
        rows.append(row)

    for group in ("technology", "fuel_input_based"):
        tables = cfg if group == "technology" else cfg.get(group, {})
        for tech in sorted(set(tables.get("withdrawal", {})) | set(tables.get("consumption", {}))):
            add(group, tech, {q: tables.get(q, {}).get(tech, 0.) for q in _DIRECT_TABLES},
                sens.get("ranges", {}).get(tech), "过程用水；CC 工艺另加捕集岛用水" if "CC" in tech else "")
    for twin, parent in cfg.get("process_intensity_inheritance", {}).items():
        if twin not in cfg.get("withdrawal", {}) and twin not in cfg.get("consumption", {}):
            add("technology", twin, {q: cfg[q][parent] for q in _DIRECT_TABLES},
                sens.get("ranges", {}).get(parent), f"迁移时展开原继承：{parent}；修改后请同时检查 CC/非 CC 的工艺假设")
    for tech, values in cfg.get("existing_generators", {}).items():
        add("existing_generators", tech, values, sens.get("existing_generators", {}).get(tech))
    add("carbon_capture", "CO2 captured", cfg.get("carbon_capture", {}).get("intensity", {}),
        sens.get("carbon_capture"), "每吨实际捕集 CO2；不含主工艺冷却")
    for tech, overrides in cfg.get("carbon_capture", {}).get("by_carrier", {}).items():
        specs = {q: {level: overrides.get(q, _pick(sens.get("carbon_capture", {}).get(q), level,
                    cfg["carbon_capture"]["intensity"].get(q, 0.), magnitude)) for level in LEVELS} for q in _DIRECT_TABLES}
        add("carbon_capture_override", tech, {}, specs)
    pv = cfg.get("pv_cleaning", {})
    base = pv.get("base_intensity", 0.)
    pv_spec = sens.get("pv_cleaning", {}).get("base_intensity")
    add("pv_cleaning", "solar cleaning base", {q: base for q in _DIRECT_TABLES},
        {q: pv_spec for q in _DIRECT_TABLES}, "国家倍率另见 pv_country_factors；不含建设拆除")
    for group, key, default in (("pv_construction", "construction_intensity", .0178),
                                 ("pv_dismantling", "dismantling_intensity", .0010)):
        value = float(pv.get(key, default))
        add(group, group.removeprefix("pv_"), {q: value for q in _DIRECT_TABLES},
            {q: {level: value for level in LEVELS} for q in _DIRECT_TABLES},
            "默认关闭；保留原模型可选附加项，其生命周期单位/摊销口径需另行确认")
    book = openpyxl.Workbook()
    readme = book.active; readme.title = "README"
    instructions = [
        ("用途", "唯一模型水强度输入；修改 intensities 的数值列，保存后重新执行 Snakemake。"),
        ("选择", "config 中 sensitivity.level=low/average/high，对应最低/中间/最高；中间值不是自动算术平均。"),
        ("主表", "一行一个 group/technology，六列为取水和耗水的三种水平；前三列是模型标识，请保留。"),
        ("范围", "range_basis 标出原文献/配置显式区间，或原模型 ±30% 假设；后者不能称作实测极值。"),
        ("检查", "每种数量需 low<=average<=high；所选水平必须 consumption<=withdrawal。不得留空/填文字。"),
        ("已知问题", "CCGT high 耗水大于取水，原值保留并标红；high 运行会拒绝，需补充合法成对数据。"),
        ("默认水平", "average 数值保持迁移前模型不变；Excel 公式须在 Excel 中重算并保存缓存值后再运行。"),
        ("PV", "pv_country_factors 是情景倍率，不是实测频率。PV 基础强度乘倍率和 config 中份额。"),
        ("CC", "每条 CC 行是过程冷却；carbon_capture 是额外捕集岛；不要把捕集岛用水重复加进 CC 行。"),
        ("参考表", "reference_only 不参与当前优化；水电蒸发需要独立流域研究，不能直接启用。"),
        ("追溯", "catalog 保存必需技术标识，source_notes 保存迁移前注释。模型保存读取值和 SHA256 快照。"),
        ("历史结果", "修改本表不会改变旧网络保存的用水系数；分析使用历史快照。"),
    ]
    readme.append(["项目", "说明"])
    for row in instructions: readme.append(row)
    sheet = book.create_sheet("intensities")
    headers = ["group", "technology", "unit", *VALUE_COLUMNS, "withdrawal_range_basis", "consumption_range_basis", "source", "notes"]
    sheet.append(headers)
    for row in rows: sheet.append([row.get(key, "") for key in headers])
    table = Table(displayName="WaterIntensities", ref=sheet.dimensions)
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    sheet.add_table(table)
    factors = book.create_sheet("pv_country_factors"); factors.append(["country", "factor", "notes"])
    for country, value in pv.get("country_factor", {"default": 1.}).items():
        factors.append([country, value, "原配置情景倍率；非实测清洗频率"])
    catalog = book.create_sheet("catalog"); catalog.append(["group", "technology", "unit"])
    for row in rows: catalog.append([row[k] for k in ("group", "technology", "unit")])
    catalog.sheet_state = "hidden"
    reference = book.create_sheet("reference_only")
    reference.append(["technology", "withdrawal", "consumption", "unit", "model_use", "notes"])
    for tech, value in cfg.get("renewables", {}).get("consumption", {}).items():
        reference.append([tech, None, value, "m3/MWh", False, "原点估计；缺少匹配取水数据；不参与当前约束"])
    once = cfg.get("renewables", {}).get("nuclear_once_through", {})
    if once: reference.append(["nuclear_once_through", once.get("withdrawal"), once.get("consumption"), "m3/MWh_electricity", False, "参考冷却制度；未作为当前既有核电份额"])
    notes = book.create_sheet("source_notes"); notes.append(["line", "original_config_text_not_model_input"])
    for i, line in enumerate(source_notes.splitlines(), 1): notes.append([i, line])
    for ws in book:
        ws.freeze_panes = "D2" if ws.title == "intensities" else "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF"); cell.fill = PatternFill("solid", fgColor="245A81")
        for col in ws.columns:
            length = min(68, max(16, max(len(str(c.value or "")) for c in col[:40]) + 2))
            ws.column_dimensions[col[0].column_letter].width = length
        for cells in ws.iter_rows(min_row=2):
            for cell in cells: cell.alignment = Alignment(vertical="top", wrap_text=True)
    readme.column_dimensions["B"].width = 110
    for i, row in enumerate(rows, 2):
        for j in range(4, 10):
            cell = sheet.cell(i, j); cell.number_format = "0.000000000"; cell.font = Font(color="0000AA")
            cell.fill = PatternFill("solid", fgColor="FFF2CC"); cell.protection = Protection(locked=False)
        for level in LEVELS:
            if row[f"consumption_{level}"] > row[f"withdrawal_{level}"]:
                for key in (f"withdrawal_{level}", f"consumption_{level}"):
                    sheet.cell(i, headers.index(key)+1).fill = PatternFill("solid", fgColor="FFC7CE")
    output.parent.mkdir(parents=True, exist_ok=True)
    book.save(output)
    return output


def main():
    import argparse
    import json
    import yaml
    parser = argparse.ArgumentParser(description="Read/check water intensity Excel inputs or migrate an embedded legacy config")
    parser.add_argument("--config", type=Path, default=REPO / "config/config_water.yaml")
    parser.add_argument("--level", choices=LEVELS, help="override the configured level for validation")
    parser.add_argument("--export-legacy-config", type=Path, help="one-time import; refuses to overwrite an existing workbook")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.export_legacy_config:
        if not args.output: parser.error("--output is required with --export-legacy-config")
        text = args.export_legacy_config.read_text()
        cfg = yaml.safe_load(text)
        path = export_legacy_workbook(cfg["sector"]["water"], args.output, source_notes=text)
        print(path)
        return
    water = yaml.safe_load(args.config.read_text())["sector"]["water"]
    if args.level: water.setdefault("sensitivity", {})["level"] = args.level
    resolved = resolve_water_intensities(water)
    print(json.dumps(dict(level=resolved.get("sensitivity", {}).get("level", "average"),
        source=resolved.get("_intensity_snapshot", {}).get("source"),
        process_technologies=len(resolved.get("withdrawal", {})),
        existing_technologies=len(resolved.get("existing_generators", {}))), indent=2))


__all__ = ["LEVELS", "resolve_water_intensities", "hydrate_water_intensities", "read_intensity_workbook"]


if __name__ == "__main__":
    main()
