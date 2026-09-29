# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Compare water-use results across intensity-sensitivity runs (research extension).

Run the workflow once per sensitivity level (see
``analysis/water_sensitivity.py --generate``) and point this script at the
resulting run directories. It tabulates how the answer responds to the
intensity assumptions:

* total water consumption and withdrawal,
* water use per technology group,
* how many monthly/bus water constraints bind,
* the water shadow-price statistics (the scarcity signal).

Usage
-----
    python scripts/water_sensitivity_compare.py \
        low=results/water-low average=results/water-average \
        high=results/water-high \
        --output results/water_sensitivity_comparison.csv

Each ``label=path`` may be a scenario run directory (containing
``csvs/individual/``) or a glob/directory containing the water CSV outputs.
"""

import argparse
import glob
import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def _find(run, pattern):
    """Find a single water output file inside a run directory or glob."""
    p = Path(run)
    if p.is_file():
        return p
    candidates = []
    if p.is_dir():
        # direct directory, or the individual-csvs subdirectory
        candidates += [
            Path(run) / pattern,
            Path(run) / "csvs" / "individual" / pattern,
            Path(run) / "results" / pattern,
        ]
    candidates.append(Path(run))
    for c in candidates:
        hits = sorted(glob.glob(str(c)))
        if hits:
            return Path(hits[0])
    hits = sorted(glob.glob(f"{run}/**/{pattern}", recursive=True))
    return Path(hits[0]) if hits else None


def summarise_run(label, run_dir):
    """Collect the comparison metrics for one sensitivity level."""
    out = {"level": label, "run": str(run_dir)}

    by_tech = _find(run_dir, "water_by_tech_*.csv")
    long = _find(run_dir, "water_*_s_*.csv")
    by_node = _find(run_dir, "water_by_node_*.csv")
    shadow = _find(run_dir, "water_shadow_prices_*.csv")
    scarcity = _find(run_dir, "water_scarcity_summary_*.csv")
    readme = _find(run_dir, "water_README_*.txt")

    def pick(paths, exclude=()):
        for p in paths:
            if p and p.exists() and not any(e in p.name for e in exclude):
                return p
        return None

    long = pick([long], exclude=("by_tech", "by_node", "shadow", "scarcity"))

    for name, p in [
        ("by_tech", by_tech),
        ("by_node", by_node),
        ("long", long),
        ("shadow", shadow),
        ("scarcity", scarcity),
        ("readme", readme),
    ]:
        out[f"{name}_file"] = str(p) if p else None

    if by_tech and by_tech.exists():
        df = pd.read_csv(by_tech)
        for qty in ("withdrawal", "consumption"):
            if qty in df.columns:
                out[f"total_{qty}_Mm3"] = float(df[qty].sum()) / 1e6
                # largest contributors
                top = df.nlargest(5, qty)
                out[f"top_{qty}"] = "; ".join(
                    f"{r.technology}={r[qty] / 1e6:.1f}"
                    for _, r in top.iterrows()
                    if r[qty] > 0
                )
        out["n_technologies"] = int(
            (
                df[[c for c in ("withdrawal", "consumption") if c in df.columns]].sum(
                    axis=1
                )
                > 0
            ).sum()
        )

    if by_node and by_node.exists():
        df = pd.read_csv(by_node)
        for qty in ("withdrawal", "consumption"):
            cols = [c for c in df.columns if qty in c]
            if cols:
                out[f"n_nodes_{qty}"] = int((df[cols].sum(axis=1) > 0).sum())

    if shadow and shadow.exists():
        df = pd.read_csv(shadow)
        if "mu" in df.columns:
            out["shadow_rows"] = len(df)
            out["shadow_max_abs_mu"] = float(df["mu"].abs().max()) if len(df) else 0.0
            if "binding" in df.columns:
                out["shadow_binding_rows"] = int(df["binding"].sum())
            else:
                out["shadow_binding_rows"] = int((df["mu"].abs() > 1e-6).sum())
            if "utilisation" in df.columns and len(df):
                out["max_utilisation"] = float(df["utilisation"].max())
        if "bus" in df.columns and "mu" in df.columns:
            b = df[df["mu"].abs() > 1e-6]
            out["binding_buses"] = ", ".join(sorted(b["bus"].unique())[:10])

    if scarcity and scarcity.exists():
        df = pd.read_csv(scarcity)
        col = "binding_months" if "binding_months" in df.columns else None
        if col:
            out["buses_with_binding"] = int((df[col] > 0).sum())
            out["total_binding_months"] = int(df[col].sum())

    return out


def _level_key(label):
    m = re.match(r"^(low|average|high)", str(label).lower())
    if not m:
        return 1
    return {"low": 0, "average": 1, "high": 2}[m.group(1)]


def main():
    parser = argparse.ArgumentParser(
        description="Compare water results across intensity-sensitivity runs."
    )
    parser.add_argument(
        "runs",
        nargs="+",
        metavar="LABEL=RUNDIR",
        help="one or more label=run-directory pairs, e.g. low=results/water-low",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="results/water_sensitivity_comparison.csv",
        help="where to write the comparison table (CSV)",
    )
    parser.add_argument(
        "--technologies",
        action="store_true",
        help="also write a per-technology comparison table",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    rows, tech_frames = [], []
    for item in args.runs:
        if "=" not in item:
            parser.error(f"expected LABEL=RUNDIR, got '{item}'")
        label, run_dir = item.split("=", 1)
        logger.info("Reading water results for '%s' from %s", label, run_dir)
        rows.append(summarise_run(label, run_dir))

        p = _find(run_dir, "water_by_tech_*.csv")
        if p and p.exists():
            df = pd.read_csv(p)
            df.insert(0, "level", label)
            tech_frames.append(df)

    out = pd.DataFrame(rows)
    if "level" in out.columns:
        out = out.sort_values("level", key=lambda s: s.map(_level_key))

    # key metrics first, then the metadata
    first = [
        c
        for c in (
            "level",
            "total_withdrawal_Mm3",
            "total_consumption_Mm3",
            "shadow_binding_rows",
            "shadow_max_abs_mu",
            "max_utilisation",
            "buses_with_binding",
        )
        if c in out.columns
    ]
    out = out[first + [c for c in out.columns if c not in first]]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    logger.info("Wrote %s", args.output)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 50)
    print("\n=== WATER SENSITIVITY COMPARISON ===")
    print(out[first].to_string(index=False))

    if args.technologies and tech_frames:
        tech = pd.concat(tech_frames, ignore_index=True)
        path = Path(args.output).with_name(Path(args.output).stem + "_by_tech.csv")
        tech.to_csv(path, index=False)
        logger.info("Wrote %s", path)
        print("\n=== CONSUMPTION BY TECHNOLOGY (Mm3) ===")
        piv = tech.pivot_table(
            index="technology", columns="level", values="consumption", aggfunc="sum"
        )
        piv = (piv / 1e6).round(3)
        piv["spread"] = piv.max(axis=1) - piv.min(axis=1)
        print(piv.sort_values("spread", ascending=False).head(25).to_string())

    # quick narrative
    if {"total_consumption_Mm3", "level"} <= set(out.columns):
        c = out.set_index("level")["total_consumption_Mm3"]
        if {"low", "high"} <= set(c.index):
            lo, hi = float(c["low"]), float(c["high"])
            mid = float(c.get("average", (lo + hi) / 2))
            print(
                "\nTotal water consumption: "
                f"low {lo:.1f} | average {mid:.1f} | high {hi:.1f} Mm3/yr "
                f"({hi - lo:.1f} Mm3 spread, {100 * (hi - lo) / max(mid, 1e-9):.0f}% "
                "of the average)."
            )


if __name__ == "__main__":
    main()
