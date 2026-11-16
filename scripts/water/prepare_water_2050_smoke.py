# SPDX-License-Identifier: MIT
"""Generate matched coarse 2050 capped/uncapped tests for either water accounting mode."""

if __package__:
    from ._bootstrap import REPO, STUDY
else:
    from _bootstrap import REPO, STUDY
import argparse
import json
from pathlib import Path

import yaml


def prepare(master, baseline, output, resolution="168h", sequestration=140, prefix=None,
            accounting=None):
    cfg = yaml.safe_load(master.read_text())
    version = cfg["sector"]["water"].get("methodology_version", 3)
    avail = cfg["sector"]["water"]["availability"]
    accounting = accounting or avail.get("accounting", "total")
    if accounting not in ("total", "incremental"):
        raise ValueError("Expected total or incremental water accounting")
    if accounting == "incremental":
        provenance = json.loads(baseline.with_suffix(".json").read_text())
        if not provenance.get("diagnostic_only") or provenance.get("baseline_year") != 2020:
            raise ValueError("Expected an explicitly diagnostic 2020 baseline")
        if str(provenance.get("resolution_sector", "")).lower() != resolution.lower():
            raise ValueError("2020 and 2050 coarse resolutions must match")
        source_version = provenance.get("water", {}).get("methodology_version", 3)
        if source_version != version:
            raise ValueError(f"Baseline methodology v{source_version} does not match model v{version}; rebuild the reference")
        avail["baseline_file"] = str(baseline)
    family = "stock2020" if accounting == "incremental" else "total"
    prefix = prefix or f"water_v{version}_{family}_smoke_" + resolution.lower()
    scenario_file = output.with_name("scenarios_" + output.name.removeprefix("config_"))
    cfg["run"].update(prefix=prefix, name="all", scenarios={"enable": True, "file": str(scenario_file)})
    for name in ("snapshot_weightings_", "time_aggregation"):
        if name not in cfg["run"]["shared_resources"]["exclude"]:
            cfg["run"]["shared_resources"]["exclude"].append(name)
    cfg["clustering"]["temporal"]["resolution_sector"] = resolution
    cfg["solving"]["options"]["noisy_costs"] = False
    avail.update(accounting=accounting, diagnostic_only=True)
    cases = {
        f"ef50_{sequestration}": {"sector": {"co2_sequestration_potential": {2050: sequestration}}},
        f"nocap_{sequestration}": {"sector": {"co2_sequestration_potential": {2050: sequestration},
                                              "water": {"availability": {"enable": False}}}},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    scenario_file.write_text(yaml.safe_dump(cases, sort_keys=False))
    output.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=Path("config/config_water.yaml"))
    parser.add_argument("--baseline", type=Path, default=Path("resources/water/baselines/diagnostics/stock_2020_s_39_168h_v4.csv"))
    parser.add_argument("--output", type=Path, help="defaults to a versioned path for the selected accounting mode")
    parser.add_argument("--resolution", default="168h")
    parser.add_argument("--sequestration", type=int, default=140)
    parser.add_argument("--prefix", help="isolated result/resource prefix")
    parser.add_argument("--accounting", choices=("total", "incremental"),
                        help="defaults to the master configuration")
    args = parser.parse_args()
    if args.output is None:
        master = yaml.safe_load(args.master.read_text())
        mode = args.accounting or master["sector"]["water"]["availability"].get("accounting", "total")
        version = master["sector"]["water"].get("methodology_version", 3)
        family = "smoke" if mode == "incremental" else "total"
        args.output = Path(f"config/water_sensitivity/config_water_2050_{family}_v{version}_{args.resolution.lower()}.yaml")
    prepare(args.master, args.baseline, args.output, args.resolution, args.sequestration,
            args.prefix, args.accounting)
