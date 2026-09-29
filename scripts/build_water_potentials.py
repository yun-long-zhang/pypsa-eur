# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Build per-node monthly water availability for the water-resource extension.

The output is a CSV with the model nodes as index and 12 monthly columns
(1..12), giving the fresh-water volume available for ENERGY use in that node and
month, in m^3/month. It is consumed by ``add_water_tracking`` (write monthly
limits onto the water-supply generators) and enforced in
``custom_extra_functionality`` (monthly consumption constraint).

Everything is derived from the model regions passed in as ``regions_onshore``
(via the ``{clusters}`` wildcard), so the script adapts automatically to any
node count (4, 5, 16, 39, 90, 128, ...). No hard-coded node names or counts.

Data sources
------------
Two independent sources are combined:

1. **ERA5 runoff** (``atlite`` cutout, the same climate data the model uses for
   hydro inflow) gives the *absolute* per-node monthly volume. Runoff in ERA5 is
   **local** grid-cell runoff, so summing over a node's cells gives the water
   generated within that node -- no upstream/downstream double counting.

2. **Aqueduct 4.0 future projections** (WRI) give the *relative* climate-change
   factor for the target year. The relevant field is ``{scenario}_ba_x_r`` =
   "Available blue water" [cm/year]. WRI's ``ba`` is the *transit* renewable
   water of a sub-basin (upstream consumption already removed), so nested
   sub-basins overlap and summing them double-counts. We therefore only use the
   **ratio** target/reference per node and never its absolute level.

   availability(node, month)
       = A_era5(node) * k_aqueduct(node) * f_era5(node, month)

   where A_era5 is the annual ERA5 volume, f_era5 the ERA5 monthly share
   (sums to 1) and k_aqueduct the Aqueduct target/reference ratio.

Before real data is available the workflow falls back to a synthetic
placeholder so the machinery can be exercised. DO NOT use placeholder results
in publications.
"""

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
from _helpers import configure_logging, set_scenario_config

logger = logging.getLogger(__name__)

MONTHS = list(range(1, 13))

# The two water quantities the model tracks and caps separately. Each gets its
# OWN monthly availability matrix, because "how much may be abstracted" and
# "how much may be lost to the basin" are genuinely different questions and are
# compared against the matching Aqueduct stress field (see real_availability).
QUANTITIES = ("withdrawal", "consumption")

# Equal-area CRS used for all area weights (LAEA Europe).
EQUAL_AREA_CRS = "EPSG:3035"

# HydroBASINS files ship the sub-basin area (km^2) in this column, and identify
# sub-basins with a Pfafstetter code. Aqueduct uses the same code but lower-case
# (``pfaf_id``) in its CSV exports.
HYBAS_AREA_COL = "SUB_AREA"
HYBAS_ID_COL = "PFAF_ID"
AQUEDUCT_ID_COL = "pfaf_id"

# Southern-European countries with a strong dry-summer regime (low summer
# availability). Used only for the synthetic placeholder.
MEDITERRANEAN = {
    "ES",
    "PT",
    "IT",
    "GR",
    "MT",
    "CY",
    "HR",
    "SI",
    "AL",
    "ME",
    "MK",
    "BA",
    "RS",
    "BG",
    "RO",
    "TR",
}

# Rough per-node annual freshwater availability placeholder [m^3/a].
# Order-of-magnitude anchor; replaced by real data. Scaled by country factors
# below. The value is deliberately GENEROUS so the synthetic placeholder does
# not render the model infeasible (the point is to exercise the constraint
# machinery, not to be realistic). Real data must replace this.
ANNUAL_AVAILABILITY_PER_POP = 15000.0  # m^3 per (thousand) capita per year

# Country-level multiplier (aridity / runoff differences). 1.0 = European mean.
COUNTRY_FACTOR = {
    "NO": 4.0,
    "SE": 3.0,
    "FI": 3.0,
    "IS": 5.0,
    "CH": 2.5,
    "AT": 2.5,
    "DE": 1.2,
    "FR": 1.3,
    "GB": 1.3,
    "IE": 1.6,
    "NL": 1.0,
    "BE": 0.9,
    "DK": 1.0,
    "PL": 0.9,
    "CZ": 1.0,
    "SK": 1.0,
    "HU": 0.8,
    "LT": 1.1,
    "LV": 1.3,
    "EE": 1.2,
    "ES": 0.6,
    "PT": 0.7,
    "IT": 0.7,
    "GR": 0.4,
    "MT": 0.1,
    "CY": 0.15,
    "HR": 0.9,
    "SI": 0.9,
    "AL": 0.8,
    "ME": 0.9,
    "MK": 0.6,
    "BA": 0.9,
    "RS": 0.7,
    "BG": 0.7,
    "RO": 0.8,
    "LU": 1.0,
    "XK": 0.7,
}


# =====================================================================
# Synthetic placeholder
# =====================================================================
def _monthly_profile(mediterranean: bool) -> np.ndarray:
    """Monthly share of annual availability (sums to 1)."""
    # continental: peak in spring (Mar-May), min in Sep-Oct
    continental = np.array(
        [1.15, 1.10, 1.20, 1.25, 1.20, 1.05, 0.85, 0.75, 0.70, 0.80, 0.95, 1.10]
    )
    if not mediterranean:
        return continental / continental.sum()
    # mediterranean: very dry summer, wet winter
    med = np.array([1.7, 1.5, 1.3, 1.0, 0.7, 0.4, 0.2, 0.2, 0.4, 0.9, 1.5, 1.7])
    return med / med.sum()


def synthetic_availability(nodes: pd.DataFrame) -> pd.DataFrame:
    """
    Build a synthetic per-node monthly availability placeholder.

    Parameters
    ----------
    nodes : pd.DataFrame
        Node table with columns ``total`` (population in thousands) and ``ct``
        (country code), indexed by node name.

    Returns
    -------
    pd.DataFrame
        Index = node, columns = 1..12, values = m^3/month.
    """
    shape = pd.DataFrame(index=nodes.index, columns=MONTHS, dtype=float)
    for node, row in nodes.iterrows():
        ct = str(row["ct"])
        annual = (
            ANNUAL_AVAILABILITY_PER_POP
            * float(row["total"])
            * COUNTRY_FACTOR.get(ct, 1.0)
        )
        profile = _monthly_profile(ct in MEDITERRANEAN)
        shape.loc[node, MONTHS] = annual * profile
    return shape


# =====================================================================
# Source 1: ERA5 runoff (absolute level + monthly shape)
# =====================================================================
def era5_monthly_availability(
    cutout_file: str, regions: gpd.GeoDataFrame
) -> pd.DataFrame:
    """
    Per-node monthly runoff volume [m^3/month] aggregated from an atlite cutout.

    The cutout's ``runoff`` is local runoff depth in metres. Multiplied by the
    grid-cell area and aggregated to the model regions via the indicatormatrix
    (which holds the area fraction of each grid cell inside each region), this
    yields the water locally generated in each node and month.

    Parameters
    ----------
    cutout_file : str
        Path to the atlite cutout (netCDF).
    regions : gpd.GeoDataFrame
        Model regions with a ``name`` column (the model node names). Any number
        of regions is supported.

    Returns
    -------
    pd.DataFrame
        Index = node name, columns = 1..12, values = m^3/month.
    """
    import atlite

    cutout = atlite.Cutout(cutout_file)
    grid = cutout.grid

    # Grid-cell area in m^2. cutout.grid is ordered exactly like
    # cutout.data[...].stack(spatial=("y", "x")); verified against the coords.
    area_m2 = grid.to_crs(EQUAL_AREA_CRS).geometry.area.to_numpy()

    # Local runoff summed per calendar month -> m per month, shape (month, y, x).
    da = cutout.data["runoff"]
    monthly = da.groupby("time.month").sum().compute()

    # Area fraction of each grid cell contained in each region (nregions, ncells).
    im = cutout.indicatormatrix(regions)
    if hasattr(im, "toarray"):
        im = im.toarray()

    out = np.zeros((len(regions), 12), dtype=float)
    for i, month in enumerate(monthly["month"].to_numpy()):
        cells = monthly.sel(month=month).stack(spatial=("y", "x")).to_numpy()
        out[:, i] = im @ (cells * area_m2)

    return pd.DataFrame(out, index=regions["name"].to_numpy(), columns=MONTHS)


# =====================================================================
# Source 2: Aqueduct 4.0 climate-change factor (relative only)
# =====================================================================
def _load_aqueduct_flux(
    aqueduct_file: str, scenario: str, hybas_file: str, ba_max: float
) -> gpd.GeoDataFrame:
    """
    Read one Aqueduct future scenario as a sub-basin GeoDataFrame [cm/year].

    Only the "available blue water" field (``{scenario}_ba_x_r``) is used. Values
    flagged as nodata (``-9999``) or severe scarcity (``9999``) are masked, as
    are physically implausible fluxes above ``ba_max`` (outlet sub-basins where
    the transit flux divided by the local area explodes).
    """
    col = f"{scenario}_ba_x_r"
    aq = pd.read_csv(aqueduct_file, usecols=[AQUEDUCT_ID_COL, col])
    aq = aq.drop_duplicates(AQUEDUCT_ID_COL).rename(columns={col: "ba"})
    aq["ba"] = aq["ba"].replace({9999: np.nan, -9999: np.nan})
    aq["ba"] = aq["ba"].where(aq["ba"] <= ba_max)

    hybas = gpd.read_file(
        hybas_file, columns=[HYBAS_ID_COL, HYBAS_AREA_COL, "geometry"]
    )
    return hybas.merge(aq, left_on=HYBAS_ID_COL, right_on=AQUEDUCT_ID_COL, how="left")


def _area_weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Area-weighted mean, ignoring NaN values. Returns NaN if nothing valid."""
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return np.nan
    return float(np.average(values[mask], weights=weights[mask]))


def aqueduct_climate_factor(
    regions: gpd.GeoDataFrame,
    aqueduct_file: str,
    hybas_file: str,
    scenario: str,
    reference: str,
    ba_max: float,
) -> pd.Series:
    """
    Per-node multiplier of available blue water, target vs reference scenario.

    Aqueduct's ``ba`` is the transit renewable water of a sub-basin and nested
    sub-basins overlap, so its absolute level cannot be summed to a node volume.
    We only use the *ratio* target/reference evaluated as an area-weighted mean
    over the sub-basins overlapping each node, which is overlap-free.

    Returns
    -------
    pd.Series
        Index = node name, values = dimensionless factor (NaN where unknown).
    """
    target = _load_aqueduct_flux(aqueduct_file, scenario, hybas_file, ba_max)
    ref = _load_aqueduct_flux(aqueduct_file, reference, hybas_file, ba_max)
    sub = target.rename(columns={"ba": "ba_target"})
    sub["ba_ref"] = ref["ba"].to_numpy()

    # Overlay in an equal-area CRS so the area weights are meaningful.
    reg = regions[["name", "geometry"]].to_crs(EQUAL_AREA_CRS)
    sub = sub.to_crs(EQUAL_AREA_CRS)
    overlay = gpd.overlay(reg, sub, how="intersection", keep_geom_type=True)
    overlay["_w"] = overlay.geometry.area

    def _ratio(d: pd.DataFrame) -> float:
        num = _area_weighted_mean(d["ba_target"].to_numpy(), d["_w"].to_numpy())
        den = _area_weighted_mean(d["ba_ref"].to_numpy(), d["_w"].to_numpy())
        return num / den if den else np.nan

    factor = overlay.groupby("name").apply(_ratio, include_groups=False)
    factor = factor.replace([np.inf, -np.inf], np.nan)
    return factor.reindex(regions["name"]).astype(float)


def aqueduct_monthly_stress(
    regions: gpd.GeoDataFrame,
    aqueduct_monthly_file: str,
    aqueduct_file: str,
    hybas_file: str,
    field: str,
    scenario: str,
    ba_max: float,
) -> pd.DataFrame:
    """
    Per-node monthly competition for water by all OTHER sectors (dimensionless).

    Aqueduct's ``bws_<month>_raw`` (baseline water stress) is
    ``withdrawal / available water`` and ``bwd_<month>_raw`` (water depletion) is
    ``consumption / available water``, both per month. They therefore directly
    measure the share of the available resource already claimed by agriculture,
    households and industry in that month, leaving ``1 - value`` for energy.

    Only the baseline (1970-2019) values are available per *month*, whereas the
    target year exists only as an annual value. We therefore keep the observed
    monthly *shape* and rescale it so the annual mean matches the target year's
    annual level (``{scenario}_ws_x_r`` or ``{scenario}_wd_x_r``). This keeps the
    seasonal structure while reflecting future scarcity.

    Parameters
    ----------
    field : str
        ``'bws'`` (gross withdrawal share; more conservative) or ``'bwd'``
        (net consumption share).

    Returns
    -------
    pd.DataFrame
        Index = node name, columns = 1..12, values clipped to [0, 0.99].
    """
    mcols = [f"{field}_{m:02d}_raw" for m in range(1, 13)]
    mon = pd.read_csv(aqueduct_monthly_file, usecols=[AQUEDUCT_ID_COL, *mcols])
    mon = mon.drop_duplicates(AQUEDUCT_ID_COL)
    mon[mcols] = mon[mcols].replace({9999: np.nan, -9999: np.nan})

    annual_col = f"{scenario}_{'ws' if field == 'bws' else 'wd'}_x_r"
    ann = pd.read_csv(aqueduct_file, usecols=[AQUEDUCT_ID_COL, annual_col])
    ann = ann.drop_duplicates(AQUEDUCT_ID_COL).rename(columns={annual_col: "annual"})
    ann["annual"] = ann["annual"].replace({9999: np.nan, -9999: np.nan})

    hybas = gpd.read_file(hybas_file, columns=[HYBAS_ID_COL, "geometry"])
    sub = hybas.merge(
        mon, left_on=HYBAS_ID_COL, right_on=AQUEDUCT_ID_COL, how="left"
    ).merge(ann, on=AQUEDUCT_ID_COL, how="left")

    reg = regions[["name", "geometry"]].to_crs(EQUAL_AREA_CRS)
    overlay = gpd.overlay(
        reg, sub.to_crs(EQUAL_AREA_CRS), how="intersection", keep_geom_type=True
    )
    overlay["_w"] = overlay.geometry.area

    def _wmean(d: pd.DataFrame, col: str) -> float:
        return _area_weighted_mean(d[col].to_numpy(float), d["_w"].to_numpy(float))

    out = pd.DataFrame(index=regions["name"])
    for m in range(1, 13):
        col = f"{field}_{m:02d}_raw"
        out[m] = overlay.groupby("name").apply(
            lambda d, c=col: _wmean(d, c), include_groups=False
        )
    out = out.reindex(regions["name"])

    # Rescale the baseline monthly shape to the target-year annual level.
    annual_level = (
        overlay.groupby("name")
        .apply(lambda d: _wmean(d, "annual"), include_groups=False)
        .reindex(regions["name"])
    )
    base_mean = out.mean(axis=1)
    scale = (annual_level / base_mean.replace(0.0, np.nan)).replace(
        [np.inf, -np.inf], np.nan
    )
    out = out.mul(scale, axis=0)

    # Fill any remaining gaps with the node's own median month, then 0 (no data).
    out = out.apply(lambda r: r.fillna(r.median()), axis=1).fillna(0.0)
    return out.clip(lower=0.0, upper=0.99)


# =====================================================================
# Assembly
# =====================================================================
def _normalise_competition_field(spec):
    """
    Normalise ``sector.water.availability.competition_field`` to a per-quantity dict.

    The two quantities the model caps correspond to the two Aqueduct stress
    fields, so the natural default pairs them:

    * WITHdrawal  is compared against ``bws`` = withdrawal / available;
    * CONSUMPTION is compared against ``bwd`` = consumption / available.

    Accepts either form:

    * a mapping ``{withdrawal: bws, consumption: bwd}`` (per-quantity, default);
    * a plain string (e.g. ``bws``), applied to BOTH quantities -- useful to
      force a single, conservative field everywhere.

    Returns
    -------
    dict
        ``{"withdrawal": <field>, "consumption": <field>}``.
    """
    if spec is None:
        return {"withdrawal": "bws", "consumption": "bwd"}
    if isinstance(spec, str):
        return {q: spec for q in QUANTITIES}
    if isinstance(spec, dict):
        out = {}
        for q in QUANTITIES:
            field = spec.get(q)
            if field is None:
                # fall back to the other quantity's field, then to the default
                other = "consumption" if q == "withdrawal" else "withdrawal"
                field = spec.get(other) or ("bws" if q == "withdrawal" else "bwd")
            if field not in ("bws", "bwd"):
                raise ValueError(
                    f"competition_field['{q}'] must be 'bws' or 'bwd', got {field!r}"
                )
            out[q] = field
        return out
    raise ValueError(
        "competition_field must be a string or a {withdrawal, consumption} mapping, "
        f"got {type(spec).__name__}"
    )


def real_availability(
    cutout_file: str,
    regions: gpd.GeoDataFrame,
    aqueduct_file: str,
    hybas_file: str,
    scenario: str,
    reference: str,
    ba_max: float,
    environmental_flow_share: float = 0.70,
    include_other_sector_demand: bool = True,
    aqueduct_monthly_file: str | None = None,
    competition_field: str | dict | None = None,
    energy_sector_share: float = 1.0,
    factor_bounds: tuple = (0.25, 4.0),
) -> dict:
    """
    Combine ERA5 level/shape with the Aqueduct scarcity terms, per capped quantity.

    ``availability(q, node, month) =
        (1 - EF) * energy_sector_share * A_era5 * k * f_era5 * (1 - ws_q)``

    where

    * ``A_era5``/``f_era5``  -- annual ERA5 runoff volume and its monthly share;
    * ``k``                 -- Aqueduct climate-change factor (target/reference);
    * ``EF``                -- environmental-flow reserve, i.e. the fraction of
      runoff that must stay in-stream for ecological status, navigation, etc.;
    * ``ws_q``              -- monthly share already claimed by OTHER sectors,
      measured in the SAME units as quantity ``q``;
    * ``energy_sector_share`` -- optional additional cap on the share of the
      remaining water the energy sector may take. ``1.0`` means "all water not
      needed in-stream and not claimed by others".

    Because ``ws_q`` varies by month, the resulting monthly profile is no longer
    proportional to runoff: dry months with high competing demand are squeezed
    hardest, which is what should make the constraint bind locally.

    Returns
    -------
    dict
        ``{"withdrawal": DataFrame, "consumption": DataFrame}``, each indexed by
        node with the 12 monthly columns. The two differ ONLY through their
        competition term, so the withdrawal cap is compared against the same
        quantity the ``bws`` field measures and the consumption cap against the
        ``bwd`` field -- comparing a cap on one quantity with a stress index
        built from the other would not be a like-for-like constraint.
    """
    era5 = era5_monthly_availability(cutout_file, regions)
    annual = era5[MONTHS].sum(axis=1)
    share = era5[MONTHS].div(annual.replace(0.0, np.nan), axis=0)

    factor = aqueduct_climate_factor(
        regions, aqueduct_file, hybas_file, scenario, reference, ba_max
    )
    lo, hi = factor_bounds
    factor = factor.clip(lower=lo, upper=hi)
    n_missing = int(factor.isna().sum())
    if n_missing:
        logger.warning(
            "No Aqueduct climate factor for %d/%d nodes; using 1.0 (pure ERA5).",
            n_missing,
            len(factor),
        )
    factor = factor.fillna(1.0)
    logger.info(
        "Aqueduct climate factor (%s / %s): min %.3f, median %.3f, max %.3f.",
        scenario,
        reference,
        factor.min(),
        factor.median(),
        factor.max(),
    )

    logger.info(
        "Environmental-flow reserve: %.0f%% of runoff left in-stream (retention %.2f).",
        100 * environmental_flow_share,
        1.0 - environmental_flow_share,
    )

    fields = _normalise_competition_field(competition_field)

    # availability(node, month)
    #   = f_era5(node, month) * A_era5(node) * k(node) * retention(node, month)
    # f_era5 is the ERA5 monthly share (sums to 1), so the annual total becomes
    # A_era5 * k * mean_month(retention): the dry, high-competition months are
    # squeezed hardest, which is what makes the constraint bind locally.
    annual_2d = pd.DataFrame(
        np.repeat(annual.to_numpy()[:, None], len(MONTHS), axis=1),
        index=annual.index,
        columns=MONTHS,
    )
    factor_2d = pd.DataFrame(
        np.repeat(factor.to_numpy()[:, None], len(MONTHS), axis=1),
        index=factor.index,
        columns=MONTHS,
    )

    out = {}
    for quantity, field in fields.items():
        # Monthly retention factor = (1 - EF) * (1 - competition) * energy share.
        retention = pd.DataFrame(
            1.0 - environmental_flow_share, index=regions["name"], columns=MONTHS
        )
        if include_other_sector_demand and aqueduct_monthly_file:
            stress = aqueduct_monthly_stress(
                regions,
                aqueduct_monthly_file,
                aqueduct_file,
                hybas_file,
                field,
                scenario,
                ba_max,
            )
            logger.info(
                "Other-sector competition for %s (%s, %s): monthly mean %.3f, "
                "max %.3f; %.0f%% of nodes exceed 40%% stress in at least one "
                "month.",
                quantity,
                field,
                scenario,
                float(stress.to_numpy().mean()),
                float(stress.to_numpy().max()),
                100 * float((stress.max(axis=1) > 0.4).mean()),
            )
            retention = retention * (1.0 - stress)
        else:
            logger.info(
                "Other-sector competition NOT applied "
                "(include_other_sector_demand=false)."
            )

        available = share * annual_2d * factor_2d * retention * energy_sector_share
        logger.info(
            "Water available for energy, %s basis: %.1f km^3/yr (from %.1f km^3/yr "
            "gross runoff; EF=%.2f, competition=%s, energy_sector_share=%.3f).",
            quantity,
            available.to_numpy().sum() / 1e9,
            annual.sum() / 1e9,
            environmental_flow_share,
            field if include_other_sector_demand else "off",
            energy_sector_share,
        )
        out[quantity] = available

    return out


def package_availability(
    source: str,
    nodes: pd.DataFrame,
    regions: gpd.GeoDataFrame,
    avail_cfg: dict,
) -> pd.DataFrame:
    """Build the availability table for the selected ``source``."""
    if source == "era5_aqueduct":
        hybas_level = int(avail_cfg.get("hybas_level", 6))
        hybas_file = avail_cfg["hybas_file"].format(level=hybas_level)
        out = real_availability(
            cutout_file=avail_cfg["cutout"],
            regions=regions,
            aqueduct_file=avail_cfg["aqueduct_file"],
            hybas_file=hybas_file,
            scenario=avail_cfg.get("scenario", "bau50"),
            reference=avail_cfg.get("reference_scenario", "bau30"),
            ba_max=float(avail_cfg.get("ba_max_cm_per_year", 2000.0)),
            environmental_flow_share=float(
                avail_cfg.get("environmental_flow_share", 0.70)
            ),
            include_other_sector_demand=bool(
                avail_cfg.get("include_other_sector_demand", True)
            ),
            aqueduct_monthly_file=avail_cfg.get("aqueduct_monthly_file"),
            competition_field=avail_cfg.get("competition_field"),
            energy_sector_share=float(avail_cfg.get("energy_sector_share", 1.0)),
        )
    elif source == "synthetic":
        # The synthetic placeholder has no competition term, so both quantities
        # get the same matrix; the return type is still normalised to a dict.
        out = {q: synthetic_availability(nodes) for q in QUANTITIES}
    else:
        raise ValueError(
            f"Unknown water.availability.data_source '{source}' "
            "(expected 'era5_aqueduct' or 'synthetic')."
        )

    available = {}
    for quantity in QUANTITIES:
        frame = out[quantity]
        # Align on the node index used by the model (from the pop layout). Nodes
        # missing in the source get zero availability rather than being dropped.
        missing = nodes.index.difference(frame.index)
        if len(missing):
            logger.warning(
                "%d model nodes missing from the %s availability source (%s); set "
                "to 0.",
                len(missing),
                quantity,
                list(missing)[:5],
            )
        frame = frame.reindex(nodes.index).fillna(0.0)

        # EU-level water bus (see add_water_tracking): technologies sitting on
        # the EU bus still use water, so give that bus the mean of the node
        # limits rather than leaving the constraint unset.
        if avail_cfg.get("include_eu_bus", True):
            frame.loc["EU"] = frame.mean(axis=0)
        available[quantity] = frame

    if avail_cfg.get("include_eu_bus", True):
        logger.info(
            "Added an EU aggregate limit (mean of the %d nodes) to both quantities.",
            len(nodes),
        )

    return available


# =====================================================================
# Entry point
# =====================================================================
if __name__ == "__main__":
    if "snakemake" not in globals():
        from _helpers import mock_snakemake

        snakemake = mock_snakemake(
            "build_water_potentials",
            clusters="39",
            planning_horizons=2050,
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    if not snakemake.params.water_enable:
        logger.info(
            "Water extension disabled (sector.water.enable=false); "
            "skipping water-potential build."
        )
        raise SystemExit(0)

    avail_cfg = dict(snakemake.params.water_availability or {})
    # The cutout path comes from the rule (not the config block) so it follows
    # the same `atlite.default_cutout` setting as the rest of the workflow.
    raw_cutout = snakemake.input.cutout
    if isinstance(raw_cutout, (list, tuple)):
        raw_cutout = raw_cutout[0]
    avail_cfg["cutout"] = raw_cutout

    nodes = pd.read_csv(snakemake.input.clustered_pop_layout, index_col=0)
    regions = gpd.read_file(snakemake.input.regions_onshore)

    source = avail_cfg.get("data_source", "era5_aqueduct")
    logger.info(
        "Building monthly water availability for %d nodes (source=%s).",
        len(nodes),
        source,
    )

    try:
        available = package_availability(source, nodes, regions, avail_cfg)
    except Exception as exc:  # noqa: BLE001 - we want a graceful fallback
        if not avail_cfg.get("synthetic_fallback", True) or source == "synthetic":
            raise
        logger.warning(
            "Real water-availability build failed (%s: %s); falling back to the "
            "SYNTHETIC placeholder. Replace resources/water_potentials_* with real "
            "data for any publication.",
            type(exc).__name__,
            exc,
        )
        available = {q: synthetic_availability(nodes) for q in QUANTITIES}

    # Keep every row produced by package_availability: the model nodes AND the
    # optional EU aggregate row. Re-indexing down to nodes.index here silently
    # dropped the EU row (the aggregate was logged as added, then discarded),
    # which left the 'EU water' bus without a monthly limit -- i.e. an
    # unconstrained, effectively free water source for any technology sitting
    # on the EU bus.
    keep = list(nodes.index)
    include_eu = avail_cfg.get("include_eu_bus", True)

    fields = _normalise_competition_field(avail_cfg.get("competition_field"))
    for quantity in QUANTITIES:
        frame = available[quantity]
        if include_eu and "EU" in frame.index:
            keep_q = [*keep, "EU"]
        else:
            keep_q = keep
        frame = frame.reindex(keep_q)
        frame.index.name = "name"
        frame.to_csv(snakemake.output[f"water_potentials_{quantity}"])

        annual = frame[MONTHS].sum().sum()
        logger.info(
            "Wrote %s water availability for %d rows (competition field '%s'), "
            "total annual %.1f Mm^3 (%.1f km^3), median node %.1f Mm^3.",
            quantity,
            len(frame),
            fields[quantity],
            annual / 1e6,
            annual / 1e9,
            frame[MONTHS].sum(axis=1).median() / 1e6,
        )

    if fields["withdrawal"] == fields["consumption"]:
        logger.warning(
            "Both quantities use the same competition field '%s'; the withdrawal "
            "and consumption caps will be identical apart from the model's own "
            "intensity difference.",
            fields["withdrawal"],
        )
