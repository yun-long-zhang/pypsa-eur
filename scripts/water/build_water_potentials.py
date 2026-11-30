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

Synthetic data require an explicit demo selection or synthetic_fallback=true.
The research configuration fails on real-data errors. Model-ready tables and
their processing terms/provenance are written separately from the raw inputs.
"""

if __package__:
    from ._bootstrap import REPO  # noqa: F401
else:
    from _bootstrap import REPO  # noqa: F401

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
from scripts._helpers import configure_logging, set_scenario_config

logger = logging.getLogger(__name__)

MONTHS = list(range(1, 13))

# The two water quantities the model tracks and caps separately. Each gets its
# OWN monthly availability matrix, because "how much may be abstracted" and
# "how much may be lost to the basin" are genuinely different questions and are
# compared against the matching Aqueduct stress field (see real_availability).
QUANTITIES = ("withdrawal", "consumption")

# Future monthly pressure: basin historical month x annual target/reference
# change, aggregated afterwards. Recorded so tables of other methods are refused.
PRESSURE_METHOD = "basin_annual_change_ratio"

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
    times = pd.DatetimeIndex(da.time.to_numpy())
    if times.year.nunique() != 1 or set(times.month) != set(MONTHS):
        raise ValueError("Water runoff requires one complete weather year; select it before aggregating a multi-year cutout")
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
    Per-node relative blue-water factor, target vs reference scenario.

    Aqueduct's ``ba`` is the transit renewable water of a sub-basin and nested
    sub-basins overlap, so its absolute level cannot be summed to a node volume.
    We only use the *ratio* target/reference evaluated as an area-weighted mean
    over the sub-basins overlapping each node, which does not sum transit volumes.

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
        # Use identical basin coverage in numerator and denominator.
        d = d.loc[np.isfinite(d.ba_target) & np.isfinite(d.ba_ref)]
        num = _area_weighted_mean(d["ba_target"].to_numpy(), d["_w"].to_numpy())
        den = _area_weighted_mean(d["ba_ref"].to_numpy(), d["_w"].to_numpy())
        return num / den if den else np.nan

    common = np.isfinite(overlay.ba_target) & np.isfinite(overlay.ba_ref)
    coverage = (overlay.loc[common].groupby("name")._w.sum()
                / overlay.groupby("name")._w.sum()).reindex(regions["name"]).fillna(0.)
    factor = overlay.groupby("name").apply(_ratio, include_groups=False)
    factor = factor.replace([np.inf, -np.inf], np.nan)
    factor = factor.reindex(regions["name"]).astype(float)
    factor.attrs["common_coverage_fraction"] = coverage
    return factor


def basin_pressure_change(target: pd.Series, reference: pd.Series) -> pd.DataFrame:
    """
    Per-basin future/reference change of one annual Aqueduct pressure field.

    Both inputs are official annual ratios of the SAME future file (e.g.
    ``opt50_ws_x_r`` and ``opt30_ws_x_r``), so their ratio is a like-for-like
    change factor. Rules, applied basin by basin:

    * finite reference > 0: ``factor = target / reference``;
    * reference = target = 0, or both ``9999``: no change, ``factor = 1``;
    * target ``9999`` (extreme) with a finite reference: ``extreme = True``,
      every month of that basin becomes extreme;
    * anything else (``-9999`` nodata, missing row, reference 0 with target > 0,
      reference ``9999`` with a finite target): ``factor = NaN`` (undefined).
    """
    t = target.replace({-9999: np.nan})
    r = reference.replace({-9999: np.nan})
    t_ext, r_ext = t.eq(9999), r.eq(9999)
    finite_t = t.notna() & ~t_ext & t.ge(0)
    finite_r = r.notna() & ~r_ext & r.ge(0)
    factor = pd.Series(np.nan, index=t.index)
    ok = finite_t & finite_r & r.gt(0)
    factor[ok] = t[ok] / r[ok]
    factor[(finite_t & finite_r & r.eq(0) & t.eq(0)) | (t_ext & r_ext)] = 1.0
    extreme = t_ext & ~r_ext & finite_r
    return pd.DataFrame({"factor": factor, "extreme": extreme})


def aqueduct_monthly_stress(
    regions: gpd.GeoDataFrame,
    aqueduct_monthly_file: str,
    aqueduct_file: str,
    hybas_file: str,
    field: str,
    scenario: str,
    reference: str,
    stress_cap: float = 0.99,
    diagnostics: dict | None = None,
) -> pd.DataFrame:
    """
    Per-node monthly total-demand pressure proxy (dimensionless).

    Aqueduct's ``bws_<month>_raw`` (baseline water stress) is
    ``withdrawal / available water`` and ``bwd_<month>_raw`` (water depletion) is
    ``consumption / available water``, both per month. These describe total demand, not independently measured
    other-sector demand. The complement is a scenario proxy, not a physical
    allocation or a subtraction of known non-energy demand.

    Only the baseline (historical) values are available per *month*; future
    years exist only as annual values. Per sub-basin b we therefore apply the
    official annual change between the target and the reference scenario to
    the historical monthly values, clip to "fully used", and only then
    aggregate to model nodes:

        S_future(b, m) = min(S_hist(b, m) * A_target(b) / A_reference(b), 1)

    with ``A = {scenario}_ws_x_r`` (bws) or ``{scenario}_wd_x_r`` (bwd). The
    reference is the same pathway as the blue-water factor ``k`` (e.g. opt30),
    so supply and pressure change over one common period; the historical
    monthly values are taken to represent the reference state. Scaling in the
    basin before aggregation keeps each basin's own seasonal shape and change.
    All twelve months of a basin scale by the same factor (no seasonal change).
    The extreme sentinel 9999 (historical month or future annual) counts as 1.

    Parameters
    ----------
    field : str
        ``'bws'`` (gross withdrawal share; more conservative) or ``'bwd'``
        (net consumption share).

    Returns
    -------
    pd.DataFrame
        Index = node name, columns = 1..12, values clipped to [0, stress_cap].
    """
    mcols = [f"{field}_{m:02d}_raw" for m in range(1, 13)]
    mon = pd.read_csv(aqueduct_monthly_file, usecols=[AQUEDUCT_ID_COL, *mcols])
    mon = mon.drop_duplicates(AQUEDUCT_ID_COL)
    # 9999 denotes extreme stress / very low supply, not missing data.
    # Preserve it as a large pressure; -9999 alone is nodata.
    mon[mcols] = mon[mcols].replace({-9999: np.nan}).clip(lower=0.0)

    annual = "ws" if field == "bws" else "wd"
    cols = {f"{scenario}_{annual}_x_r": "target", f"{reference}_{annual}_x_r": "reference"}
    ann = pd.read_csv(aqueduct_file, usecols=[AQUEDUCT_ID_COL, *cols])
    ann = ann.drop_duplicates(AQUEDUCT_ID_COL).rename(columns=cols)
    ann = ann.join(basin_pressure_change(ann["target"], ann["reference"]))

    hybas = gpd.read_file(hybas_file, columns=[HYBAS_ID_COL, "geometry"])
    sub = hybas.merge(
        mon, left_on=HYBAS_ID_COL, right_on=AQUEDUCT_ID_COL, how="left"
    ).merge(ann, on=AQUEDUCT_ID_COL, how="left")

    reg = regions[["name", "geometry"]].to_crs(EQUAL_AREA_CRS)
    overlay = gpd.overlay(
        reg, sub.to_crs(EQUAL_AREA_CRS), how="intersection", keep_geom_type=True
    )
    overlay["_w"] = overlay.geometry.area
    overlay["extreme"] = overlay["extreme"].eq(True)  # basins absent from the future file

    # A basin with historical pressure but no defined change cannot be scaled;
    # refuse rather than silently keeping or dropping it.
    has_history = overlay[mcols].notna().any(axis=1)
    undefined = has_history & overlay["factor"].isna() & ~overlay["extreme"]
    if undefined.any():
        raise ValueError(
            f"Undefined Aqueduct {annual} change {scenario}/{reference} for basins "
            f"{sorted(overlay.loc[undefined, AQUEDUCT_ID_COL].unique())[:10]}"
        )

    future = overlay[mcols].mul(overlay["factor"], axis=0)
    future = future.mask(overlay[mcols].eq(9999), 1.0)
    future.loc[overlay["extreme"] & has_history, :] = 1.0
    # A basin can at most be fully used. Clip BEFORE area-weighting so the node
    # value is the area share of water already used (budget uses 1 - S), and an
    # over-drawn basin or the 9999 sentinel cannot erase its neighbours' water.
    future = future.clip(upper=1.0)
    future[overlay[mcols].isna()] = np.nan
    overlay[[f"future_{c}" for c in mcols]] = future.to_numpy()

    def _wmean(d: pd.DataFrame, col: str) -> float:
        return _area_weighted_mean(d[col].to_numpy(float), d["_w"].to_numpy(float))

    out = pd.DataFrame(index=regions["name"])
    hist = pd.DataFrame(index=regions["name"])
    groups = overlay.groupby("name")
    for m, col in zip(MONTHS, mcols):
        out[m] = groups.apply(lambda d, c=f"future_{col}": _wmean(d, c), include_groups=False)
        hist[m] = groups.apply(lambda d, c=col: _area_weighted_mean(
            d[c].clip(upper=1.0).to_numpy(float), d["_w"].to_numpy(float)), include_groups=False)
    out = out.reindex(regions["name"])
    hist = hist.reindex(regions["name"])
    # Informational only: historical node values use the same basin clip;
    # node_factor is the area-weighted basin change factor.
    node_factor = groups.apply(lambda d: _wmean(d, "factor"), include_groups=False).reindex(regions["name"])

    # Fill partial gaps with the node's median; entirely missing nodes must fail.
    filled = out.isna()
    out = out.apply(lambda r: r.fillna(r.median()), axis=1)
    if out.isna().any(axis=None):
        raise ValueError("Missing Aqueduct monthly pressure; refusing to assume zero competition.")
    if diagnostics is not None:
        diagnostics["pressure_raw"] = out.copy()
        diagnostics["pressure_historical"] = hist
        diagnostics["pressure_change_factor"] = node_factor
        diagnostics["pressure_gap_filled"] = filled
    return out.clip(lower=0.0, upper=stress_cap)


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
    from scripts.water.model_inputs import quantity_fields
    return quantity_fields(spec)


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
    stress_cap: float = 0.99,
    stress_exponent: float = 1.0,
    diagnostics: dict | None = None,
) -> dict:
    """
    Combine ERA5 level/shape with the Aqueduct scarcity terms, per capped quantity.

    ``availability(q, node, month) =
        (1 - EF) * energy_sector_share * A_era5 * k * f_era5 * (1 - ws_q) ** stress_exponent``

    where

    * ``A_era5``/``f_era5``  -- annual ERA5 runoff volume and its monthly share;
    * ``k``                 -- Aqueduct climate-change factor (target/reference);
    * ``EF``                -- environmental-flow reserve, i.e. the fraction of
      runoff that must stay in-stream for ecological status, navigation, etc.;
    * ``ws_q``              -- monthly total-demand pressure,
      a dimensionless proxy; no sectoral demand subtraction is implied;
    * ``energy_sector_share`` -- optional additional cap on the share of the
      remaining water the energy sector may take. ``1.0`` means "all proxy-adjusted water after the environmental reserve".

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
    if not 0 < stress_cap <= 1 or stress_exponent <= 0:
        raise ValueError("stress_cap must be in (0, 1] and stress_exponent > 0")
    if not 0 <= environmental_flow_share <= 1 or not 0 <= energy_sector_share <= 1:
        raise ValueError("environmental_flow_share and energy_sector_share must be in [0, 1]")
    if include_other_sector_demand and not aqueduct_monthly_file:
        raise ValueError("Monthly Aqueduct file required for the pressure proxy")
    era5 = era5_monthly_availability(cutout_file, regions)
    if (not np.isfinite(era5.to_numpy()).all() or era5.lt(0).any(axis=None)
            or set(era5.columns) != set(MONTHS)):
        raise ValueError("ERA5 runoff must be finite, nonnegative and cover all 12 months")
    annual = era5[MONTHS].sum(axis=1)

    factor = aqueduct_climate_factor(
        regions, aqueduct_file, hybas_file, scenario, reference, ba_max
    )
    raw_factor = factor.copy()
    lo, hi = factor_bounds
    if not (np.isfinite([lo, hi]).all() and 0 <= lo <= hi):
        raise ValueError("climate_factor_bounds must be finite and satisfy 0 <= lower <= upper")
    factor = factor.clip(lower=lo, upper=hi)
    n_missing = int(factor.isna().sum())
    if n_missing:
        logger.warning(
            "No Aqueduct climate factor for %d/%d nodes; using 1.0 (pure ERA5).",
            n_missing,
            len(factor),
        )
    factor = factor.fillna(1.0)
    if diagnostics is not None:
        diagnostics.update(runoff_m3=era5, climate_factor_raw=raw_factor,
                           climate_factor=factor, climate_factor_fallback=raw_factor.isna(),
                           climate_factor_coverage=raw_factor.attrs.get("common_coverage_fraction"))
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
    # A_era5 * k * sum_month(share * retention): the dry months are
    # squeezed hardest, which is what makes the constraint bind locally.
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
        pressure_details = {}
        stress = pd.DataFrame(0., index=regions["name"], columns=MONTHS)
        if include_other_sector_demand and aqueduct_monthly_file:
            stress = aqueduct_monthly_stress(
                regions,
                aqueduct_monthly_file,
                aqueduct_file,
                hybas_file,
                field,
                scenario,
                reference,
                stress_cap=stress_cap,
                diagnostics=pressure_details,
            )
            logger.info(
                "Total-demand pressure proxy for %s (%s, %s): monthly mean %.3f, "
                "max %.3f; %.0f%% of nodes exceed 40%% stress in at least one "
                "month.",
                quantity,
                field,
                scenario,
                float(stress.to_numpy().mean()),
                float(stress.to_numpy().max()),
                100 * float((stress.max(axis=1) > 0.4).mean()),
            )
            retention = retention * (1.0 - stress) ** stress_exponent
        else:
            logger.info(
                "Total-demand pressure proxy NOT applied "
                "(include_other_sector_demand=false)."
            )

        # Direct monthly runoff also handles a genuinely zero-runoff node;
        # annual-share normalisation would otherwise create NaNs there.
        available = era5 * factor_2d * retention * energy_sector_share
        if diagnostics is not None:
            diagnostics[quantity] = dict(pressure=stress, **pressure_details)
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


# ---------------------------------------------------------------------
# CwatM (ISIMIP3b) simulated future runoff and other-sector withdrawal (v7)
# ---------------------------------------------------------------------
CWATM_METHOD = "cell_positive_residual"
CWATM_GCMS = ("GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL")


def _cwatm_cell_weights(template, regions):
    """Exact grid-cell / region intersection areas [m^2], shape (nodes, cells)."""
    import rasterio
    from shapely.geometry import box

    with rasterio.open(template) as r:
        T, (ny, nx) = r.transform, r.shape
    cells = [box(T.c + j * T.a, T.f + (i + 1) * T.e, T.c + (j + 1) * T.a, T.f + i * T.e)
             for i in range(ny) for j in range(nx)]
    grid = gpd.GeoDataFrame({"cell": np.arange(ny * nx)}, geometry=cells, crs="EPSG:4326").to_crs(EQUAL_AREA_CRS)
    reg = regions.to_crs(EQUAL_AREA_CRS)[["name", "geometry"]]
    inter = gpd.overlay(grid, reg, how="intersection", keep_geom_type=True)
    inter["area_m2"] = inter.area
    pivot = inter.pivot_table(index="name", columns="cell", values="area_m2", aggfunc="sum", fill_value=0.0)
    W = np.zeros((len(regions), ny * nx))
    W[:, pivot.columns.to_numpy()] = pivot.reindex(regions["name"], fill_value=0.0).to_numpy()
    return W


def _outside_clip_mask_share(root, regions):
    """Share of each region's area outside the polygons the CwatM tifs were clipped to.

    The tifs of ``data/water/CwatM_regions_onshore_base_s_39`` were clipped to the
    onshore regions of the old (v2025.04.0) 39-node network (``mask_shapefile/``).
    Region parts outside that mask have no data and are filled by
    ``coverage_scaling`` with the node's mean yield. Returns NaN without a mask.
    """
    from pathlib import Path

    masks = sorted(Path(root).glob("mask_shapefile/*.shp"))
    if not masks:
        return pd.Series(np.nan, index=regions["name"].to_numpy())
    mask = pd.concat([gpd.read_file(f).to_crs(EQUAL_AREA_CRS) for f in masks]).union_all()
    reg = regions.to_crs(EQUAL_AREA_CRS).set_index("name").geometry
    share = (reg.difference(mask).area / reg.area).fillna(0.0)
    large = share[share > 0.01].sort_values(ascending=False)
    if len(large):
        logger.warning(
            "CwatM: %d regions have more than 1%% of their area outside the clip mask "
            "(filled by coverage scaling): %s", len(large),
            ", ".join(f"{k} {v:.1%}" for k, v in large.items()))
    logger.info("CwatM: region area outside the clip mask: max %.2f%%, area-weighted %.3f%%",
                100 * share.max(), 100 * float((share * reg.area).sum() / reg.area.sum()))
    return share


def cwatm_availability(
    regions: gpd.GeoDataFrame,
    cwatm_dir: str,
    ssp: str,
    years: tuple,
    gcms=CWATM_GCMS,
    gcm_statistic: str = "median",
    environmental_flow_share: float = 0.6,
    energy_sector_share: float = 1.0,
    coverage_scaling: bool = True,
    diagnostics: dict | None = None,
) -> pd.DataFrame:
    """
    Remaining withdrawal availability from CwatM simulated future hydrology.

    Per 0.5 deg cell c and calendar month m, using the climatology of the years
    in ``years`` (inclusive) of each GCM:

        R(c, m) = max(0, (1 - EF) * qtot(c, m) - atotww(c, m))

    and per node ``B(n, m) = energy_share * sum_c area(c, n) * R(c, m)`` [m^3/month],
    divided by the node's valid-cell area share when ``coverage_scaling`` (the
    CwatM land mask drops sea-dominated cells of islands and coasts). The node
    budgets of the GCMs are then combined with ``gcm_statistic``.

    qtot (total runoff) and atotww (total actual withdrawal of all sectors,
    including present-day thermal cooling) are monthly means in kg m-2 s-1.
    qtot is LOCAL runoff: a deficit cell (withdrawal fed by upstream inflow,
    reservoirs or groundwater) is set to zero and does not offset surplus cells
    of the same node. The net (offsetting) balance is kept as a diagnostic.
    """
    import calendar
    from pathlib import Path

    import rasterio

    if not 0 <= environmental_flow_share <= 1 or not 0 <= energy_sector_share <= 1:
        raise ValueError("environmental_flow_share and energy_sector_share must be in [0, 1]")
    if gcm_statistic not in ("median", "mean", "min", "max"):
        raise ValueError("gcm_statistic must be median, mean, min or max")
    y0, y1 = (int(y) for y in years)
    if y1 < y0:
        raise ValueError("cwatm years must be [first, last]")
    root = Path(cwatm_dir)
    nodes = regions["name"].to_numpy()

    def path(gcm, var, y, m):
        return root / gcm / ssp / f"{var}_tif_files" / f"{var}_{y}{m:02d}.tif"

    W = _cwatm_cell_weights(path(gcms[0], "qtot", y0, 1), regions)
    area = W.sum(axis=1)
    outside = _outside_clip_mask_share(root, regions)
    per_gcm = {k: {} for k in ("budget", "qtot", "atotww", "net", "deficit", "coverage")}
    for gcm in gcms:
        frames = {k: np.zeros((len(nodes), 12)) for k in ("budget", "qtot", "atotww", "net", "deficit")}
        valid_share = None
        for m in MONTHS:
            clim = {}
            for var in ("qtot", "atotww"):
                acc = None
                for y in range(y0, y1 + 1):
                    f = path(gcm, var, y, m)
                    if not f.exists():
                        raise FileNotFoundError(f"Missing CwatM file {f}")
                    with rasterio.open(f) as r:
                        a = r.read(1, masked=True)
                    vals = a.filled(0.0).astype("float64").ravel()
                    if not np.isfinite(vals).all() or (vals < 0).any():
                        raise ValueError(f"Invalid CwatM values in {f}")
                    if valid_share is None:
                        valid = (~np.ma.getmaskarray(a)).ravel().astype(float)
                        valid_share = np.divide(W @ valid, area, out=np.zeros_like(area), where=area > 0)
                    # kg m-2 s-1 -> m^3 per m^2 over the month
                    vals = vals * calendar.monthrange(y, m)[1] * 86400 / 1000.0
                    acc = vals if acc is None else acc + vals
                clim[var] = acc / (y1 - y0 + 1)
            residual = (1.0 - environmental_flow_share) * clim["qtot"] - clim["atotww"]
            frames["budget"][:, m - 1] = W @ np.clip(residual, 0.0, None)
            frames["deficit"][:, m - 1] = W @ np.clip(residual, None, 0.0)
            frames["net"][:, m - 1] = W @ residual
            frames["qtot"][:, m - 1] = W @ clim["qtot"]
            frames["atotww"][:, m - 1] = W @ clim["atotww"]
        if coverage_scaling:
            if (valid_share <= 0).any():
                raise ValueError(f"CwatM {gcm}: nodes without valid cells: {nodes[valid_share <= 0].tolist()}")
            for k in frames:
                frames[k] = frames[k] / valid_share[:, None]
        for k, v in frames.items():
            per_gcm[k][gcm] = pd.DataFrame(v * (energy_sector_share if k == "budget" else 1.0),
                                           index=nodes, columns=MONTHS)
        per_gcm["coverage"][gcm] = pd.Series(valid_share, index=nodes)

    stack = np.stack([per_gcm["budget"][g].to_numpy() for g in gcms])
    combine = {"median": np.median, "mean": np.mean, "min": np.min, "max": np.max}[gcm_statistic]
    out = pd.DataFrame(combine(stack, axis=0), index=nodes, columns=MONTHS)
    if diagnostics is not None:
        for k in ("qtot", "atotww", "net", "deficit"):
            diagnostics[f"{k}_m3"] = pd.DataFrame(
                combine(np.stack([per_gcm[k][g].to_numpy() for g in gcms]), axis=0), index=nodes, columns=MONTHS)
        diagnostics["gcm_min_m3"] = pd.DataFrame(stack.min(axis=0), index=nodes, columns=MONTHS)
        diagnostics["gcm_max_m3"] = pd.DataFrame(stack.max(axis=0), index=nodes, columns=MONTHS)
        diagnostics["coverage"] = pd.concat(per_gcm["coverage"], axis=1).min(axis=1)
        diagnostics["outside_clip_mask"] = outside
        diagnostics["per_gcm_budget_m3"] = per_gcm["budget"]
    logger.info(
        "CwatM %s %d-%d (%s of %d GCMs), EF=%.2f: remaining withdrawal availability %.1f km^3/yr "
        "(net balance %.1f km^3/yr, ignored cell deficits %.1f km^3/yr).",
        ssp, y0, y1, gcm_statistic, len(gcms), environmental_flow_share, out.to_numpy().sum() / 1e9,
        diagnostics["net_m3"].to_numpy().sum() / 1e9 if diagnostics is not None else np.nan,
        diagnostics["deficit_m3"].to_numpy().sum() / 1e9 if diagnostics is not None else np.nan,
    )
    return out


def package_availability(
    source: str,
    nodes: pd.DataFrame,
    regions: gpd.GeoDataFrame,
    avail_cfg: dict,
    diagnostics: dict | None = None,
) -> dict:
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
            stress_cap=float(avail_cfg.get("stress_cap", 0.99)),
            stress_exponent=float(avail_cfg.get("stress_exponent", 1.0)),
            diagnostics=diagnostics,
            factor_bounds=tuple(avail_cfg.get("climate_factor_bounds", (0.25, 4.0))),
        )
    elif source == "cwatm":
        cw = avail_cfg.get("cwatm", {}) or {}
        withdrawal = cwatm_availability(
            regions=regions,
            cwatm_dir=cw["directory"],
            ssp=cw.get("ssp", "SSP126"),
            years=tuple(cw.get("years", (2036, 2065))),
            gcms=tuple(cw.get("gcms", CWATM_GCMS)),
            gcm_statistic=cw.get("gcm_statistic", "median"),
            environmental_flow_share=float(avail_cfg.get("environmental_flow_share", 0.6)),
            energy_sector_share=float(avail_cfg.get("energy_sector_share", 1.0)),
            coverage_scaling=bool(cw.get("coverage_scaling", True)),
            diagnostics=diagnostics,
        )
        # CwatM supplies no consumptive-use field: the consumption table is a
        # copy for pipeline compatibility and must never be enforced
        # (checked in build_inputs).
        out = {"withdrawal": withdrawal, "consumption": withdrawal.copy()}
    elif source == "synthetic":
        # The synthetic placeholder has no competition term, so both quantities
        # get the same matrix; the return type is still normalised to a dict.
        out = {q: synthetic_availability(nodes) for q in QUANTITIES}
    else:
        raise ValueError(
            f"Unknown water.availability.data_source '{source}' "
            "(expected 'era5_aqueduct', 'cwatm' or 'synthetic')."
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
# Auditable model inputs and entry points
# =====================================================================
def hydrology_source_paths(availability):
    """All raw inputs, including shapefile attribute/projection sidecars."""
    from pathlib import Path
    if availability.get("data_source", "era5_aqueduct") == "cwatm":
        cw = availability.get("cwatm", {}) or {}
        # The 30 960 extracted rasters are identified through the archive they
        # were unpacked from and the provider's clipping log, not file by file.
        return [Path(p) for p in (cw.get("archive"), Path(cw["directory"]) / "clip_log.txt") if p]
    if availability.get("data_source", "era5_aqueduct") != "era5_aqueduct":
        return []
    shape = Path(availability["hybas_file"].format(level=int(availability.get("hybas_level", 6))))
    paths = [Path(availability["aqueduct_file"]), shape]
    paths.extend(p for ext in (".dbf", ".shx", ".prj", ".cpg") if (p := shape.with_suffix(ext)).exists())
    if availability.get("include_other_sector_demand", True):
        paths.append(Path(availability["aqueduct_monthly_file"]))
    return paths


def cwatm_budget_records(available, details, availability):
    """Budget rows of the CwatM source with every term needed to rebuild them."""
    cw = availability.get("cwatm", {}) or {}
    years = tuple(int(y) for y in cw.get("years", (2036, 2065)))
    rows = []
    for q, frame in available.items():
        for node in frame.index:
            physical = node != "EU"
            for month in MONTHS:
                row = dict(node=node, quantity=q, month=month, budget_m3=float(frame.at[node, month]),
                           unit="m3/month", spatial_basis="cwatm_cells" if physical else "synthetic_EU_mean",
                           data_source="cwatm", cwatm_method=CWATM_METHOD,
                           scenario=cw.get("ssp", "SSP126"), cwatm_years=f"{years[0]}-{years[1]}",
                           gcm_statistic=cw.get("gcm_statistic", "median"),
                           environmental_flow_share=float(availability.get("environmental_flow_share", .6)),
                           energy_sector_share=float(availability.get("energy_sector_share", 1.)),
                           coverage_scaling=bool(cw.get("coverage_scaling", True)),
                           enforced=(q == "withdrawal"))
                if physical:
                    for key, col in (("qtot_m3", "qtot_m3"), ("atotww_m3", "atotww_m3"),
                                     ("net_m3", "net_residual_m3"), ("deficit_m3", "cell_deficit_m3"),
                                     ("gcm_min_m3", "gcm_min_m3"), ("gcm_max_m3", "gcm_max_m3")):
                        row[col] = float(details[key].at[node, month])
                    row["valid_cell_share"] = float(details["coverage"].at[node])
                    row["outside_clip_mask_share"] = float(details["outside_clip_mask"].at[node])
                rows.append(row)
    return pd.DataFrame(rows)


def budget_records(available, details, availability, source):
    """Expose model-ready budgets alongside every multiplicative proxy term."""
    if source == "cwatm":
        return cwatm_budget_records(available, details, availability)
    rows = []
    fields = _normalise_competition_field(availability.get("competition_field"))
    for q, frame in available.items():
        for node in frame.index:
            physical = node != "EU" and "runoff_m3" in details
            for month in MONTHS:
                row = dict(node=node, quantity=q, month=month, budget_m3=float(frame.at[node, month]),
                    unit="m3/month", spatial_basis="local_runoff" if physical else (
                        "synthetic_EU_mean" if node == "EU" else "synthetic_demo"),
                    data_source=source, scenario=availability.get("scenario", "bau50"),
                    reference_scenario=availability.get("reference_scenario", "bau30"),
                    environmental_flow_share=float(availability.get("environmental_flow_share", .70)),
                    energy_sector_share=float(availability.get("energy_sector_share", 1.)),
                    stress_cap=float(availability.get("stress_cap", .99)),
                    stress_exponent=float(availability.get("stress_exponent", 1.)),
                    pressure_field=fields[q], pressure_method=PRESSURE_METHOD,
                    include_other_sector_demand=availability.get("include_other_sector_demand", True))
                if physical:
                    pressure = details[q]["pressure"]
                    raw = details[q].get("pressure_raw", pressure)
                    row.update(runoff_m3=float(details["runoff_m3"].at[node, month]),
                        climate_factor_raw=float(details["climate_factor_raw"].at[node]),
                        climate_factor=float(details["climate_factor"].at[node]),
                        climate_factor_fallback=bool(details["climate_factor_fallback"].at[node]),
                        pressure_raw=float(raw.at[node, month]), pressure=float(pressure.at[node, month]))
                    for key in ("pressure_historical", "pressure_change_factor"):
                        value = details[q].get(key)
                        if value is not None:
                            row[key] = float(value.at[node, month] if key == "pressure_historical" else value.at[node])
                    filled = details[q].get("pressure_gap_filled")
                    row["pressure_gap_filled"] = bool(filled.at[node, month]) if filled is not None else False
                    coverage = details.get("climate_factor_coverage")
                    row["climate_factor_common_coverage_fraction"] = float(coverage.at[node]) if coverage is not None else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def build_inputs(nodes, regions, availability, outputs, source_files=()):
    """Write the single optimisation table, wide compatibility views and provenance."""
    from pathlib import Path
    import hashlib
    import json
    availability = dict(availability)
    source = availability.get("data_source", "era5_aqueduct")
    if source == "cwatm" and availability.get("constrain_consumption", True):
        raise ValueError("data_source 'cwatm' provides no consumptive-use data: "
                         "set water.availability.constrain_consumption: false")
    if source != "cwatm" and availability.get("pressure_method", PRESSURE_METHOD) != PRESSURE_METHOD:
        raise ValueError(f"Unsupported pressure_method {availability['pressure_method']!r}; only {PRESSURE_METHOD!r} is implemented")
    details = {}
    try:
        available = package_availability(source, nodes, regions, availability, diagnostics=details)
    except Exception:
        if not availability.get("synthetic_fallback", False) or source == "synthetic":
            raise
        logger.exception("Real water-data build failed; explicitly enabled synthetic fallback used")
        source = "synthetic"
        details = {}
        available = package_availability(source, nodes, regions, availability)
    table = budget_records(available, details, availability, source)
    # Validate everything before writing any output.
    if (not np.isfinite(table.budget_m3).all() or table.budget_m3.lt(0).any()
            or table.duplicated(["node", "quantity", "month"]).any()):
        raise ValueError("Invalid model-ready water budget")
    physical = table.spatial_basis.eq("local_runoff")
    if physical.any():
        d = table.loc[physical]
        reconstructed = (d.runoff_m3 * d.climate_factor * (1 - d.environmental_flow_share)
                         * d.energy_sector_share * (1 - d.pressure) ** d.stress_exponent)
        np.testing.assert_allclose(d.budget_m3, reconstructed, rtol=1e-12, atol=1e-6)
    if source == "cwatm":
        d = table.loc[table.spatial_basis.eq("cwatm_cells") & table.quantity.eq("withdrawal")]
        # The positive-part budget can never be below the offsetting net balance,
        # nor above the EF-adjusted runoff (all scaled by the energy share).
        share = d.energy_sector_share
        if ((d.budget_m3 < share * d.net_residual_m3 - 1e-3).any()
                or (d.budget_m3 > share * (1 - d.environmental_flow_share) * d.qtot_m3 + 1e-3).any()):
            raise ValueError("CwatM budget outside [net residual, (1-EF) runoff]")
    for q in QUANTITIES:
        p = Path(outputs[f"water_potentials_{q}"]); p.parent.mkdir(parents=True, exist_ok=True)
        available[q].rename_axis("name").to_csv(p)
    table_path = Path(outputs["water_budget"]); table_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    records = []
    paths = list(source_files) + hydrology_source_paths(availability)
    if availability.get("cutout"):
        paths.append(Path(availability["cutout"]))
    for path in dict.fromkeys(Path(p) for p in paths):
        stat = path.stat()
        record = dict(path=str(path.resolve().relative_to(REPO)) if path.resolve().is_relative_to(REPO)
                      else str(path.resolve()), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        # The shared multi-GB ERA5 cutout is identified by size/mtime, explicitly
        # not advertised as cryptographically frozen. All smaller raw tables
        # and all shapefile components are hashed.
        if path.suffix != ".nc":
            with path.open("rb") as stream:
                record["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            record["hash_status"] = "not_hashed_shared_cutout_size_and_mtime_only"
        records.append(record)
    with table_path.open("rb") as stream:
        table_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if source == "cwatm":
        formula = ("energy_share * sum_cells area * max(0, (1-EF) * qtot - atotww), monthly climatology over "
                   "cwatm.years per GCM, divided by the valid-cell area share, then gcm_statistic over GCMs")
        limitations = [
            "qtot is local runoff; cells whose withdrawal exceeds (1-EF) runoff (upstream inflow, reservoirs, "
            "groundwater) are set to zero and do not offset other cells (see net_residual_m3, cell_deficit_m3).",
            "atotww includes present-day thermal-power cooling; with constraint_scope 'emerging' conventional "
            "thermal plants are excluded from the constraint to avoid double counting.",
            "Units assumed kg m-2 s-1 (confirmed by the data provider, 2026-11-27); Gregorian month lengths.",
            "Consumption budget is a copy of the withdrawal budget and is not enforced.",
            "EU budget is the arithmetic mean of physical-node budgets; no physical catchment.",
        ]
    else:
        formula = "runoff_m3 * climate_factor * (1-EF) * energy_share * (1-pressure)**exponent"
        limitations = ["Pressure discount is a scenario proxy, not measured other-sector allocation.",
            "Future monthly pressure = min(basin historical monthly pressure x official annual target/reference "
            "change of the same pathway, 1), then area-weighted to nodes; seasonal shape per basin is unchanged.",
            "Historical monthly pressure (1979-2019 trend, target 2019) is taken to represent the reference year.",
            "Local ERA5 runoff is not Aqueduct routed available blue water.",
            "The main case assumes thermal cooling is excluded from background demand; coverage remains unverified."]
    manifest = dict(schema_version=1, model_interface="node,quantity,month,budget_m3,unit",
        table=str(table_path), table_sha256=table_hash, rows=len(table), data_source_used=source,
        availability=availability, sources=records,
        code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            REPO / "scripts/water/build_water_potentials.py", REPO / "scripts/water/model_inputs.py")},
        formula=formula,
        eu_rule="EU budget is the arithmetic mean of physical-node budgets; no physical catchment",
        limitations=limitations)
    Path(outputs["water_budget_metadata"]).write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    logger.info("Wrote %d monthly budget rows to %s", len(table), table_path)
    return table


def run_snakemake(snakemake):
    configure_logging(snakemake)
    set_scenario_config(snakemake)
    availability = dict(snakemake.params.water_availability or {})
    cutout = snakemake.input.cutout
    availability["cutout"] = cutout[0] if isinstance(cutout, (list, tuple)) else cutout
    nodes = pd.read_csv(snakemake.input.clustered_pop_layout, index_col=0)
    regions = gpd.read_file(snakemake.input.regions_onshore)
    build_inputs(nodes, regions, availability, snakemake.output,
                 [snakemake.input.clustered_pop_layout, snakemake.input.regions_onshore])


def main():
    import argparse
    import copy
    from pathlib import Path
    import yaml
    from scripts.water.model_inputs import deep_update_config
    parser = argparse.ArgumentParser(description="Prepare auditable monthly water budgets without optimisation")
    parser.add_argument("--config", type=Path, default=REPO / "config/config_water.yaml")
    parser.add_argument("--scenario", help="scenario name from the configured scenario file")
    parser.add_argument("--clusters", default="39")
    parser.add_argument("--horizon", default="2050")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--population", type=Path)
    parser.add_argument("--regions", type=Path)
    parser.add_argument("--cutout", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if cfg["run"].get("scenarios", {}).get("enable"):
        if not args.scenario:
            parser.error("--scenario is required when scenario overrides are enabled")
        cases = yaml.safe_load((REPO / cfg["run"]["scenarios"]["file"]).read_text())
        cfg = deep_update_config(copy.deepcopy(cfg), cases[args.scenario])
    availability = cfg["sector"]["water"]["availability"].copy()
    for key in ("aqueduct_file", "aqueduct_monthly_file", "hybas_file"):
        if availability.get(key): availability[key] = str(REPO / availability[key])
    if availability.get("cwatm"):
        availability["cwatm"] = dict(availability["cwatm"])
        for key in ("directory", "archive"):
            if availability["cwatm"].get(key):
                availability["cwatm"][key] = str(REPO / availability["cwatm"][key])
    availability["cutout"] = str(args.cutout or REPO / cfg["atlite"]["cutout_directory"] / (cfg["atlite"]["default_cutout"] + ".nc"))
    output = args.output_dir or (REPO / "resources/water/model_inputs" / cfg["run"].get("prefix", "") / (args.scenario or str(cfg["run"].get("name") or "default")))
    stem = f"s_{args.clusters}_{args.horizon}"
    outputs = {f"water_potentials_{q}": output / f"water_potentials_{q}_{stem}.csv" for q in QUANTITIES}
    outputs.update(water_budget=output / f"water_budget_{stem}.csv",
                   water_budget_metadata=output / f"water_budget_{stem}.json")
    pop = args.population or REPO / f"resources/pop_layout_base_s_{args.clusters}.csv"
    reg = args.regions or REPO / f"resources/regions_onshore_base_s_{args.clusters}.geojson"
    build_inputs(pd.read_csv(pop, index_col=0), gpd.read_file(reg), availability, outputs, [pop, reg])
    print(outputs["water_budget"])


if __name__ == "__main__":
    if "snakemake" in globals():
        run_snakemake(snakemake)
    else:
        main()
