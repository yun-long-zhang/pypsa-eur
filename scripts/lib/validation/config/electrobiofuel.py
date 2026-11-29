# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Config schema for the electrobiofuel soft-fork options (see scripts/electrobiofuel.py)."""

from pydantic import BaseModel, Field

from scripts.lib.validation.config._base import ConfigUpdater
from scripts.lib.validation.config.sector import _CorridorConfig


class _ElectrobiofuelConfig(BaseModel):
    """Configuration for `sector.electrobiofuel` (one set of electrobiofuel routes)."""

    e_biomethanol: bool = Field(False, description="Biomass-to-methanol with hydrogen addition.")
    biogas_to_methanol: bool = Field(False, description="Biogas to methanol.")
    biogas_to_methanol_cc: bool = Field(False, description="Biogas to methanol with carbon capture.")
    e_biogas_methanol: bool = Field(False, description="Biogas to methanol with hydrogen addition.")
    electrobiofuels: bool = Field(
        False,
        description="BtL with hydrogen addition, own parametrisation. Requires upstream `sector.electrobiofuels: false`.",
    )
    e_bioSNG: bool = Field(False, description="BioSNG with hydrogen addition.")
    grey_methanol: bool = Field(False, description="Methanol from natural gas.")
    blue_methanol: bool = Field(False, description="Methanol from natural gas with carbon capture (`cc_fraction`).")
    fossil_methanol_efficiency: float = Field(0.45, gt=0, description="Efficiency of grey/blue methanol (MWh MeOH per MWh gas).")
    cost_factor: float = Field(1.0, gt=0, description="Factor on investment costs of the e-fuel routes.")
    biogas_transport_cost: float = Field(0.7, ge=0, description="Biogas transport cost added to biogas-based methanol routes (EUR/MWh).")
    use_biofuel_waste_heat: float = Field(0.25, ge=0, le=1, description="Share of BtL / electrobiofuels waste heat used in district heating.")
    use_biosng_waste_heat: float = Field(0.25, ge=0, le=1, description="Share of BioSNG / e-bioSNG waste heat used in district heating.")


class _TransportCostConfig(BaseModel):
    oil: float = Field(0.013, ge=0, description="Oil transport cost (EUR/MWh/km): 0.15 EUR/t/km / 11.44 MWh/t.")
    methanol: float = Field(0.027, ge=0, description="Methanol transport cost (EUR/MWh/km): 0.15 EUR/t/km / 5.47 MWh/t.")


class _LiquidFuelSupplyConfig(BaseModel):
    """Configuration for `sector.liquid_fuel_supply`."""

    regional_oil: bool = Field(False, description="Nodal oil supply (own fossil source per node) with transport. Needs `regional_oil_demand`.")
    regional_methanol: bool = Field(False, description="Nodal methanol supply with transport. Needs `methanol.regional_methanol_demand`.")
    transport_cost: _TransportCostConfig = Field(default_factory=_TransportCostConfig)


class _H2ElectrolysisLimitConfig(BaseModel):
    """Configuration for `sector.h2_electrolysis_limit`."""

    enable: bool = Field(False, description="Cap annual hydrogen output of electrolysis.")
    max_production: float = Field(float("inf"), ge=0, description="Maximum hydrogen from electrolysis (TWh/a).")


class ElectrobiofuelConfigUpdater(ConfigUpdater):
    name: str = ""
    docs_url: str | None = None

    def update(self):
        sector = self.base_config().sector.__class__
        corridors = sector.model_fields["transport_corridors"].annotation
        corridors = self._apply_updates(
            __base__=corridors,
            oil=(_CorridorConfig, Field(default_factory=_CorridorConfig, description="Candidate corridors for oil transport.")),
            methanol=(_CorridorConfig, Field(default_factory=_CorridorConfig, description="Candidate corridors for methanol transport.")),
        )
        sector = self._apply_updates(
            __base__=sector,
            transport_corridors=(corridors, Field(default_factory=corridors)),
            electrobiofuel=(_ElectrobiofuelConfig, Field(default_factory=_ElectrobiofuelConfig)),
            liquid_fuel_supply=(_LiquidFuelSupplyConfig, Field(default_factory=_LiquidFuelSupplyConfig)),
            h2_electrolysis_limit=(_H2ElectrolysisLimitConfig, Field(default_factory=_H2ElectrolysisLimitConfig)),
        )
        return self._apply_updates(sector=(sector, Field(default_factory=sector)))
