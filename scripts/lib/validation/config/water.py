# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Config schema for the water-resource extension (`sector.water`, see scripts/water)."""

from typing import Any

from pydantic import Field

from scripts.lib.validation.config._base import ConfigUpdater


class WaterConfigUpdater(ConfigUpdater):
    """`sector.water` is kept as a free-form mapping for now (about 60 keys)."""

    name: str = ""
    docs_url: str | None = None

    def update(self):
        sector = self.base_config().sector.__class__
        sector = self._apply_updates(
            __base__=sector,
            water=(
                dict[str, Any],
                Field(
                    default_factory=lambda: {"enable": False},
                    description="Water-resource extension; see scripts/water/README.rst.",
                ),
            ),
        )
        return self._apply_updates(sector=(sector, Field(default_factory=sector)))
