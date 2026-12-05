"""Charge period entities for the FoxESS PQ1, decoded from its schedule record list.

On the PQ1 a charge period isn't a fixed set of registers (see pq1_schedule), so these entities read
the polled schedule block and work out charge period N from it. They use the same keys, names and
device classes as the other models' charge period entities, so the charge period card and the
update_charge_period services work the same way.
"""

from dataclasses import dataclass
from datetime import time
from enum import Enum
from typing import Any

from homeassistant.components.binary_sensor import BinarySensorDeviceClass
from homeassistant.components.binary_sensor import BinarySensorEntity
from homeassistant.components.binary_sensor import BinarySensorEntityDescription
from homeassistant.components.sensor import SensorEntity
from homeassistant.components.sensor import SensorEntityDescription
from homeassistant.const import Platform
from homeassistant.helpers.entity import Entity

from ..common.entity_controller import EntityController
from ..common.types import Inv
from ..common.types import RegisterType
from .entity_factory import ENTITY_DESCRIPTION_KWARGS
from .entity_factory import EntityFactory
from .modbus_charge_period_config import ChargePeriodFactory
from .modbus_charge_period_config import ChargePeriodLayout
from .modbus_charge_period_config import ModbusChargePeriodAddressConfig
from .modbus_charge_period_config import ModbusChargePeriodInfo
from .modbus_entity_mixin import ModbusEntityMixin
from .modbus_entity_mixin import get_entity_id
from .pq1_schedule import FIRST_RECORD_ADDRESS
from .pq1_schedule import POLLED_ADDRESSES
from .pq1_schedule import SCHEDULER_SWITCH_ADDRESS
from .pq1_schedule import ChargeWindow
from .pq1_schedule import charge_windows
from .pq1_schedule import parse_records

PQ1_CHARGE_PERIOD_MODELS = Inv.PQ1


class Pq1ChargePeriodField(Enum):
    START = "start"
    END = "end"
    ENABLE_FORCE_CHARGE = "enable_force_charge"
    ENABLE_CHARGE_FROM_GRID = "enable_charge_from_grid"


def read_charge_windows(controller: EntityController) -> tuple[bool, list[ChargeWindow]] | None:
    """(scheduler switched on, charge windows) from the polled registers, or None if not read yet"""
    values = [controller.read(address, signed=False) for address in POLLED_ADDRESSES]
    if any(v is None for v in values):
        return None
    switch = values[0]
    records = parse_records(values[FIRST_RECORD_ADDRESS - SCHEDULER_SWITCH_ADDRESS :])  # type: ignore[arg-type]
    return switch == 1, charge_windows(records)


def _supported(inverter_model: Inv, register_type: RegisterType) -> bool:
    return inverter_model in PQ1_CHARGE_PERIOD_MODELS and register_type == RegisterType.HOLDING


def _serialize(key: str, name: Any, period_index: int, field: Pq1ChargePeriodField) -> dict[str, Any]:
    return {
        "type": f"pq1-charge-period-{field.value}",
        "key": key,
        "name": name,
        "period": period_index + 1,
        "addresses": [POLLED_ADDRESSES[0], POLLED_ADDRESSES[-1]],
    }


@dataclass(kw_only=True, **ENTITY_DESCRIPTION_KWARGS)
class Pq1ChargePeriodTimeSensorDescription(SensorEntityDescription, EntityFactory):  # type: ignore[misc]
    """Start or end of PQ1 charge period N"""

    period_index: int
    field: Pq1ChargePeriodField

    @property
    def entity_type(self) -> type[Entity]:
        return SensorEntity

    def create_entity_if_supported(
        self, controller: EntityController, inverter_model: Inv, register_type: RegisterType
    ) -> Entity | None:
        if not _supported(inverter_model, register_type):
            return None
        return Pq1ChargePeriodTimeSensor(controller, self)

    def serialize(self, inverter_model: Inv, register_type: RegisterType) -> dict[str, Any] | None:
        if not _supported(inverter_model, register_type):
            return None
        return _serialize(self.key, self.name, self.period_index, self.field)


@dataclass(kw_only=True, **ENTITY_DESCRIPTION_KWARGS)
class Pq1ChargePeriodBinarySensorDescription(BinarySensorEntityDescription, EntityFactory):  # type: ignore[misc]
    """Enable force charge / enable charge from grid of PQ1 charge period N"""

    period_index: int
    field: Pq1ChargePeriodField

    @property
    def entity_type(self) -> type[Entity]:
        return BinarySensorEntity

    def create_entity_if_supported(
        self, controller: EntityController, inverter_model: Inv, register_type: RegisterType
    ) -> Entity | None:
        if not _supported(inverter_model, register_type):
            return None
        return Pq1ChargePeriodBinarySensor(controller, self)

    def serialize(self, inverter_model: Inv, register_type: RegisterType) -> dict[str, Any] | None:
        if not _supported(inverter_model, register_type):
            return None
        return _serialize(self.key, self.name, self.period_index, self.field)


class _Pq1ChargePeriodEntity(ModbusEntityMixin):
    _controller: EntityController
    _description: Pq1ChargePeriodTimeSensorDescription | Pq1ChargePeriodBinarySensorDescription

    def _window(self) -> tuple[bool, ChargeWindow | None] | None:
        decoded = read_charge_windows(self._controller)
        if decoded is None:
            return None
        switch, windows = decoded
        index = self._description.period_index
        return switch, windows[index] if index < len(windows) else None

    @property
    def addresses(self) -> list[int]:
        return POLLED_ADDRESSES


class Pq1ChargePeriodTimeSensor(_Pq1ChargePeriodEntity, SensorEntity):
    """Start or end of charge period N. Keeps the last value while the period is off, like the H1."""

    def __init__(self, controller: EntityController, description: Pq1ChargePeriodTimeSensorDescription) -> None:
        self._controller = controller
        self.entity_description = description
        self._description = description
        self.entity_id = self._get_entity_id(Platform.SENSOR)
        self._last_value: time | None = None

    @property
    def native_value(self) -> time | None:  # type: ignore[override]
        window = self._window()
        if window is None:
            return None
        _, current = window
        if current is not None:
            self._last_value = current.start if self._description.field == Pq1ChargePeriodField.START else current.end
        return self._last_value

    @property
    def extra_state_attributes(self) -> dict[str, Any] | None:
        window = self._window()
        if window is None or window[1] is None or self._description.field != Pq1ChargePeriodField.START:
            return None
        return {"target_soc": window[1].target_soc, "power": window[1].power}


class Pq1ChargePeriodBinarySensor(_Pq1ChargePeriodEntity, BinarySensorEntity):
    """Whether charge period N is on (and the scheduler with it), or charges from the grid"""

    def __init__(self, controller: EntityController, description: Pq1ChargePeriodBinarySensorDescription) -> None:
        self._controller = controller
        self.entity_description = description
        self._description = description
        self.entity_id = self._get_entity_id(Platform.BINARY_SENSOR)
        if description.field == Pq1ChargePeriodField.ENABLE_CHARGE_FROM_GRID:
            # The charge period card and services find inverters by this device class
            self._attr_device_class = BinarySensorDeviceClass.POWER

    @property
    def is_on(self) -> bool | None:
        window = self._window()
        if window is None:
            return None
        switch, current = window
        if current is None or not switch:
            return False
        if self._description.field == Pq1ChargePeriodField.ENABLE_FORCE_CHARGE:
            return True
        return current.charge_from_grid

    @property
    def icon(self) -> str | None:
        if self._description.field == Pq1ChargePeriodField.ENABLE_FORCE_CHARGE:
            return "mdi:battery-lock" if self.is_on else "mdi:battery-lock-open"
        return "mdi:battery-charging" if self.is_on else "mdi:battery"


class Pq1ChargePeriodFactory(ChargePeriodFactory):
    """Charge period N of a PQ1: entities with the usual keys, read from the schedule record list"""

    def __init__(self, period_index: int) -> None:
        number = period_index + 1
        self._period_index = period_index
        self._keys = {
            field: f"time_period_{number}_{field.value}"
            for field in (
                Pq1ChargePeriodField.START,
                Pq1ChargePeriodField.END,
                Pq1ChargePeriodField.ENABLE_FORCE_CHARGE,
                Pq1ChargePeriodField.ENABLE_CHARGE_FROM_GRID,
            )
        }
        self.entity_descriptions: list[EntityFactory] = [
            Pq1ChargePeriodTimeSensorDescription(
                key=self._keys[Pq1ChargePeriodField.START],
                name=f"Period {number} - Start",
                icon="mdi:timer-play-outline",
                period_index=period_index,
                field=Pq1ChargePeriodField.START,
            ),
            Pq1ChargePeriodTimeSensorDescription(
                key=self._keys[Pq1ChargePeriodField.END],
                name=f"Period {number} - End",
                icon="mdi:timer-stop-outline",
                period_index=period_index,
                field=Pq1ChargePeriodField.END,
            ),
            Pq1ChargePeriodBinarySensorDescription(
                key=self._keys[Pq1ChargePeriodField.ENABLE_FORCE_CHARGE],
                name=f"Period {number} - Enable Force Charge",
                period_index=period_index,
                field=Pq1ChargePeriodField.ENABLE_FORCE_CHARGE,
            ),
            Pq1ChargePeriodBinarySensorDescription(
                key=self._keys[Pq1ChargePeriodField.ENABLE_CHARGE_FROM_GRID],
                name=f"Period {number} - Enable Charge from Grid",
                period_index=period_index,
                field=Pq1ChargePeriodField.ENABLE_CHARGE_FROM_GRID,
            ),
        ]

    def create_charge_period_config_if_supported(
        self,
        controller: EntityController,
        inverter_model: Inv,
        register_type: RegisterType,
    ) -> ModbusChargePeriodInfo | None:
        if not _supported(inverter_model, register_type):
            return None
        return ModbusChargePeriodInfo(
            addresses=ModbusChargePeriodAddressConfig(
                period_start_address=SCHEDULER_SWITCH_ADDRESS,
                period_end_address=SCHEDULER_SWITCH_ADDRESS,
                enable_charge_from_grid_address=SCHEDULER_SWITCH_ADDRESS,
                layout=ChargePeriodLayout.PQ1_RECORD_LIST,
                period_index=self._period_index,
            ),
            period_start_entity_id=get_entity_id(controller, Platform.SENSOR, self._keys[Pq1ChargePeriodField.START]),
            period_end_entity_id=get_entity_id(controller, Platform.SENSOR, self._keys[Pq1ChargePeriodField.END]),
            enable_force_charge_entity_id=get_entity_id(
                controller, Platform.BINARY_SENSOR, self._keys[Pq1ChargePeriodField.ENABLE_FORCE_CHARGE]
            ),
            enable_charge_from_grid_entity_id=get_entity_id(
                controller, Platform.BINARY_SENSOR, self._keys[Pq1ChargePeriodField.ENABLE_CHARGE_FROM_GRID]
            ),
        )
