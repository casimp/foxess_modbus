"""PQ1 charge periods: decoding the schedule record list, building it, and the write sequence."""

from collections.abc import Iterator
from collections.abc import Mapping
from datetime import time
from types import SimpleNamespace
from typing import Any
from typing import cast
from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest
from homeassistant.components.binary_sensor import BinarySensorEntity
from homeassistant.components.sensor import SensorEntity
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError

from custom_components.foxess_modbus.client.modbus_client import ModbusClient
from custom_components.foxess_modbus.common.types import ConnectionType
from custom_components.foxess_modbus.common.types import InverterModel
from custom_components.foxess_modbus.common.types import RegisterType
from custom_components.foxess_modbus.const import ENTITY_ID_PREFIX
from custom_components.foxess_modbus.const import FRIENDLY_NAME
from custom_components.foxess_modbus.const import INVERTER_BASE
from custom_components.foxess_modbus.const import INVERTER_CONN
from custom_components.foxess_modbus.const import INVERTER_MODEL
from custom_components.foxess_modbus.const import UNIQUE_ID_PREFIX
from custom_components.foxess_modbus.entities import pq1_schedule
from custom_components.foxess_modbus.entities.modbus_charge_period_config import ChargePeriodLayout
from custom_components.foxess_modbus.entities.modbus_charge_period_config import ModbusChargePeriodAddressConfig
from custom_components.foxess_modbus.entities.modbus_charge_period_config import ModbusChargePeriodInfo
from custom_components.foxess_modbus.entities.pq1_schedule import ChargeWindow
from custom_components.foxess_modbus.entities.pq1_schedule import Pq1ScheduleError
from custom_components.foxess_modbus.entities.pq1_schedule import Record
from custom_components.foxess_modbus.entities.pq1_schedule import build_records
from custom_components.foxess_modbus.entities.pq1_schedule import charge_windows
from custom_components.foxess_modbus.inverter_profiles import inverter_connection_type_profile_from_config
from custom_components.foxess_modbus.modbus_controller import ModbusController
from custom_components.foxess_modbus.services import update_charge_period_service as svc


@pytest.fixture
def controller(hass: HomeAssistant) -> Iterator[ModbusController]:
    details = {
        INVERTER_BASE: InverterModel.PQ1,
        INVERTER_MODEL: "PQ1-8.0",
        INVERTER_CONN: ConnectionType.LAN,
        ENTITY_ID_PREFIX: "pq1",
        UNIQUE_ID_PREFIX: "pq1",
        FRIENDLY_NAME: "PQ1",
    }
    result = ModbusController(
        hass, AsyncMock(spec=ModbusClient), inverter_connection_type_profile_from_config(details), details, 247, 10, 20
    )
    yield result
    result.unload()


def set_registers(controller: ModbusController, values: Mapping[int, int | None]) -> None:
    for address, value in values.items():
        controller._data[address].read_value = value  # noqa: SLF001


REST_OF_DAY = (1, 0, 5947, 1, 25610, 100, 12000, 0, 0, 1)
UNUSED = (0,) * 10


def _t(h: int, m: int = 0) -> int:
    return h << 8 | m


def _fc(start: int, end: int, soc: int = 100, power: int = 8000) -> tuple[int, ...]:
    return (1, start, end, 6, 25610, soc, power, 0, 0, 1)


def _records(*raws: tuple[int, ...]) -> list[Record]:
    return [Record(r) for r in raws]


def _window(start: time, end: time, soc: int = 100, power: int = 8000, grid: bool = True) -> ChargeWindow:
    return ChargeWindow(start, end, grid, soc, power)


# Decoding


def test_midnight_halves_read_back_as_one_period() -> None:
    records = _records(_fc(0, _t(6)), _fc(_t(23), 5947), REST_OF_DAY)
    assert charge_windows(records) == [_window(time(23), time(6))]


def test_periods_are_in_start_order_and_other_modes_are_ignored() -> None:
    self_use_afternoon = (1, _t(13), _t(14), 1, 25610, 100, 0, 0, 0, 1)
    records = _records(_fc(_t(2), _t(4), 90, 3000), self_use_afternoon, _fc(_t(15), _t(16), 0, 0), REST_OF_DAY)
    assert charge_windows(records) == [
        _window(time(2), time(4), 90, 3000),
        ChargeWindow(time(15), time(16), False, 0, 0),
    ]


def test_switched_off_records_are_not_periods() -> None:
    records = _records((0, _t(2), _t(4), 6, 25610, 100, 8000, 0, 0, 1), REST_OF_DAY)
    assert charge_windows(records) == []


# Building


def test_build_splits_at_midnight_and_ends_with_rest_of_day() -> None:
    result = build_records(_records(REST_OF_DAY), [_window(time(23), time(6))], 100, 10)
    assert result == [_fc(0, _t(6)), _fc(_t(23), 5947), REST_OF_DAY]


def test_build_keeps_app_periods_in_order() -> None:
    self_use_afternoon = (1, _t(13), _t(14), 1, 25610, 100, 0, 0, 0, 1)
    current = _records(self_use_afternoon, REST_OF_DAY)
    result = build_records(current, [_window(time(2), time(4))], 100, 10)
    assert result == [_fc(_t(2), _t(4)), self_use_afternoon, REST_OF_DAY]


def test_build_refuses_overlap_with_an_app_period() -> None:
    self_use_afternoon = (1, _t(13), _t(14), 1, 25610, 100, 0, 0, 0, 1)
    with pytest.raises(Pq1ScheduleError, match="overlap"):
        build_records(_records(self_use_afternoon, REST_OF_DAY), [_window(time(12), time(13, 30))], 100, 10)


def test_build_refuses_to_reset_an_app_fallback_mode() -> None:
    app_period = (1, _t(13), _t(14), 6, 25610, 100, 8000, 0, 3, 1)
    with pytest.raises(Pq1ScheduleError, match="Standby"):
        build_records(_records(app_period, REST_OF_DAY), [], 100, 10)


def test_build_switches_off_records_left_over() -> None:
    current = _records(_fc(_t(1), _t(2)), _fc(_t(3), _t(4)), REST_OF_DAY, UNUSED)
    result = build_records(current, [], 100, 10)
    assert result == [
        REST_OF_DAY,
        (0, 0, 0, 6, 25610, 100, 8000, 0, 0, 1),
        (0, 0, 0, 1, 25610, 100, 12000, 0, 0, 1),
        UNUSED,
    ]


def test_build_uses_inverter_soc_limits() -> None:
    result = build_records([], [_window(time(2), time(3), soc=80)], 95, 15)
    assert result[0][4] == 95 << 8 | 15
    assert result[0][5] == 80
    assert result[-1] == (1, 0, 5947, 1, 95 << 8 | 15, 100, 12000, 0, 0, 1)


def test_period_starting_at_2359_has_no_evening_record() -> None:
    result = build_records([], [_window(time(23, 59), time(6))], 100, 10)
    assert result == [_fc(0, _t(6)), REST_OF_DAY]


def test_charge_from_grid_off_writes_no_power() -> None:
    result = build_records([], [_window(time(2), time(3), grid=False)], 100, 10)
    assert result[0][6] == 0


# The service write sequence


class FakePq1:
    """The inverter's holding registers; refuses anything but whole 10-register blocks in the schedule"""

    def __init__(self, registers: dict[int, int]) -> None:
        self.registers = {a: 0 for a in range(48000, 48970)} | {41010: 100, 41011: 10} | registers
        self.inverter_capacity = 8000
        self.writes: list[tuple[int, list[int]]] = []
        info = [
            ModbusChargePeriodInfo(
                addresses=ModbusChargePeriodAddressConfig(
                    period_start_address=48000,
                    period_end_address=48000,
                    enable_charge_from_grid_address=48000,
                    layout=ChargePeriodLayout.PQ1_RECORD_LIST,
                    period_index=i,
                ),
                period_start_entity_id=f"start{i}",
                period_end_entity_id=f"end{i}",
                enable_force_charge_entity_id=f"force{i}",
                enable_charge_from_grid_entity_id=f"grid{i}",
            )
            for i in range(2)
        ]
        self.charge_periods = info

    def read(self, address: int, *, signed: bool) -> int | None:  # noqa: ARG002
        raise AssertionError("PQ1 schedule writes must read the inverter live, not the poll cache")

    async def read_registers(self, start: int, count: int, register_type: RegisterType) -> list[int]:
        assert register_type == RegisterType.HOLDING
        return [self.registers[a] for a in range(start, start + count)]

    async def write_registers(self, start: int, values: list[int]) -> None:
        if 48000 <= start < 48970:
            assert len(values) == 10 and (start - 48000) % 10 == 0, "the PQ1 only takes whole 10-register blocks"
        self.writes.append((start, list(values)))
        for i, v in enumerate(values):
            self.registers[start + i] = v

    def record(self, n: int) -> tuple[int, ...]:
        base = 48010 + 10 * (n - 1)
        return tuple(self.registers[a] for a in range(base, base + 10))

    def set_record(self, n: int, raw: tuple[int, ...]) -> None:
        for i, v in enumerate(raw):
            self.registers[48010 + 10 * (n - 1) + i] = v


async def _update_all(fake: FakePq1, periods: list[dict[str, Any]]) -> None:
    data = svc._UPDATE_ALL_CHARGE_PERIODS_SCHEMA({"inverter": "pq1", "charge_periods": periods})  # noqa: SLF001
    with patch.object(svc, "get_controller_from_friendly_name_or_device_id", return_value=fake):
        await svc._update_all_charge_periods([], SimpleNamespace(data=data), None)  # type: ignore[arg-type]  # noqa: SLF001


async def _update_one(fake: FakePq1, **period: Any) -> None:
    data = svc._UPDATE_CHARGE_PERIOD_SCHEMA({"inverter": "pq1", **period})  # noqa: SLF001
    with patch.object(svc, "get_controller_from_friendly_name_or_device_id", return_value=fake):
        await svc._update_charge_period([], SimpleNamespace(data=data), None)  # type: ignore[arg-type]  # noqa: SLF001


OFF: dict[str, Any] = {"enable_force_charge": False, "enable_charge_from_grid": False}


async def test_window_across_midnight_written_in_order_then_switch() -> None:
    fake = FakePq1({})
    fake.set_record(1, REST_OF_DAY)

    await _update_all(
        fake,
        [
            {
                "enable_force_charge": True,
                "enable_charge_from_grid": True,
                "start": "23:00",
                "end": "06:00",
                "target_soc": 95,
                "power": 5000,
            },
            OFF,
        ],
    )

    assert fake.record(1) == _fc(0, _t(6), 95, 5000)
    assert fake.record(2) == _fc(_t(23), 5947, 95, 5000)
    assert fake.record(3) == REST_OF_DAY
    assert fake.writes[-1] == (48000, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert [w[0] for w in fake.writes] == [48010, 48020, 48030, 48000]


async def test_same_periods_write_nothing() -> None:
    fake = FakePq1({})
    periods: list[dict[str, Any]] = [
        {"enable_force_charge": True, "enable_charge_from_grid": True, "start": "02:30", "end": "05:30"},
        OFF,
    ]
    await _update_all(fake, periods)
    fake.writes.clear()

    await _update_all(fake, periods)

    assert fake.writes == []


async def test_turning_all_periods_off_switches_the_scheduler_off() -> None:
    fake = FakePq1({})
    await _update_all(
        fake, [{"enable_force_charge": True, "enable_charge_from_grid": True, "start": "02:30", "end": "05:30"}, OFF]
    )
    fake.writes.clear()

    await _update_all(fake, [OFF, OFF])

    assert fake.record(1) == REST_OF_DAY
    assert fake.record(2)[:3] == (0, 0, 0)
    assert fake.writes[-1] == (48000, [0] * 10)


async def test_app_periods_keep_the_scheduler_on() -> None:
    fake = FakePq1({48000: 1})
    self_use_afternoon = (1, _t(13), _t(14), 1, 25610, 100, 0, 0, 0, 1)
    fake.set_record(1, _fc(_t(2), _t(4)))
    fake.set_record(2, self_use_afternoon)
    fake.set_record(3, REST_OF_DAY)

    await _update_all(fake, [OFF, OFF])

    assert fake.record(1) == self_use_afternoon
    assert fake.record(2) == REST_OF_DAY
    # Never switched off while the Fox app has periods in the schedule
    assert fake.registers[48000] == 1
    assert all(w[1][0] == 1 for w in fake.writes if w[0] == 48000)


async def test_update_one_period_keeps_the_other() -> None:
    fake = FakePq1({})
    await _update_all(
        fake,
        [
            {"enable_force_charge": True, "enable_charge_from_grid": True, "start": "02:00", "end": "03:00"},
            {"enable_force_charge": True, "enable_charge_from_grid": False, "start": "13:00", "end": "14:00"},
        ],
    )

    await _update_one(
        fake,
        charge_period=1,
        enable_force_charge=True,
        enable_charge_from_grid=True,
        start="01:00",
        end="03:30",
        target_soc=80,
    )

    assert fake.record(1) == _fc(_t(1), _t(3, 30), 80, 8000)
    assert fake.record(2) == (1, _t(13), _t(14), 6, 25610, 100, 0, 0, 0, 1)
    assert fake.record(3) == REST_OF_DAY


async def test_extra_app_charge_periods_survive_a_card_save() -> None:
    fake = FakePq1({48000: 1})
    fake.set_record(1, _fc(_t(1), _t(2)))
    fake.set_record(2, _fc(_t(3), _t(4)))
    fake.set_record(3, _fc(_t(5), _t(6)))
    fake.set_record(4, REST_OF_DAY)

    await _update_all(
        fake, [{"enable_force_charge": True, "enable_charge_from_grid": True, "start": "01:00", "end": "02:30"}, OFF]
    )

    assert charge_windows(pq1_schedule.parse_records([fake.registers[a] for a in range(48010, 48070)])) == [
        _window(time(1), time(2, 30)),
        _window(time(5), time(6)),
    ]


async def test_overlap_is_reported_and_nothing_is_written() -> None:
    fake = FakePq1({})
    with pytest.raises(HomeAssistantError, match="overlap"):
        await _update_all(
            fake,
            [
                {"enable_force_charge": True, "enable_charge_from_grid": True, "start": "01:00", "end": "03:00"},
                {"enable_force_charge": True, "enable_charge_from_grid": True, "start": "02:00", "end": "04:00"},
            ],
        )
    assert fake.writes == []


# Entities


def _entities(controller: ModbusController) -> dict[str, Any]:
    profile = inverter_connection_type_profile_from_config(controller.inverter_details)
    result: dict[str, Any] = {}
    for entity_type in (SensorEntity, BinarySensorEntity):
        for entity in profile.create_entities(entity_type, controller, filter_depends_on_other_entites=None):
            key = cast(Any, entity).entity_description.key
            if key.startswith("time_period_"):
                controller.register_modbus_entity(cast(Any, entity))
                result[key] = entity
    return result


def _set_schedule(controller: ModbusController, switch: int, *records: tuple[int, ...]) -> None:
    values: dict[int, int | None] = {48000 + i: 0 for i in range(70)}
    values[48000] = switch
    for n, raw in enumerate(records):
        for i, v in enumerate(raw):
            values[48010 + 10 * n + i] = v
    set_registers(controller, values)


def test_entities_show_a_midnight_period_as_one(controller: ModbusController) -> None:
    entities = _entities(controller)
    assert sorted(entities) == sorted(
        f"time_period_{n}_{f}"
        for n in (1, 2)
        for f in ("start", "end", "enable_force_charge", "enable_charge_from_grid")
    )
    _set_schedule(controller, 1, _fc(0, _t(6), 100, 5000), _fc(_t(23), 5947, 100, 5000), REST_OF_DAY)

    assert entities["time_period_1_start"].native_value == time(23)
    assert entities["time_period_1_end"].native_value == time(6)
    assert entities["time_period_1_enable_force_charge"].is_on is True
    assert entities["time_period_1_enable_charge_from_grid"].is_on is True
    assert entities["time_period_1_start"].extra_state_attributes == {"target_soc": 100, "power": 5000}
    assert entities["time_period_2_enable_force_charge"].is_on is False


def test_entities_are_off_while_the_scheduler_is_off(controller: ModbusController) -> None:
    entities = _entities(controller)
    _set_schedule(controller, 0, _fc(_t(2), _t(4)), REST_OF_DAY)

    assert entities["time_period_1_enable_force_charge"].is_on is False
    assert entities["time_period_1_start"].native_value == time(2)


def test_entities_unknown_until_read(controller: ModbusController) -> None:
    entities = _entities(controller)
    assert entities["time_period_1_enable_force_charge"].is_on is None
    assert entities["time_period_1_start"].native_value is None
