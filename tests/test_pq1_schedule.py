"""PQ1 schedule writer: group layout and write sequence."""

from datetime import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import voluptuous as vol
from homeassistant.exceptions import HomeAssistantError

from custom_components.foxess_modbus.common.types import InverterModel
from custom_components.foxess_modbus.common.types import RegisterType
from custom_components.foxess_modbus.services import pq1_schedule_service as svc
from custom_components.foxess_modbus.services.pq1_schedule_service import Pq1Period
from custom_components.foxess_modbus.services.pq1_schedule_service import build_groups
from custom_components.foxess_modbus.services.pq1_schedule_service import split_period

REST_OF_DAY = [1, 0, 5947, 1, 25610, 100, 12000, 0, 0, 1]


class FakePq1:
    """Holding registers in a dict; records writes, and refuses anything but 10-register blocks"""

    def __init__(self, registers: dict[int, int], model: InverterModel = InverterModel.PQ1) -> None:
        self.registers = {a: 0 for a in range(48000, 48970)} | {41010: 100, 41011: 10} | registers
        self.inverter_model = model
        self.inverter_capacity = 8000
        self.writes: list[tuple[int, list[int]]] = []

    async def read_registers(self, start: int, count: int, register_type: RegisterType) -> list[int]:
        assert register_type == RegisterType.HOLDING
        return [self.registers[a] for a in range(start, start + count)]

    async def write_registers(self, start: int, values: list[int]) -> None:
        assert len(values) == 10 and (start - 48000) % 10 == 0, "PQ1 only accepts whole 10-register blocks"
        self.writes.append((start, list(values)))
        for i, v in enumerate(values):
            self.registers[start + i] = v

    def group(self, n: int) -> list[int]:
        base = 48010 + 10 * (n - 1)
        return [self.registers[a] for a in range(base, base + 10)]


def _set(registers: dict[int, int], n: int, values: list[int]) -> None:
    for i, v in enumerate(values):
        registers[48010 + 10 * (n - 1) + i] = v


async def _call(fake: FakePq1, **data: Any) -> Any:
    call = SimpleNamespace(data=svc.SET_SCHEDULE_SCHEMA({"inverter": "foxess", **data}))
    with patch.object(svc, "get_controller_from_friendly_name_or_device_id", return_value=fake):
        return await svc.set_schedule([], call, None)  # type: ignore[arg-type]


def test_split_period_across_midnight() -> None:
    assert split_period(time(23, 0), time(6, 0), 100, 8000) == [
        Pq1Period(time(0, 0), time(6, 0), 100, 8000),
        Pq1Period(time(23, 0), time(23, 59), 100, 8000),
    ]
    assert split_period(time(23, 0), time(0, 0), 90, 5000) == [Pq1Period(time(23, 0), time(23, 59), 90, 5000)]
    assert split_period(time(23, 59), time(6, 0), 100, 8000) == [Pq1Period(time(0, 0), time(6, 0), 100, 8000)]
    with pytest.raises(vol.Invalid):
        split_period(time(2, 0), time(2, 0), 100, 8000)


def test_groups_are_in_start_order_and_end_with_rest_of_day() -> None:
    groups = build_groups(
        [Pq1Period(time(23, 0), time(23, 59), 100, 8000), Pq1Period(time(0, 0), time(6, 0), 100, 8000)], 100, 10
    )
    assert groups == [
        [1, 0, 6 << 8, 6, 25610, 100, 8000, 0, 0, 1],
        [1, 23 << 8, 5947, 6, 25610, 100, 8000, 0, 0, 1],
        REST_OF_DAY,
    ]


def test_overlapping_periods_are_refused() -> None:
    with pytest.raises(vol.Invalid, match="overlap"):
        build_groups(
            [Pq1Period(time(1, 0), time(3, 0), 100, 8000), Pq1Period(time(2, 0), time(4, 0), 100, 8000)], 100, 10
        )


async def test_writes_changed_groups_then_switch_last() -> None:
    registers: dict[int, int] = {}
    _set(registers, 1, REST_OF_DAY)
    fake = FakePq1(registers)

    result = await _call(fake, periods=[{"start": "23:00", "end": "06:00", "target_soc": 95}])

    assert [w[0] for w in fake.writes] == [48010, 48020, 48030, 48000]
    assert fake.group(1) == [1, 0, 6 << 8, 6, 25610, 95, 8000, 0, 0, 1]
    assert fake.group(2) == [1, 23 << 8, 5947, 6, 25610, 95, 8000, 0, 0, 1]
    assert fake.group(3) == REST_OF_DAY
    assert fake.writes[-1] == (48000, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert result["groups_written"] == [1, 2, 3]


async def test_same_schedule_writes_nothing() -> None:
    fake = FakePq1({})
    await _call(fake, periods=[{"start": "02:30", "end": "05:30"}])
    fake.writes.clear()

    result = await _call(fake, periods=[{"start": "02:30", "end": "05:30"}])

    assert fake.writes == []
    assert result["scheduler_written"] is False


async def test_groups_left_over_are_switched_off() -> None:
    fake = FakePq1({})
    await _call(fake, periods=[{"start": "01:00", "end": "02:00"}, {"start": "03:00", "end": "04:00"}])
    fake.writes.clear()

    await _call(fake, periods=[])

    assert fake.group(1) == REST_OF_DAY
    assert fake.group(2)[:3] == [0, 0, 0]
    assert fake.group(3)[:3] == [0, 0, 0]
    assert fake.writes[-1][0] == 48000


async def test_cleared_group_keeps_its_settings_but_not_an_unwritable_fallback() -> None:
    registers: dict[int, int] = {}
    _set(registers, 1, [1, 13 << 8, 13 << 8 | 30, 6, 25610, 80, 3003, 0, 3, 1])
    _set(registers, 2, REST_OF_DAY)
    fake = FakePq1(registers)

    await _call(fake, periods=[])

    assert fake.group(1) == REST_OF_DAY
    assert fake.group(2) == [0, 0, 0, 1, 25610, 100, 12000, 0, 0, 1]
    assert [w[0] for w in fake.writes] == [48010, 48020, 48000]


async def test_disable_only_writes_the_switch() -> None:
    registers = {48000: 1}
    _set(registers, 1, REST_OF_DAY)
    fake = FakePq1(registers)

    await _call(fake, enabled=False)

    assert fake.writes == [(48000, [0] * 10)]


async def test_other_models_are_refused() -> None:
    fake = FakePq1({}, model=InverterModel.H1_G2)
    with pytest.raises(HomeAssistantError, match="PQ1"):
        await _call(fake, periods=[])
    assert fake.writes == []


def test_seconds_are_refused() -> None:
    with pytest.raises(vol.Invalid):
        svc.SET_SCHEDULE_SCHEMA({"inverter": "x", "periods": [{"start": "02:30:15", "end": "05:30"}]})
