"""Service to write the PQ1's own mode schedule (time periods) over Modbus.

The PQ1 keeps a list of up to 96 schedule records ("groups") at 48010 + 10 * (N - 1), with the
scheduler switch at 48000. Each group is:

    +0 enabled (0/1)
    +1 start (hour << 8 | minute)
    +2 end (hour << 8 | minute)
    +3 work mode (1 Self Use, 6 Force Charge)
    +4 max SoC (high byte) / min SoC on grid (low byte)
    +5 target SoC for the period (fdSoc)
    +6 grid charge power in W (fdPwr)
    +7 0
    +8 what to do once the target is reached. Only 0 and 1 can be written over Modbus, and
       both mean standby. The Fox app's other choices are stored as 3 and can't be written:
       any group write turns every other group's 3 into 0.
    +9 1

Found on a PQ1-8.0 (master 1.21, manager 1.20), checked against what the Fox app writes:

- Only whole 10-register blocks written with FC16 are accepted. FC06 and shorter writes get no
  reply, so 48000 is written as 48000-48009, last.
- The inverter only acts on the list when it looks like one the app writes: enabled periods in
  start-time order, not overlapping, followed by a 00:00-23:59 Self Use record for the rest of
  the day. Periods written in another order are stored but not run.
- A period can't cross midnight, so one that does is written as two.
- Remote control (46001-46004) takes priority over the schedule. When it lapses, the inverter
  goes back to the schedule by itself.
"""

import logging
from dataclasses import dataclass
from datetime import time
from typing import Any

import voluptuous as vol
from homeassistant.core import HomeAssistant
from homeassistant.core import ServiceCall
from homeassistant.core import ServiceResponse
from homeassistant.core import SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv

from ..common.types import InverterModel
from ..common.types import RegisterType
from ..const import DOMAIN
from ..modbus_controller import ModbusController
from .utils import get_controller_from_friendly_name_or_device_id

_LOGGER: logging.Logger = logging.getLogger(__package__)

SCHEDULER_FLAG_ADDRESS = 48000
GROUP_BASE_ADDRESS = 48010
GROUP_SIZE = 10
MAX_GROUPS = 96
MAX_SOC_ADDRESS = 41010
MIN_SOC_ON_GRID_ADDRESS = 41011

WORK_MODE_SELF_USE = 1
WORK_MODE_FORCE_CHARGE = 6
END_OF_DAY = 23 << 8 | 59

_READ_CHUNK_GROUPS = 5


@dataclass(frozen=True)
class Pq1Period:
    """One Force Charge period that doesn't cross midnight"""

    start: time
    end: time
    target_soc: int
    power: int


def _encode(t: time) -> int:
    return t.hour << 8 | t.minute


def split_period(start: time, end: time, target_soc: int, power: int) -> list[Pq1Period]:
    """Return the period as stored by the inverter: two periods if it crosses midnight"""
    if start == end:
        raise vol.Invalid(f"Period {start:%H:%M}-{end:%H:%M} is empty")
    if start < end:
        return [Pq1Period(start, end, target_soc, power)]
    # 23:59 is the latest time a group can hold, so a period starting then has no evening part
    parts = [Pq1Period(start, time(23, 59), target_soc, power)] if start < time(23, 59) else []
    if end != time(0, 0):
        parts.insert(0, Pq1Period(time(0, 0), end, target_soc, power))
    return parts


def build_groups(periods: list[Pq1Period], max_soc: int, min_soc_on_grid: int) -> list[list[int]]:
    """Build the groups the app would write: periods in start order, then the rest-of-day record"""
    ordered = sorted(periods, key=lambda p: p.start)
    for previous, current in zip(ordered, ordered[1:], strict=False):
        if current.start < previous.end:
            raise vol.Invalid(
                f"Periods {previous.start:%H:%M}-{previous.end:%H:%M} and "
                f"{current.start:%H:%M}-{current.end:%H:%M} overlap"
            )
    if len(ordered) > MAX_GROUPS - 1:
        raise vol.Invalid(f"At most {MAX_GROUPS - 1} periods can be set")

    soc_limits = (max_soc & 0xFF) << 8 | (min_soc_on_grid & 0xFF)
    groups = [
        [1, _encode(p.start), _encode(p.end), WORK_MODE_FORCE_CHARGE, soc_limits, p.target_soc, p.power, 0, 0, 1]
        for p in ordered
    ]
    # The app writes the rest-of-day record with these defaults
    groups.append([1, 0, END_OF_DAY, WORK_MODE_SELF_USE, soc_limits, 100, 12000, 0, 0, 1])
    return groups


def cleared_group(existing: list[int]) -> list[int]:
    """A group switched off, keeping its other fields (+8 only takes 0 or 1)"""
    group = [0, 0, 0, *existing[3:]]
    if group[8] not in (0, 1):
        group[8] = 0
    return group


def _time(value: Any) -> time:
    parsed = cv.time(value)
    if parsed.second != 0:
        raise vol.Invalid("Times must be whole minutes")
    return parsed


_PERIOD_SCHEMA = vol.Schema(
    {
        vol.Required("start"): _time,
        vol.Required("end"): _time,
        vol.Optional("target_soc", default=100): vol.All(vol.Coerce(int), vol.Range(min=10, max=100)),
        vol.Optional("power"): vol.All(vol.Coerce(int), vol.Range(min=0, max=12000)),
    }
)

SET_SCHEDULE_SCHEMA = vol.Schema(
    {
        vol.Required("inverter"): vol.Any(cv.string, None),
        vol.Optional("enabled", default=True): cv.boolean,
        vol.Optional("periods", default=[]): vol.All(cv.ensure_list, [_PERIOD_SCHEMA]),
    }
)


def register(hass: HomeAssistant, controllers: list[ModbusController]) -> None:
    """Register the service with hass"""

    async def _callback(service_data: ServiceCall) -> ServiceResponse:
        return await set_schedule(controllers, service_data, hass)

    hass.services.async_register(
        DOMAIN,
        "set_pq1_schedule",
        _callback,
        SET_SCHEDULE_SCHEMA,
        supports_response=SupportsResponse.OPTIONAL,
    )


async def _read_holding(controller: ModbusController, address: int, count: int) -> list[int]:
    return await controller.read_registers(address, count, RegisterType.HOLDING)


async def set_schedule(
    controllers: list[ModbusController], service_data: ServiceCall, hass: HomeAssistant
) -> ServiceResponse:
    """Write the schedule, touching only the groups that change, and the switch last"""
    controller = get_controller_from_friendly_name_or_device_id(service_data.data["inverter"], controllers, hass)
    if controller.inverter_model != InverterModel.PQ1:
        raise HomeAssistantError("set_pq1_schedule only supports the FoxESS PQ1")

    enabled: bool = service_data.data["enabled"]
    flag = (await _read_holding(controller, SCHEDULER_FLAG_ADDRESS, 1))[0]

    if not enabled:
        if flag != 0:
            await controller.write_registers(SCHEDULER_FLAG_ADDRESS, [0] * GROUP_SIZE)
        return {"enabled": False, "groups_written": [], "scheduler_written": flag != 0}

    periods: list[Pq1Period] = []
    for period in service_data.data["periods"]:
        power = period.get("power", controller.inverter_capacity)
        periods.extend(split_period(period["start"], period["end"], period["target_soc"], min(power, 12000)))

    max_soc, min_soc_on_grid = await _read_holding(controller, MAX_SOC_ADDRESS, 2)
    try:
        wanted = build_groups(periods, max_soc, min_soc_on_grid)
    except vol.Invalid as ex:
        raise HomeAssistantError(str(ex)) from ex

    # Read groups until we are past both the new list and the last group that is in use now
    current: list[list[int]] = []
    while len(current) < MAX_GROUPS:
        count = min(_READ_CHUNK_GROUPS, MAX_GROUPS - len(current))
        values = await _read_holding(controller, GROUP_BASE_ADDRESS + GROUP_SIZE * len(current), GROUP_SIZE * count)
        chunk = [values[i * GROUP_SIZE : (i + 1) * GROUP_SIZE] for i in range(count)]
        current.extend(chunk)
        if len(current) >= len(wanted) and not any(g[0] or g[1] or g[2] for g in chunk):
            break

    target = list(wanted)
    for existing in current[len(wanted) :]:
        target.append(cleared_group(existing) if (existing[0] or existing[1] or existing[2]) else existing)

    written: list[Any] = []
    for index, group in enumerate(target):
        if group != current[index]:
            await controller.write_registers(GROUP_BASE_ADDRESS + GROUP_SIZE * index, list(group))
            written.append(index + 1)

    scheduler_written = bool(written) or flag != 1
    if scheduler_written:
        await controller.write_registers(SCHEDULER_FLAG_ADDRESS, [1] + [0] * (GROUP_SIZE - 1))

    _LOGGER.debug("PQ1 schedule: wrote groups %s, scheduler switch %s", written, scheduler_written)
    return {
        "enabled": True,
        "periods": [
            f"{p.start:%H:%M}-{p.end:%H:%M} to {p.target_soc}% at {p.power} W"
            for p in sorted(periods, key=lambda p: p.start)
        ],
        "groups_written": written,
        "scheduler_written": scheduler_written,
    }
