"""The FoxESS PQ1's mode schedule: decoding it into charge periods, and building it back.

The PQ1 keeps its schedule as a list of up to 96 records ("time groups") at 48010 + 10 * (N - 1), with
the scheduler switch at 48000. Each record is:

    +0 enabled (0/1)
    +1 start (hour << 8 | minute)
    +2 end (hour << 8 | minute)
    +3 work mode (1 Self Use, 6 Force Charge, others as the Fox app sets them)
    +4 max SoC (high byte) / min SoC on grid (low byte)
    +5 target SoC for the period (fdSoc)
    +6 grid charge power in W (fdPwr); 0 holds the battery (no grid charging, no discharging)
    +7 0
    +8 what to do once the target is reached. Over Modbus only 0 and 1 can be written, and both stand by
       until the period ends. The Fox app stores its other choices as 3, which can't be written, and
       any record write turns every other record's 3 into 0.
    +9 1

Unlike the time groups of the H3 Smart / EVO, the PQ1 only runs the list if it looks like one the Fox
app writes: enabled records in start-time order, not overlapping, followed by a 00:00-23:59 Self Use
record for the rest of the day. A record can't cross midnight. So a charge period can't live in a fixed
group: charge period 1 is the first Force Charge period in time order, and a period that crosses
midnight is stored as two records (00:00-end and start-23:59) and read back as one.

Behaviour checked live on a PQ1-8.0 (master 1.21, manager 1.20): a Force Charge record written this
way starts within 20 s; remote control (46001-46004) overrides it, and when remote control lapses the
inverter goes back to the schedule by itself; editing a running record takes effect without a break.
"""

from dataclasses import dataclass
from dataclasses import replace
from datetime import time

SCHEDULER_SWITCH_ADDRESS = 48000
FIRST_RECORD_ADDRESS = 48010
RECORD_SIZE = 10
MAX_RECORDS = 96
# Records polled for the charge period entities: enough for two charge periods that both cross
# midnight, the rest-of-day record and a few records set in the Fox app.
POLLED_RECORDS = 6
POLLED_ADDRESSES = list(range(SCHEDULER_SWITCH_ADDRESS, FIRST_RECORD_ADDRESS + RECORD_SIZE * POLLED_RECORDS))

WORK_MODE_SELF_USE = 1
WORK_MODE_FORCE_CHARGE = 6
MAX_GRID_CHARGE_POWER = 12000

_MIDNIGHT = time(0, 0)
_END_OF_DAY = time(23, 59)


class Pq1ScheduleError(Exception):
    """The schedule can't be written as asked"""


def record_address(index: int) -> int:
    """Address of record `index` (0-based)"""
    return FIRST_RECORD_ADDRESS + RECORD_SIZE * index


def _time(value: int) -> time | None:
    hour, minute = value >> 8, value & 0xFF
    if hour > 23 or minute > 59:
        return None
    return time(hour, minute)


def _value(t: time) -> int:
    return t.hour << 8 | t.minute


@dataclass(frozen=True)
class Record:
    """One schedule record, as stored"""

    raw: tuple[int, ...]

    @property
    def enabled(self) -> bool:
        return self.raw[0] == 1

    @property
    def in_use(self) -> bool:
        """Enabled, or holding times (a switched-off record the app may switch back on)"""
        return self.raw[0] != 0 or self.raw[1] != 0 or self.raw[2] != 0

    @property
    def start(self) -> time | None:
        return _time(self.raw[1])

    @property
    def end(self) -> time | None:
        return _time(self.raw[2])

    @property
    def work_mode(self) -> int:
        return self.raw[3]

    @property
    def after_target(self) -> int:
        return self.raw[8]

    @property
    def is_rest_of_day(self) -> bool:
        return (
            self.enabled
            and self.work_mode == WORK_MODE_SELF_USE
            and self.start == _MIDNIGHT
            and self.end == _END_OF_DAY
        )

    @property
    def is_force_charge(self) -> bool:
        return self.enabled and self.work_mode == WORK_MODE_FORCE_CHARGE


@dataclass(frozen=True)
class ChargeWindow:
    """A Force Charge period as the user sees it. It may cross midnight."""

    start: time
    end: time
    charge_from_grid: bool
    target_soc: int
    power: int


def parse_records(values: list[int]) -> list[Record]:
    """Split register values (starting at the first record) into records"""
    count = len(values) // RECORD_SIZE
    return [Record(tuple(values[i * RECORD_SIZE : (i + 1) * RECORD_SIZE])) for i in range(count)]


def charge_windows(records: list[Record]) -> list[ChargeWindow]:
    """The Force Charge periods in the schedule, in start order, with midnight halves joined up"""
    windows = [
        ChargeWindow(
            start=r.start,
            end=r.end,
            charge_from_grid=r.raw[6] > 0,
            target_soc=r.raw[5],
            power=r.raw[6],
        )
        for r in records
        if r.is_force_charge and r.start is not None and r.end is not None
    ]
    morning = next((w for w in windows if w.start == _MIDNIGHT and w.end != _END_OF_DAY), None)
    evening = next((w for w in windows if w.end == _END_OF_DAY and w.start != _MIDNIGHT), None)
    if (
        morning is not None
        and evening is not None
        and (morning.target_soc, morning.power) == (evening.target_soc, evening.power)
    ):
        windows.remove(morning)
        windows.remove(evening)
        windows.append(replace(evening, end=morning.end))
    return sorted(windows, key=lambda w: w.start)


def _split(window: ChargeWindow) -> list[tuple[time, time]]:
    if window.start == window.end:
        raise Pq1ScheduleError(f"Charge period {window.start:%H:%M}-{window.end:%H:%M} is empty")
    if window.start < window.end:
        return [(window.start, window.end)]
    parts = []
    if window.end != _MIDNIGHT:
        parts.append((_MIDNIGHT, window.end))
    # 23:59 is the latest a record can end, so a period starting then has no evening part
    if window.start < _END_OF_DAY:
        parts.append((window.start, _END_OF_DAY))
    return parts


def build_records(
    current: list[Record],
    windows: list[ChargeWindow],
    max_soc: int,
    min_soc_on_grid: int,
) -> list[tuple[int, ...]]:
    """Build the new record list: the charge windows and any other periods set in the Fox app, in start
    order, then the rest-of-day record, then the remaining records switched off.

    Force Charge records already there are replaced by `windows`. Records in other work modes are kept
    as they are, and must not overlap the charge windows.
    """
    if any(r.enabled and r.after_target not in (0, 1) for r in current):
        raise Pq1ScheduleError(
            "A schedule period set in the Fox app uses an 'after charging' option other than Standby. "
            "It can't be written over Modbus, and writing the schedule would reset it. Change it to "
            "Standby in the Fox app, or remove that period, then try again."
        )

    soc_limits = (max_soc & 0xFF) << 8 | (min_soc_on_grid & 0xFF)
    entries: list[tuple[time, time, tuple[int, ...]]] = []
    for window in windows:
        for start, end in _split(window):
            power = min(window.power, MAX_GRID_CHARGE_POWER) if window.charge_from_grid else 0
            raw = (1, _value(start), _value(end), WORK_MODE_FORCE_CHARGE, soc_limits, window.target_soc, power, 0, 0, 1)
            entries.append((start, end, raw))
    for r in current:
        if r.enabled and not r.is_force_charge and not r.is_rest_of_day and r.start and r.end:
            entries.append((r.start, r.end, r.raw))

    entries.sort(key=lambda e: (e[0], e[1]))
    for (s1, e1, _), (s2, e2, _) in zip(entries, entries[1:], strict=False):
        if s2 < e1:
            raise Pq1ScheduleError(
                f"Schedule periods {s1:%H:%M}-{e1:%H:%M} and {s2:%H:%M}-{e2:%H:%M} overlap. "
                "The PQ1 only runs a schedule whose periods don't overlap."
            )

    if len(entries) + 1 > MAX_RECORDS:
        raise Pq1ScheduleError(f"The schedule can hold at most {MAX_RECORDS - 1} periods")

    rest_of_day = next((r.raw for r in current if r.is_rest_of_day), None)
    if rest_of_day is None:
        # What the Fox app writes for the rest of the day
        rest_of_day = (1, 0, _value(_END_OF_DAY), WORK_MODE_SELF_USE, soc_limits, 100, 12000, 0, 0, 1)
    elif rest_of_day[8] not in (0, 1):
        rest_of_day = (*rest_of_day[:8], 0, rest_of_day[9])

    result = [e[2] for e in entries] + [rest_of_day]
    for r in current[len(result) :]:
        if r.in_use:
            switched_off = [0, 0, 0, *r.raw[3:]]
            if switched_off[8] not in (0, 1):
                switched_off[8] = 0
            result.append(tuple(switched_off))
        else:
            result.append(r.raw)
    return result


def has_other_periods(records: list[Record]) -> bool:
    """Whether the schedule has enabled periods besides Force Charge and the rest-of-day record"""
    return any(r.enabled and not r.is_force_charge and not r.is_rest_of_day for r in records)
