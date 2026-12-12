"""Tests for ignoring a stale DP 11 RETURNING flag once a new clean starts.

DP 11 is a command echo. After a return_to_base it can stay on RETURNING
through the robot docking and the next clean, which used to pin the vacuum
to "returning" for the whole of that clean.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from homeassistant.components.vacuum import VacuumActivity
from homeassistant.core import HomeAssistant

from custom_components.wybot.vacuum import WyBotVacuum
from wybot.dp_models import Battery, CleaningStatus, Dock
from wybot.models import Command

from wybot_platform_helpers import make_coordinator, make_group

IDX = "grp1"
ROBOT_ID = "dev1"
DOCK_ID = "dock1"


def _report(coord, device_id: str, dps: list[dict], at: float) -> None:
    command = Command(**{"cmd": 5, "ts": 0, "dp": dps})
    with patch(
        "custom_components.wybot.wybot_coordinator.time.monotonic", return_value=at
    ):
        coord._merge_reported_dps(device_id, command, "test")


def _status(data: str) -> dict:
    return {"id": 0, "type": 4, "len": 1, "data": data}


def _dock_flag(data: str) -> dict:
    return {"id": 11, "type": 4, "len": 1, "data": data}


def _docked(data: str) -> dict:
    return {"id": 213, "type": 4, "len": 1, "data": data}


def _returned_and_docked(hass: HomeAssistant):
    """A clean, a return command, then the robot back on its dock."""
    group = make_group()
    coord, _ = make_coordinator(hass, {IDX: group})
    _report(coord, DOCK_ID, [_status("03"), _dock_flag("00"), _docked("00")], at=100.0)
    _report(coord, DOCK_ID, [_dock_flag("01")], at=200.0)  # return_to_base echo
    return coord, group


async def test_returning_after_return_command(hass: HomeAssistant) -> None:
    coord, _ = _returned_and_docked(hass)
    ent = WyBotVacuum(idx=IDX, coordinator=coord)
    assert ent.activity == VacuumActivity.RETURNING


async def test_docked_even_with_returning_flag(hass: HomeAssistant) -> None:
    coord, _ = _returned_and_docked(hass)
    _report(coord, DOCK_ID, [_docked("01")], at=300.0)
    ent = WyBotVacuum(idx=IDX, coordinator=coord)
    assert ent.activity == VacuumActivity.DOCKED


async def test_new_clean_via_status_change_ignores_stale_flag(
    hass: HomeAssistant,
) -> None:
    coord, _ = _returned_and_docked(hass)
    _report(coord, DOCK_ID, [_status("01"), _docked("01")], at=300.0)  # parked
    # New clean: status goes back to cleaning; the dock flag is re-reported
    # unchanged by the regular poll.
    _report(coord, DOCK_ID, [_status("03"), _dock_flag("01")], at=400.0)
    ent = WyBotVacuum(idx=IDX, coordinator=coord)
    # Still docked per DP 213 until it updates.
    assert ent.activity == VacuumActivity.DOCKED
    _report(coord, DOCK_ID, [_docked("00"), _dock_flag("01")], at=410.0)
    assert ent.activity == VacuumActivity.CLEANING


async def test_new_clean_via_leaving_dock_ignores_stale_flag(
    hass: HomeAssistant,
) -> None:
    """DP 0 can stay on cleaning throughout; leaving the dock still counts."""
    coord, _ = _returned_and_docked(hass)
    _report(coord, DOCK_ID, [_docked("01")], at=300.0)
    _report(coord, DOCK_ID, [_docked("00"), _status("03"), _dock_flag("01")], at=400.0)
    ent = WyBotVacuum(idx=IDX, coordinator=coord)
    assert ent.activity == VacuumActivity.CLEANING


async def test_starting_status_counts_as_new_clean(hass: HomeAssistant) -> None:
    coord, _ = _returned_and_docked(hass)
    _report(coord, DOCK_ID, [_status("ff")], at=300.0)
    ent = WyBotVacuum(idx=IDX, coordinator=coord)
    assert ent.activity == VacuumActivity.CLEANING


async def test_flag_trusted_without_change_times(hass: HomeAssistant) -> None:
    """Data loaded without reports (e.g. right after a restart) keeps old behaviour."""
    from wybot_platform_helpers import dp

    group = make_group(
        docker_dps={
            "0": dp(CleaningStatus, id=0, type=4, len=1, data="03"),
            "11": dp(Dock, id=11, type=4, len=1, data="01"),
        }
    )
    coord, _ = make_coordinator(hass, {IDX: group})
    ent = WyBotVacuum(idx=IDX, coordinator=coord)
    assert ent.activity == VacuumActivity.RETURNING


async def test_status_changed_before_flag_keeps_returning(
    hass: HomeAssistant,
) -> None:
    """A return sent mid-clean still reads as returning."""
    coord, _ = _returned_and_docked(hass)
    # Poll re-reports the same values; nothing changed after the return.
    _report(coord, DOCK_ID, [_status("03"), _dock_flag("01"), _docked("00")], at=300.0)
    ent = WyBotVacuum(idx=IDX, coordinator=coord)
    assert ent.activity == VacuumActivity.RETURNING


async def test_return_command_marks_flag_fresh(hass: HomeAssistant) -> None:
    """A second return whose echo repeats RETURNING is not treated as stale."""
    coord, group = _returned_and_docked(hass)
    _report(coord, DOCK_ID, [_docked("01")], at=300.0)
    _report(coord, DOCK_ID, [_docked("00"), _dock_flag("01")], at=400.0)
    ent = WyBotVacuum(idx=IDX, coordinator=coord)
    assert ent.activity == VacuumActivity.CLEANING
    coord.async_send_command = AsyncMock(return_value=True)
    with patch(
        "custom_components.wybot.wybot_coordinator.time.monotonic", return_value=500.0
    ):
        await ent.async_return_to_base()
    _report(coord, DOCK_ID, [_dock_flag("01")], at=510.0)
    assert ent.activity == VacuumActivity.RETURNING


async def test_change_times_track_value_changes(hass: HomeAssistant) -> None:
    group = make_group()
    coord, _ = make_coordinator(hass, {IDX: group})
    _report(coord, DOCK_ID, [{"id": 50, "type": 0, "len": 2, "data": "0039"}], at=1.0)
    _report(coord, DOCK_ID, [{"id": 50, "type": 0, "len": 2, "data": "0039"}], at=2.0)
    assert coord.get_dp_changed_at(group, Battery) == 1.0
    assert coord._dp_reported_at[DOCK_ID]["50"] == 2.0
    _report(coord, DOCK_ID, [{"id": 50, "type": 0, "len": 2, "data": "0038"}], at=3.0)
    assert coord.get_dp_changed_at(group, Battery) == 3.0


async def test_changed_at_none_when_missing(hass: HomeAssistant) -> None:
    group = make_group()
    coord, _ = make_coordinator(hass, {IDX: group})
    assert coord.get_dp_changed_at(group, Battery) is None
    assert coord.get_dp_changed_at(None, Battery) is None


async def test_record_without_data_is_safe(hass: HomeAssistant) -> None:
    coord, _ = make_coordinator(hass, {})
    coord.data = None
    coord._record_dps_reported(DOCK_ID, {})
    assert coord._dp_changed_at[DOCK_ID] == {}
