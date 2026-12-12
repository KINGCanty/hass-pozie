"""Tests for picking the freshest DP across a robot and its dock.

A cordless robot drops offline underwater and its last DPs stay cached, while
its dock keeps relaying live copies of the same DP ids (battery DP 50, status
DP 0). The coordinator must prefer whichever copy was reported most recently.
"""

from __future__ import annotations

from unittest.mock import patch

from homeassistant.components.vacuum import VacuumActivity
from homeassistant.core import HomeAssistant

from custom_components.wybot.binary_sensor import WyBotFullyChargedBinarySensor
from custom_components.wybot.sensor import WyBotRobotBatterySensor
from custom_components.wybot.vacuum import WyBotVacuum
from wybot.dp_models import Battery, CleaningStatus, DockConnectionStatus
from wybot.models import Command

from wybot_platform_helpers import dp, make_coordinator, make_group

IDX = "grp1"
ROBOT_ID = "dev1"
DOCK_ID = "dock1"


def _battery(data: str) -> Battery:
    return dp(Battery, id=50, type=0, len=2, data=data)


def _report(coord, device_id: str, dps: list[dict], at: float) -> None:
    """Feed a reported-DP message from ``device_id`` at monotonic time ``at``."""
    command = Command(**{"cmd": 5, "ts": 0, "dp": dps})
    with patch(
        "custom_components.wybot.wybot_coordinator.time.monotonic", return_value=at
    ):
        coord._merge_reported_dps(device_id, command, "test")


# ---------------------------------------------------------------------------
# WyBotCoordinator.get_dp
# ---------------------------------------------------------------------------


async def test_get_dp_none_group(hass: HomeAssistant) -> None:
    coord, _ = make_coordinator(hass, {})
    assert coord.get_dp(None, Battery) is None


async def test_get_dp_missing_everywhere(hass: HomeAssistant) -> None:
    group = make_group()
    coord, _ = make_coordinator(hass, {IDX: group})
    assert coord.get_dp(group, Battery) is None


async def test_get_dp_robot_only(hass: HomeAssistant) -> None:
    robot = _battery("0264")
    group = make_group(device_dps={"50": robot})
    coord, _ = make_coordinator(hass, {IDX: group})
    assert coord.get_dp(group, Battery) is robot


async def test_get_dp_dock_only(hass: HomeAssistant) -> None:
    dock = _battery("0039")
    group = make_group(docker_dps={"50": dock})
    coord, _ = make_coordinator(hass, {IDX: group})
    assert coord.get_dp(group, Battery) is dock


async def test_get_dp_without_report_times_keeps_robot_first(
    hass: HomeAssistant,
) -> None:
    """With no report times (e.g. HTTP-loaded data) behave like Group.get_dp."""
    robot = _battery("0264")
    group = make_group(device_dps={"50": robot}, docker_dps={"50": _battery("0039")})
    coord, _ = make_coordinator(hass, {IDX: group})
    assert coord.get_dp(group, Battery) is robot


async def test_get_dp_prefers_newer_dock_copy(hass: HomeAssistant) -> None:
    dock = _battery("0039")
    group = make_group(device_dps={"50": _battery("0264")}, docker_dps={"50": dock})
    coord, _ = make_coordinator(hass, {IDX: group})
    coord._dp_reported_at = {ROBOT_ID: {"50": 100.0}, DOCK_ID: {"50": 200.0}}
    assert coord.get_dp(group, Battery) is dock


async def test_get_dp_dock_reported_robot_never(hass: HomeAssistant) -> None:
    dock = _battery("0039")
    group = make_group(device_dps={"50": _battery("0264")}, docker_dps={"50": dock})
    coord, _ = make_coordinator(hass, {IDX: group})
    coord._dp_reported_at = {DOCK_ID: {"50": 200.0}}
    assert coord.get_dp(group, Battery) is dock


async def test_get_dp_prefers_newer_robot_copy(hass: HomeAssistant) -> None:
    robot = _battery("0150")
    group = make_group(device_dps={"50": robot}, docker_dps={"50": _battery("0039")})
    coord, _ = make_coordinator(hass, {IDX: group})
    coord._dp_reported_at = {ROBOT_ID: {"50": 300.0}, DOCK_ID: {"50": 200.0}}
    assert coord.get_dp(group, Battery) is robot


async def test_get_dp_tie_keeps_robot(hass: HomeAssistant) -> None:
    robot = _battery("0150")
    group = make_group(device_dps={"50": robot}, docker_dps={"50": _battery("0039")})
    coord, _ = make_coordinator(hass, {IDX: group})
    coord._dp_reported_at = {ROBOT_ID: {"50": 200.0}, DOCK_ID: {"50": 200.0}}
    assert coord.get_dp(group, Battery) is robot


async def test_get_dp_no_docker_uses_robot(hass: HomeAssistant) -> None:
    robot = _battery("0150")
    group = make_group(device_dps={"50": robot}, with_docker=False)
    coord, _ = make_coordinator(hass, {IDX: group})
    coord._dp_reported_at = {ROBOT_ID: {"50": 1.0}}
    assert coord.get_dp(group, Battery) is robot


async def test_ble_updates_record_report_times(hass: HomeAssistant) -> None:
    group = make_group()
    coord, _ = make_coordinator(hass, {IDX: group})
    with patch(
        "custom_components.wybot.wybot_coordinator.time.monotonic", return_value=42.0
    ):
        coord._update_device_dps_from_ble(
            group, DOCK_ID, [{"id": 50, "type": 0, "len": 2, "data": "0039"}]
        )
    assert coord._dp_reported_at[DOCK_ID]["50"] == 42.0


# ---------------------------------------------------------------------------
# End to end: an underwater clean
# ---------------------------------------------------------------------------


def _underwater_clean(hass: HomeAssistant):
    """Robot reports 'charged 100%' on the dock, then the dock relays a clean."""
    group = make_group()
    coord, _ = make_coordinator(hass, {IDX: group})
    # Before the clean: robot online on its dock, charged, 100 %.
    _report(
        coord,
        ROBOT_ID,
        [
            {"id": 50, "type": 0, "len": 2, "data": "0264"},
            {"id": 0, "type": 4, "len": 1, "data": "01"},
        ],
        at=100.0,
    )
    # Mid-clean: robot is offline underwater; only the dock reports.
    _report(
        coord,
        DOCK_ID,
        [
            {"id": 50, "type": 0, "len": 2, "data": "0039"},
            {"id": 0, "type": 4, "len": 1, "data": "03"},
            {"id": 213, "type": 4, "len": 1, "data": "00"},
        ],
        at=200.0,
    )
    return coord, group


async def test_vacuum_cleaning_while_robot_offline(hass: HomeAssistant) -> None:
    coord, _ = _underwater_clean(hass)
    ent = WyBotVacuum(idx=IDX, coordinator=coord)
    assert ent.activity == VacuumActivity.CLEANING


async def test_robot_battery_follows_dock_relay(hass: HomeAssistant) -> None:
    coord, _ = _underwater_clean(hass)
    sensor = WyBotRobotBatterySensor(idx=IDX, coordinator=coord)
    assert sensor.native_value == 57


async def test_fully_charged_off_while_cleaning(hass: HomeAssistant) -> None:
    coord, _ = _underwater_clean(hass)
    sensor = WyBotFullyChargedBinarySensor(idx=IDX, coordinator=coord)
    assert sensor.is_on is False


async def test_back_on_dock_robot_reports_again(hass: HomeAssistant) -> None:
    """When the robot is back and reports again, its fresh copy wins."""
    coord, group = _underwater_clean(hass)
    _report(
        coord,
        ROBOT_ID,
        [{"id": 50, "type": 0, "len": 2, "data": "0114"}],
        at=300.0,
    )
    _report(
        coord,
        DOCK_ID,
        [{"id": 213, "type": 4, "len": 1, "data": "01"}],
        at=300.0,
    )
    ent = WyBotVacuum(idx=IDX, coordinator=coord)
    assert ent.activity == VacuumActivity.DOCKED
    battery = coord.get_dp(group, Battery)
    assert battery is not None and battery.battery_level == 20
    status = coord.get_dp(group, CleaningStatus)
    assert status is not None and status.data == "03"
    docked = coord.get_dp(group, DockConnectionStatus)
    assert docked is not None and docked.is_docked
