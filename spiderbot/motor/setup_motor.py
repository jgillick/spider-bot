"""
Set up one leg motor's controller over USB: CAN node ID, torque constant and limits.

The controller comes installed with SteadyWin's GIM6010-8 defaults: torque_constant 0.43, 
no torque limit and a 60 A current limit. Run this on each motor, with only that motor on USB.

It sets:
  - CAN node ID (prompted), bitrate and the cyclic heartbeat/encoder messages the bus code
    relies on
  - torque_constant: LEG_MOTOR's measured Kt (spiderbot/locomotion/environment.py,
    from kt_calibration)
  - torque_lim:      the sim's max_force
  - current_lim:     1.2x what torque_lim needs at that Kt
  - thermistors:     driver board (FET) and motor protection on, derating current
                     linearly between the lower and upper limits
  - watchdog:        off, unless --watchdog SECONDS

Then it saves, reboots the controller and reads every value back.

Run:
    python -m spiderbot.motor.setup_motor
    python -m spiderbot.motor.setup_motor --calibrate       # also motor + encoder calibration
    python -m spiderbot.motor.setup_motor --watchdog 0.2
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import Any

from spiderbot.locomotion.leg_motors import CAN_ACTUATOR_MAP, CAN_BITRATE
from spiderbot.motor.kt_calibration import DEFAULT_TORQUE_LIMIT, current_limit_for, sim_motor_spec
from spiderbot.motor.protocol import AxisState
from spiderbot.motor.sysid.motor import decode_axis_error

MAX_NODE_ID = 62  # 6-bit node field; 63 (0x3F) is the broadcast address
HEARTBEAT_RATE_MS = 100
ENCODER_RATE_MS = 10  # CanMotorController reads position/velocity from these
CONNECT_TIMEOUT = 10.0  # s
REBOOT_TIMEOUT = 15.0  # s
MOTOR_CALIBRATION_TIMEOUT = 15.0  # s
ENCODER_CALIBRATION_TIMEOUT = 120.0  # s; the scan alone is ~21 s, plus lock-in
# Thermistor derating: full current below the lower limit, none at the upper (°C)
FET_TEMP_LIMITS = (75.0, 95.0)
MOTOR_TEMP_LIMITS = (95.0, 110.0)


@dataclass
class Setting:
    path: str  # attribute path from the ODrive object, e.g. "axis0.motor.config.torque_lim"
    value: Any
    note: str = ""


def get_path(obj: Any, path: str) -> Any:
    for name in path.split("."):
        obj = getattr(obj, name)
    return obj


def set_path(obj: Any, path: str, value: Any) -> None:
    parent, _, name = path.rpartition(".")
    setattr(get_path(obj, parent), name, value)


def format_value(value: Any) -> str:
    """Short display form; the controller stores floats as float32 (1.016 reads back 1.0160000324)."""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def same_value(a: Any, b: Any) -> bool:
    """Equal, allowing for the controller storing floats as float32."""
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(float(a), float(b), rel_tol=1e-4, abs_tol=1e-6)
    return a == b


def build_settings(
    node_id: int, kt: float, torque_limit: float, watchdog: float | None
) -> list[Setting]:
    current_lim = current_limit_for(torque_limit, kt)
    settings = [
        Setting("axis0.config.can.node_id", node_id, joint_for(node_id)),
        Setting("can.config.baud_rate", CAN_BITRATE),
        Setting("axis0.config.can.heartbeat_rate_ms", HEARTBEAT_RATE_MS),
        Setting("axis0.config.can.encoder_rate_ms", ENCODER_RATE_MS),
        Setting("axis0.motor.config.torque_constant", kt, "N·m/A at the output, measured"),
        Setting("axis0.motor.config.torque_lim", torque_limit, "N·m, the sim's max_force"),
        Setting("axis0.motor.config.current_lim", round(current_lim, 1),
                f"A, 1.2x what {torque_limit:g} N·m needs"),
        Setting("axis0.motor.fet_thermistor.config.enabled", True),
        Setting("axis0.motor.fet_thermistor.config.temp_limit_lower", FET_TEMP_LIMITS[0], "°C"),
        Setting("axis0.motor.fet_thermistor.config.temp_limit_upper", FET_TEMP_LIMITS[1], "°C"),
        Setting("axis0.motor.motor_thermistor.config.enabled", True),
        Setting("axis0.motor.motor_thermistor.config.temp_limit_lower", MOTOR_TEMP_LIMITS[0], "°C"),
        Setting("axis0.motor.motor_thermistor.config.temp_limit_upper", MOTOR_TEMP_LIMITS[1], "°C"),
        Setting("axis0.config.enable_watchdog", watchdog is not None),
    ]
    if watchdog is not None:
        settings.append(Setting("axis0.config.watchdog_timeout", watchdog, "s without a CAN message"))
    return settings


def joint_for(node_id: int) -> str:
    names = [name for name, nid in CAN_ACTUATOR_MAP.items() if nid == node_id]
    return names[0] if names else "not in CAN_ACTUATOR_MAP"


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------


def find_odrive(timeout: float):
    import odrive

    try:
        odrv = odrive.find_any(timeout=timeout)
    except TimeoutError:
        odrv = None
    if odrv is None:
        raise SystemExit(
            "No controller found over USB. Is it powered and plugged in?\n"
            "If you saw LIBUSB_ERROR_ACCESS above, your user can't open the device: add the "
            "udev rule (see hardware/GIM8108-8/README.md), then unplug and replug the USB cable."
        )
    return odrv


def axis_errors(odrv) -> dict[str, int]:
    axis = odrv.axis0
    errors = {
        "axis": getattr(axis, "error", 0),
        "motor": getattr(axis.motor, "error", 0),
        "encoder": getattr(axis.encoder, "error", 0),
        "controller": getattr(axis.controller, "error", 0),
    }
    return {name: code for name, code in errors.items() if code}


def format_errors(errors: dict[str, int]) -> str:
    parts = []
    for name, code in errors.items():
        text = f"{name} 0x{code:x}"
        if name == "axis":
            text += f" ({decode_axis_error(code)})"
        parts.append(text)
    return ", ".join(parts)


def run_state(odrv, state: AxisState, timeout: float) -> None:
    """Request a calibration state and wait for the axis to return to idle."""
    axis = odrv.axis0
    axis.requested_state = int(state)
    time.sleep(0.5)
    start = time.monotonic()
    while (current := int(axis.current_state)) != AxisState.IDLE:
        elapsed = time.monotonic() - start
        if elapsed > timeout:
            axis.requested_state = int(AxisState.IDLE)
            raise TimeoutError(f"{state.name} did not finish within {timeout:.0f} s (aborted)")
        print(f"\r  {elapsed:4.0f} s, state {current}", end="", flush=True)
        time.sleep(0.25)
    print(f"\r  finished in {time.monotonic() - start:.0f} s       ")
    errors = axis_errors(odrv)
    if errors:
        raise RuntimeError(f"{state.name} failed: {format_errors(errors)}")


def calibrate(odrv) -> None:
    cfg = odrv.axis0
    travel = math.degrees(
        cfg.encoder.config.calib_scan_distance
        / cfg.motor.config.pole_pairs
        / cfg.motor.config.gear_ratio
    )
    print(
        "\nCalibration first beeps (motor resistance/inductance), then turns the output"
        f" slowly, up to about {travel:.0f}° each way."
    )
    if input("Is the output free to turn that far (leg off or clear of everything)? [y/N] ").strip().lower() != "y":
        raise SystemExit("Calibration cancelled. Nothing was changed.")

    print("Motor calibration...")
    run_state(odrv, AxisState.MOTOR_CALIBRATION, MOTOR_CALIBRATION_TIMEOUT)
    print(f"  phase_resistance {cfg.motor.config.phase_resistance:.3f} Ω, "
          f"phase_inductance {cfg.motor.config.phase_inductance * 1e6:.0f} µH")
    print("Encoder offset calibration...")
    run_state(odrv, AxisState.ENCODER_OFFSET_CALIBRATION, ENCODER_CALIBRATION_TIMEOUT)
    if not cfg.encoder.is_ready:
        raise RuntimeError("Encoder offset calibration ended but the encoder isn't ready")
    print(f"  phase_offset {cfg.encoder.config.phase_offset}, direction {cfg.encoder.config.direction}")
    cfg.motor.config.pre_calibrated = True
    cfg.encoder.config.pre_calibrated = True
    print("  done; marked motor and encoder as pre-calibrated")


def prompt_node_id(current: int) -> int:
    print("\nCAN node IDs in use (CAN_ACTUATOR_MAP):")
    for name, nid in sorted(CAN_ACTUATOR_MAP.items(), key=lambda item: item[1]):
        print(f"  {nid:>2}  {name}")
    while True:
        raw = input(f"Node ID for this motor [{current}]: ").strip()
        try:
            node_id = int(raw) if raw else current
        except ValueError:
            print(f"  Enter a whole number from 1 to {MAX_NODE_ID}")
            continue
        if 1 <= node_id <= MAX_NODE_ID:
            return node_id
        print(f"  Enter a whole number from 1 to {MAX_NODE_ID}")


def save_and_reboot(odrv):
    """Save, reboot and reconnect. Returns the new device object."""
    serial = odrv.serial_number
    try:
        saved = odrv.save_configuration()
    except Exception:
        saved = None  # newer firmware reboots inside save_configuration()
    if saved is False:
        raise RuntimeError("save_configuration() failed (is the axis idle?)")
    if saved is not None:
        try:
            odrv.reboot()
        except Exception:
            pass  # the USB connection drops as it reboots
    time.sleep(2.0)
    odrv = find_odrive(REBOOT_TIMEOUT)
    if odrv.serial_number != serial:
        raise RuntimeError(
            f"Reconnected to a different controller ({odrv.serial_number:x}, expected "
            f"{serial:x}). Plug in only one motor."
        )
    return odrv


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calibrate", action="store_true",
                   help="run motor and encoder offset calibration first (the output turns)")
    p.add_argument("--torque-limit", type=float, default=DEFAULT_TORQUE_LIMIT,
                   help="torque_lim in N·m (default %(default)s, the sim's max_force)")
    p.add_argument("--watchdog", type=float, metavar="SECONDS",
                   help="enable the watchdog: the motor goes idle after this long without a "
                        "CAN message (e.g. 0.2). Off by default.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.watchdog is not None and not 0.02 <= args.watchdog <= 5.0:
        raise SystemExit("--watchdog should be between 0.02 and 5 seconds")

    sim = sim_motor_spec()
    if sim is None:
        raise SystemExit("Could not read LEG_MOTOR's torque_constant from locomotion/environment.py")
    kt = sim["torque_constant"]

    print("Plug in only the motor you are setting up. Connecting over USB...")
    odrv = find_odrive(CONNECT_TIMEOUT)
    print(f"Connected to controller {odrv.serial_number:x}, "
          f"firmware {odrv.fw_version_major}.{odrv.fw_version_minor}.{odrv.fw_version_revision}, "
          f"bus {odrv.vbus_voltage:.1f} V")

    axis = odrv.axis0
    if axis.current_state != AxisState.IDLE:
        axis.requested_state = int(AxisState.IDLE)
        time.sleep(0.2)
    errors = axis_errors(odrv)
    if errors:
        print(f"⚠️  Existing errors: {format_errors(errors)}. Clearing them.")
        odrv.clear_errors()

    node_id = prompt_node_id(axis.config.can.node_id)

    if args.calibrate:
        calibrate(odrv)
    elif not (axis.motor.config.pre_calibrated and axis.encoder.config.pre_calibrated):
        print("⚠️  Motor or encoder isn't marked pre-calibrated. Rerun with --calibrate "
              "or it will need calibrating on every power-up.")

    settings = build_settings(node_id, kt, args.torque_limit, args.watchdog)
    print(f"\n{'setting':<38}{'now':>12}  {'new':>12}")
    for s in settings:
        now = get_path(odrv, s.path)
        mark = " " if same_value(now, s.value) else "*"
        print(f"{mark} {s.path:<36}{format_value(now):>12}  {format_value(s.value):>12}  {s.note}")
    if input("\nApply and save these? [y/N] ").strip().lower() != "y":
        raise SystemExit("Nothing saved.")

    for s in settings:
        set_path(odrv, s.path, s.value)

    print("Saving and rebooting...")
    odrv = save_and_reboot(odrv)

    wrong = [
        (s, get_path(odrv, s.path)) for s in settings if not same_value(get_path(odrv, s.path), s.value)
    ]
    if wrong:
        for s, now in wrong:
            print(f"❌ {s.path} is {format_value(now)}, expected {format_value(s.value)}")
        raise SystemExit("Some settings didn't stick.")
    print(f"✅ Saved and verified. Node {node_id} ({joint_for(node_id)}), "
          f"torque_constant {kt:.3f}, torque_lim {args.torque_limit:g} N·m.")
    if node_id not in CAN_ACTUATOR_MAP.values():
        print(f"   Add node {node_id} to CAN_ACTUATOR_MAP in spiderbot/locomotion/leg_motors.py.")


if __name__ == "__main__":
    main()
