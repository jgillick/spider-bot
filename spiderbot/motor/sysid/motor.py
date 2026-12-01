"""
ODrive USB connection, motor initialization, cleanup, and error polling.

Wraps the odrive Python library. All attribute paths are for ODrive firmware
compatible with the CAN Simple protocol (GIM6010-8, GIM8108-8, etc.).

Enum values match spider-bot/motor/protocol.py for consistency:
  ControlMode.TORQUE_CONTROL  = 1
  InputMode.PASSTHROUGH       = 1
  AxisState.CLOSED_LOOP_CONTROL = 8
  AxisState.IDLE              = 1
"""

from __future__ import annotations

import threading
import time

try:
    import odrive
    from odrive.enums import AxisState, ControlMode, InputMode
except ImportError:  # pragma: no cover — hardware not present in CI
    odrive = None  # type: ignore[assignment]

    class AxisState:  # type: ignore[no-redef]
        IDLE = 1
        CLOSED_LOOP_CONTROL = 8

    class ControlMode:  # type: ignore[no-redef]
        TORQUE_CONTROL = 1

    class InputMode:  # type: ignore[no-redef]
        PASSTHROUGH = 1


# Axis error codes from ODrive firmware (subset covering common faults)
_AXIS_ERROR_NAMES: dict[int, str] = {
    0x00000001: "INVALID_STATE",
    0x00000002: "DC_BUS_UNDER_VOLTAGE",
    0x00000004: "DC_BUS_OVER_VOLTAGE",
    0x00000008: "CURRENT_MEASUREMENT_TIMEOUT",
    0x00000010: "BRAKE_RESISTOR_DISARMED",
    0x00000020: "MOTOR_DISARMED",
    0x00000040: "MOTOR_FAILED",
    0x00000080: "SENSORLESS_ESTIMATOR_FAILED",
    0x00000100: "ENCODER_FAILED",
    0x00000200: "CONTROLLER_FAILED",
    0x00000400: "POS_CTRL_DURING_SENSORLESS",
    0x00000800: "WATCHDOG_TIMER_EXPIRED",
    0x00001000: "MIN_ENDSTOP_PRESSED",
    0x00002000: "MAX_ENDSTOP_PRESSED",
    0x00004000: "ESTOP_REQUESTED",
    0x00010000: "HOMING_WITHOUT_ENDSTOP",
    0x00020000: "OVER_TEMP",
}


def decode_axis_error(error_code: int) -> str:
    if error_code == 0:
        return "NO_ERROR"
    names = [name for mask, name in _AXIS_ERROR_NAMES.items() if error_code & mask]
    return " | ".join(names) if names else f"UNKNOWN_ERROR(0x{error_code:08X})"


def connect(serial: str | None = None, timeout: float = 10.0):
    """
    Connect to an ODrive controller over USB.

    Args:
        serial: Optional serial number string to target a specific device.
        timeout: Seconds to wait before raising ConnectionError.

    Returns:
        The axis0 object (odrv.axis0).
    """
    if odrive is None:
        raise ImportError("odrive package is not installed. Run: uv sync")

    try:
        odrv = odrive.find_any(
            timeout=timeout,
            **({"serial_number": serial} if serial else {}),
        )
    except Exception as exc:
        raise ConnectionError(
            f"No ODrive found within {timeout}s. "
            "Check USB connection and that the controller is powered."
        ) from exc

    if odrv is None:
        raise ConnectionError(
            f"No ODrive found within {timeout}s. "
            "Check USB connection and that the controller is powered."
        )

    return odrv.axis0


def _run_with_timeout(fn, timeout_s: float, error_msg: str) -> None:
    """Run fn() in a daemon thread; raise TimeoutError if it does not finish in time."""
    exc_holder: list[BaseException | None] = [None]

    def _target() -> None:
        try:
            fn()
        except BaseException as e:  # noqa: BLE001
            exc_holder[0] = e

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        raise TimeoutError(error_msg)
    if exc_holder[0] is not None:
        raise exc_holder[0]  # type: ignore[misc]


def initialize(axis, max_torque: float, state_timeout: float = 5.0) -> None:
    """
    Initialize the motor into torque control / closed-loop mode.

    Sets control_mode and input_mode, then transitions to CLOSED_LOOP_CONTROL.
    Raises TimeoutError if the state transition does not complete within
    state_timeout seconds (default 5 s). Raises RuntimeError on axis fault.
    Prints confirmation on success.
    """
    axis.controller.config.control_mode = ControlMode.TORQUE_CONTROL
    axis.controller.config.input_mode = InputMode.PASSTHROUGH
    axis.controller.input_torque = 0.0
    time.sleep(0.05)

    try:
        _run_with_timeout(
            lambda: setattr(axis, "requested_state", AxisState.CLOSED_LOOP_CONTROL),
            timeout_s=state_timeout,
            error_msg=(
                f"Timed out ({state_timeout}s) waiting for motor to enter "
                "CLOSED_LOOP_CONTROL. Check motor calibration and firmware state."
            ),
        )
    except TimeoutError:
        cleanup(axis)
        raise

    time.sleep(0.2)

    err = poll_errors(axis)
    if err:
        cleanup(axis)
        raise RuntimeError(f"Axis error after initialization: {err}")

    print("Motor initialized: torque control, closed-loop.")
    print(f"Max torque cap: {max_torque:.3f} N·m (motor-side)")


def cleanup(axis) -> None:
    """
    Zero torque and transition the axis to IDLE.

    Designed to be called from finally blocks and signal handlers.
    Swallows exceptions to avoid masking the original error.
    """
    try:
        axis.controller.input_torque = 0.0
        time.sleep(0.05)
        axis.requested_state = AxisState.IDLE
    except Exception:
        pass


def poll_errors(axis) -> str | None:
    """
    Read axis.error and motor/encoder/controller sub-error registers.

    Checks all four ODrive error registers so that faults in sub-systems
    (e.g. ENCODER_FAILED) are detected even before they propagate to axis.error.

    Returns a human-readable string if any error is found, or None if clean.
    """
    checks = [
        ("axis", lambda: axis.error),
        ("motor", lambda: axis.motor.error),
        ("encoder", lambda: axis.encoder.error),
        ("controller", lambda: axis.controller.error),
    ]
    parts: list[str] = []
    for name, getter in checks:
        try:
            code = int(getter())
        except Exception:
            parts.append(f"{name}:COMMUNICATION_ERROR")
            continue
        if code != 0:
            parts.append(f"{name}:{decode_axis_error(code)}")
    return " | ".join(parts) if parts else None
