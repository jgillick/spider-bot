"""
Tests for spiderbot/motor/kt_calibration.py: the fits, the ramping, and the safety stop.
No hardware needed: the torque holder runs against a fake bus.
"""

import time
from dataclasses import dataclass

import pytest

from spiderbot.motor import kt_calibration as kc
from spiderbot.motor.protocol import AxisState


def test_fit_line_recovers_slope_and_intercept():
    fit = kc.fit_line([1, 2, 3, 4], [2.5, 4.5, 6.5, 8.5])
    assert fit.slope == pytest.approx(2.0)
    assert fit.intercept == pytest.approx(0.5)
    assert fit.r2 == pytest.approx(1.0)


def test_fit_line_needs_spread():
    with pytest.raises(ValueError):
        kc.fit_line([1.0], [2.0])
    with pytest.raises(ValueError):
        kc.fit_line([2.0, 2.0], [1.0, 3.0])


def test_step_toward_limits_each_move():
    assert kc.step_toward(0.0, 1.0, 0.25) == pytest.approx(0.25)
    assert kc.step_toward(1.0, 0.0, 0.25) == pytest.approx(0.75)
    assert kc.step_toward(0.9, 1.0, 0.25) == 1.0


def _results(real_kt=1.0, firmware_kt=0.43, k_w=0.66, idle=4.0, lever=0.2, vbus=44.0):
    out = []
    for commanded in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        iq = commanded / firmware_kt  # firmware turns the command into current
        torque = real_kt * iq
        power = idle + k_w * torque**2
        out.append(
            kc.StepResult(
                commanded=commanded,
                iq=iq,
                bus_voltage=vbus,
                bus_current=power / vbus,
                firmware_torque=firmware_kt * iq,
                scale_kg=torque / (kc.GRAVITY * lever),
                lever=lever,
            )
        )
    return out


def test_analyze_finds_real_kt_and_firmware_correction():
    cal = kc.analyze(_results())
    assert cal.kt.slope == pytest.approx(1.0, rel=1e-6)
    assert cal.kt.intercept == pytest.approx(0.0, abs=1e-6)
    assert cal.power.slope == pytest.approx(0.66, rel=1e-6)
    assert cal.power.intercept == pytest.approx(4.0, rel=1e-6)
    assert cal.firmware_kt == pytest.approx(0.43, rel=1e-6)
    assert cal.firmware_ratio == pytest.approx(1.0 / 0.43, rel=1e-6)
    assert cal.suggested_firmware_kt == pytest.approx(1.0, rel=1e-6)


def test_report_lists_settings_to_apply():
    results = _results()
    sim = {"torque_constant": 0.8, "phase_resistance": 0.44}
    text = kc.format_report(results, kc.analyze(results), sim, torque_limit=18.0)
    assert "Kt (real torque per amp):  1.000" in text
    assert "axis0.motor.config.torque_constant = 1.0000   # was 0.4300" in text
    assert "axis0.motor.config.torque_lim      = 18.0" in text
    assert "axis0.motor.config.current_lim     = 21.6" in text  # 1.2 × 18 / 1.0
    assert "torque_constant = 1.000   # was 0.800" in text
    assert "predicts 0.660 W/N·m²; measured 0.660" in text
    assert "differ by more than" not in text


def test_report_warns_when_power_model_disagrees():
    results = _results(k_w=1.2)
    text = kc.format_report(results, kc.analyze(results), {"torque_constant": 1.0, "phase_resistance": 0.44})
    assert "differ by more than" in text


def test_current_limit_for():
    assert kc.current_limit_for(18.0, 0.5) == pytest.approx(43.2)


def test_read_scale_accepts_kg_and_grams(monkeypatch):
    answers = iter(["oops", "812g", "1.5 kg", "-2.25"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    assert kc.read_scale("") == pytest.approx(0.812)
    assert kc.read_scale("") == pytest.approx(1.5)
    assert kc.read_scale("") == pytest.approx(2.25)


@dataclass
class _State:
    position: float = 1.0
    velocity: float = 0.0
    axis_error: int = 0


class _FakeBus:
    def __init__(self):
        self.state = _State()
        self.torques: list[float] = []
        self.states: list[AxisState] = []

    def get_state(self, node_id):
        return self.state

    def send_torque(self, node_id, torque):
        self.torques.append(torque)

    def send_set_state(self, node_id, state):
        self.states.append(state)

    def request_telemetry(self, node_id, commands):
        pass


def test_holder_ramps_to_target_with_direction():
    bus = _FakeBus()
    holder = kc.TorqueHolder(bus, 1, direction=-1, ramp_rate=20.0)
    holder.start()
    try:
        holder.set_target(1.0)
        assert holder.wait_until_reached(timeout=2.0)
        time.sleep(0.03)
    finally:
        holder.stop()
    sent = bus.torques
    assert sent[-1] == pytest.approx(-1.0)
    steps = [abs(b - a) for a, b in zip(sent, sent[1:])]
    assert max(steps) <= 20.0 / kc.CONTROL_HZ + 1e-9  # never jumps more than one ramp step
    assert holder.fault is None


@pytest.mark.parametrize(
    "change, reason",
    [({"velocity": 3.0}, "rad/s"), ({"position": 1.5}, "turned"), ({"axis_error": 0x40}, "axis error")],
)
def test_holder_trips_to_idle(change, reason):
    bus = _FakeBus()
    holder = kc.TorqueHolder(bus, 1, direction=1, ramp_rate=20.0)
    holder.start()
    holder.set_target(2.0)
    time.sleep(0.05)
    for k, v in change.items():
        setattr(bus.state, k, v)
    assert not holder.wait_until_reached(timeout=1.0)
    holder.stop()
    assert reason in holder.fault
    assert bus.torques[-1] == 0.0
    assert bus.states[-1] == AxisState.IDLE


def test_sim_motor_spec_reads_env_without_genesis():
    spec = kc.sim_motor_spec()
    assert spec["torque_constant"] == pytest.approx(1.0)
    assert spec["phase_resistance"] == pytest.approx(0.439)
