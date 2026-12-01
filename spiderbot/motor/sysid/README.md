# Motor Sysid

A CLI for identifying real motor parameters from a connected ODrive-compatible controller. Run these experiments on the bench, then copy-paste the results into `spider-bot/environment.py` and `model/SpiderBot.urdf` to replace the placeholder friction, damping, and gain values.

## Why

The sim-to-real pipeline uses guessed values for Coulomb friction, viscous damping, and impedance gains. Underestimated Coulomb friction is the most common cause of poor sim-to-real transfer for this class of motor. These scripts give you measured nominal values and principled domain randomization ranges.

## Prerequisites

Dependencies are already declared in `pyproject.toml`. From the repo root:

```
uv sync
```

Connect the motor controller over USB. The motor must be free to rotate through at least ±1 revolution during experiments.

## Before You Start

**Warm up the motor.** Run it for 5–10 minutes at operating temperature before collecting data. Cold measurements will be inaccurate.

## Encoder Frame of Reference

The encoder reports rotor-side turns. This was verified on the bench for GIM8108-8: one full output-shaft revolution read Δpos = 8.23 turns, matching the 8:1 gear ratio. The fitting code divides `vel_estimate` by `--gear-ratio` to get output-shaft velocity.

## Run Experiments

```
python -m hardware.sysid
```

The script connects over USB, initializes torque control mode autonomously, then shows a menu:

```
Sysid Menu:
  1. Rotor inertia (J) + Viscous damping (b)
  2. Coulomb friction (τ_c)
  3. Static friction (τ_static)
  4. Quit
```

**Run in order 1 → 2 → 3.**

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--gear-ratio` | 8 | Rotor turns per output shaft turn (8 for GIM8108-8) |
| `--max-torque` | 1.0 N·m | Cap on all torque commands (motor-side). Raise if the motor stalls before motion onset during Coulomb/static experiments |
| `--trials` | 5 | Trials per experiment per direction. More trials → tighter DR ranges |
| `--kt` | from firmware | Override the torque constant Kt (N·m/A) read from firmware |
| `--serial` | first found | Target a specific controller when multiple are connected |
| `--timeout` | 10 s | USB connection timeout |
| `--poll-interval` | 0.01 s | Encoder polling rate (100 Hz) |

### Save Results

The script prints to stdout only. Capture everything with `tee`:

```
python -m hardware.sysid | tee sysid-results.txt
```

## Output

After each experiment the terminal prints fitted values, trial spread, and two copy-paste blocks:

```
────────────────────────────────────────────────────────────
Coulomb Friction (τ_c)
────────────────────────────────────────────────────────────
  CW:  0.142 N·m  (spread: 0.022)  → DR range: (0.071, 0.213)
  CCW: 0.119 N·m  (spread: 0.023)  → DR range: (0.060, 0.179)

  Maps to: frictionloss in genesis-forge, friction= in URDF <dynamics>

  genesis-forge ActuatorManager:
    frictionloss=NoisyValue(0.1305, 0.0653)

  URDF <dynamics>:
    <dynamics friction="0.1305" />
```

### Parameter Mapping

| Experiment | Measured | genesis-forge param | URDF attribute |
|---|---|---|---|
| 1 | Rotor inertia J | `armature` | `armature=` |
| 1 | Viscous damping b | `damping` | `damping=` |
| 2 | Coulomb friction τ_c | `frictionloss` | `friction=` |
| 3 | Static friction τ_static | (reference only) | — |

Paste the genesis-forge snippets into `spider-bot/environment.py` and the URDF snippets into `model/SpiderBot.urdf`.

## Notes

**CAN latency (`delay_steps`) cannot be measured over USB.** This parameter must be measured separately with a CAN adapter, or estimated: at 500 kbps with a 10 ms encoder broadcast period, `delay_steps = 1` at 50 Hz sim is a reasonable starting point.

**All torque values are motor-side** (before the gearbox). This is the correct reference frame for `armature` in genesis-forge.

**Ctrl-C is handled safely.** The script zeroes `input_torque` and idles the motor before exiting.
