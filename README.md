# PID Tank Level Control Simulator

A real-time tank level control simulation built with Python and tkinter, featuring PID control, automatic gain scheduling, inline Lambda/IMC autotuning, and industrial-style safety interlocks.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)
![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20WSL2-lightgrey)

---

## Features

| Feature | Description |
|---|---|
| **PID Control** | ISA-standard PID with clamping anti-windup, AUTO and MANUAL modes |
| **Gain Scheduling** | Kp and Ki scale automatically with error magnitude for fast large-step response and stable fine control |
| **Lambda / IMC Autotune** | Inline open-loop step-test identification + Lambda tuning — targets ≤ 0.01 m overshoot |
| **Adjustable Outflow** | Torricelli drain coefficient slider; live inflow and outflow readouts |
| **LL Safety Switch** | Low-level interlock closes the outlet valve when tank level drops below threshold |
| **HH Safety Switch** | High-level interlock forces inlet valve to 0 % immediately when level exceeds threshold |
| **Live Gains Display** | Effective Kp, Ki, Kd and gain-scheduling multiplier shown in real time |
| **P&ID Canvas** | Animated tank diagram with valve symbols, level transmitter, alarm badges, and setpoint line |
| **Strip Chart** | Real-time matplotlib chart — level PV/SP and valve MV vs time |

---

## Screenshots

> *(Add screenshot here after first run — `scrot screenshot.png` or Windows Snipping Tool on WSL)*

---

## Installation

### Prerequisites

- Python 3.10 or newer
- A display server (WSLg on Windows 11, or VcXsrv / X410 on Windows 10)

### Install dependencies

```bash
pip install numpy matplotlib
```

Or inside a virtual environment (recommended):

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy matplotlib
```

---

## Usage

### Main simulation

```bash
python tank_pid.py
```

### Standalone autotune (separate window, detailed view)

```bash
python autotune.py
```

---

## How it works

### Process model

The tank is modelled as a single-compartment vessel with a gravity-driven Torricelli outlet:

```
dh/dt = (Qin − Qout) / A

Qin  = (valve_position / 100) × Q_max          [control valve]
Qout = k × √h                                   [Torricelli drain, k user-adjustable]
```

The control valve includes a first-order actuator lag (τ = 2 s). The level sensor adds Gaussian noise (σ = 0.02 m) to mimic a 4-20 mA transmitter.

### PID controller

Standard ISA parallel form with conditional-integration anti-windup:

```
u(t) = Kp·e + Ki·∫e dt + Kd·de/dt
```

Integral accumulation is paused whenever the output is saturated (0–100 %), preventing integrator wind-up on large setpoint changes.

### Gain scheduling

Gains scale linearly with normalised error magnitude:

```
sched   = clamp(|error| / GS_Scale, 0, 1)
Kp_eff  = Kp_base × (1 + GS_Factor × sched)
Ki_eff  = Ki_base × (1 + GS_Factor × sched × 0.5)
```

`GS_Factor = 0` disables scheduling. `GS_Scale` sets the error (m) at which the maximum boost is applied.

### Lambda / IMC autotune

1. **Stabilise** — a rough P+I controller brings the tank to the operating point and records the steady-state valve position (bias MV).
2. **Step test** — a +15 % open-loop step is applied; the PV response is recorded for 160 s.
3. **FOPDT identification** — process gain K, time constant τ, and dead time θ are extracted using the 63.2 % / 86.5 % two-point method.
4. **Lambda tuning** — PI gains are computed from IMC theory:

```
λ       = max(5τ, 8(θ + τ_valve), 30 s)   ← closed-loop time constant
Kp      = τ / [K × (λ + θ)]
Ki      = Kp / τ
Kd      = 0                                 ← PI only (derivative amplifies noise)
```

A large λ ensures the closed-loop setpoint response follows `y(t) ≈ SP·(1 − e^{−t/λ})` — theoretically zero overshoot.

### Safety interlocks

| Switch | Trip condition | Action | Reset condition |
|---|---|---|---|
| LL (Low Level) | PV ≤ LL setpoint | Outlet valve forced **closed** | PV > LL + 0.05 m |
| HH (High Level) | PV ≥ HH setpoint | Inlet valve demand forced to **0 %** | PV < HH − 0.05 m |

Both interlocks use 0.05 m hysteresis to prevent chattering near the threshold.

---

## Project structure

```
pid-tank-control/
├── tank_pid.py     # Main GUI: simulation, PID, gain scheduling, interlocks, autotune block
├── autotune.py     # Standalone autotune window with detailed step-test strip chart
├── requirements.txt
└── README.md
```

---

## License

MIT — see [LICENSE](LICENSE).
