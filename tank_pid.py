"""
PID Tank Level Control — tkinter simulation
Features:
  • PID AUTO / MANUAL control
  • Gain scheduling: Kp & Ki scale up automatically with error magnitude
  • Adjustable outflow coefficient (Torricelli drain)
  • Inline Lambda/IMC autotune
  • Low-Level (LL) switch  → forces outlet valve CLOSED
  • High-Level (HH) switch → forces inlet  valve CLOSED immediately
  • Live active-gains display (Kp_eff, Ki_eff, GS multiplier)
"""

import tkinter as tk
from tkinter import ttk
from collections import deque

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ── Simulation constants ──────────────────────────────────────────────────────
TANK_AREA    = 1.0
MAX_LEVEL    = 5.0
MAX_FLOW_IN  = 0.15
VALVE_TAU    = 2.0
SENSOR_NOISE = 0.02
DT           = 0.1
HISTORY_LEN  = 300
UPDATE_MS    = 100


# ── Physics models ────────────────────────────────────────────────────────────

class LevelSensor:
    def __init__(self, noise_std=SENSOR_NOISE):
        self.noise_std = noise_std

    def read(self, h: float) -> float:
        return float(np.clip(h + np.random.normal(0, self.noise_std), 0, MAX_LEVEL))


class ControlValve:
    def __init__(self, max_flow=MAX_FLOW_IN, tau=VALVE_TAU):
        self.max_flow = max_flow
        self.tau      = tau
        self.demand   = 0.0
        self.position = 0.0

    def set_demand(self, pct: float):
        self.demand = float(np.clip(pct, 0, 100))

    def update(self, dt: float):
        a = dt / (self.tau + dt)
        self.position += a * (self.demand - self.position)

    @property
    def flow(self) -> float:
        return (self.position / 100) * self.max_flow


class Tank:
    """Torricelli drain; drain_coeff and outlet_open are runtime-adjustable."""

    def __init__(self, h0=1.5, drain_coeff=0.04):
        self.level        = float(h0)
        self.drain_coeff  = drain_coeff
        self.outlet_open  = True     # controlled by LL interlock
        self.last_qout    = 0.0

    def update(self, qin: float, dt: float, disturbance: float = 0.0) -> float:
        k = self.drain_coeff if self.outlet_open else 0.0
        self.last_qout = k * np.sqrt(max(0.0, self.level)) + disturbance
        self.level = float(np.clip(
            self.level + (qin - self.last_qout) * dt / TANK_AREA,
            0.0, MAX_LEVEL))
        return self.last_qout


class PIDController:
    """ISA PID with clamping anti-windup."""

    def __init__(self, Kp=50.0, Ki=5.0, Kd=2.0):
        self.Kp = Kp; self.Ki = Ki; self.Kd = Kd
        self._integral = 0.0; self._prev_err = 0.0

    def reset(self):
        self._integral = 0.0; self._prev_err = 0.0

    def compute(self, sp: float, pv: float, dt: float) -> float:
        err    = sp - pv
        d_err  = (err - self._prev_err) / dt if dt > 0 else 0.0
        raw    = self.Kp * err + self.Ki * self._integral + self.Kd * d_err
        output = float(np.clip(raw, 0.0, 100.0))
        if output == raw:
            self._integral += err * dt
        self._prev_err = err
        return output


# ── Inline autotune engine (Lambda / IMC) ────────────────────────────────────

class AutotuneEngine:
    """
    Step-test identification + Lambda/IMC PI tuning.
    Phase 1 — STABILISE: rough P+I drives level to op_level; records bias MV.
    Phase 2 — STEP_TEST: open-loop +STEP_SIZE % step; records PV for STEP_T s.
    DONE    — FOPDT fit (63.2 % / 86.5 % two-point method) → Kp_t, Ki_t.
    """
    STEP_SIZE = 15.0
    STAB_T    = 90.0
    STEP_T    = 160.0
    LAM_FAC   = 5.0

    def __init__(self, op_level: float):
        self.op_level = op_level
        self.state    = "IDLE"
        self._t = self._pt = 0.0
        self.status = "Waiting to start."; self.progress = 0.0
        self._bias = None
        self._spid = PIDController(Kp=80, Ki=3, Kd=0)
        self._ok_t = 0.0
        self._step_t0 = self._step_pv0 = None
        self._rt = []; self._rpv = []
        self.K = self.tau = self.theta = self.lam = None
        self.Kp_t = self.Ki_t = None
        self.error_msg = None

    def start(self):
        self.state = "STABILISE"; self._pt = self._ok_t = 0.0
        self._spid.reset()
        self.status   = f"Phase 1/2 — Stabilising at {self.op_level:.2f} m ..."
        self.progress = 0.0

    def step(self, pv: float, dt: float) -> float:
        self._t += dt; self._pt += dt
        if self.state == "STABILISE":
            mv = self._spid.compute(self.op_level, pv, dt)
            self._ok_t = (self._ok_t + dt) if abs(pv - self.op_level) < 0.05 else 0.0
            self.progress = min(self._pt / self.STAB_T, 1.0)
            if self._ok_t > 20.0 or self._pt >= self.STAB_T:
                self._bias = mv; self.state = "STEP_TEST"; self._pt = 0.0
                self.status = (f"Phase 2/2 — Step applied "
                               f"(bias {self._bias:.1f}% + {self.STEP_SIZE:.0f}%) ...")
            return mv
        elif self.state == "STEP_TEST":
            if self._step_t0 is None:
                self._step_t0 = self._t; self._step_pv0 = pv
            rel = self._t - self._step_t0
            self._rt.append(rel); self._rpv.append(pv)
            self.progress = min(rel / self.STEP_T, 1.0)
            if rel >= self.STEP_T:
                self._identify()
            return self._bias + self.STEP_SIZE
        return self._bias or 50.0

    def _identify(self):
        t   = np.array(self._rt);  pv = np.array(self._rpv)
        pv0 = self._step_pv0
        pvs = np.convolve(pv, np.ones(5) / 5, mode='same')
        n   = len(pvs)
        pv_final = float(np.mean(pvs[int(0.85 * n):])); dpv = pv_final - pv0
        if abs(dpv) < 0.05:
            self.error_msg = "Response too small."; self.state = "DONE"
            self.status = f"ERROR: {self.error_msg}"; self.progress = 1.0; return
        self.K = dpv / self.STEP_SIZE
        t63 = t86 = None
        for i in range(1, n):
            rp = pvs[i-1] - pv0; rc = pvs[i] - pv0
            if t63 is None and rc >= 0.632 * dpv:
                f = (0.632 * dpv - rp) / (rc - rp + 1e-12)
                t63 = t[i-1] + f * (t[i] - t[i-1])
            if t63 is not None and t86 is None and rc >= 0.865 * dpv:
                f = (0.865 * dpv - rp) / (rc - rp + 1e-12)
                t86 = t[i-1] + f * (t[i] - t[i-1]); break
        self.tau   = max((t86 or t[-1] * 0.85) - (t63 or t[-1] * 0.5), 2.0)
        self.theta = max((t63 or t[-1] * 0.5) - self.tau, DT * 2)
        theta_eff  = self.theta + VALVE_TAU
        self.lam   = max(self.LAM_FAC * self.tau, 8 * theta_eff, 30.0)
        self.Kp_t  = self.tau / (self.K * (self.lam + theta_eff))
        self.Ki_t  = self.Kp_t / self.tau
        self.state = "DONE"; self.progress = 1.0
        self.status = (f"Complete — Kp={self.Kp_t:.4f}  Ki={self.Ki_t:.6f}  "
                       f"(K={self.K:.4f} m/%, τ={self.tau:.1f}s, "
                       f"θ={self.theta:.1f}s, λ={self.lam:.1f}s)")


# ── GUI application ───────────────────────────────────────────────────────────

class TankControlApp(tk.Tk):
    _CW, _CH = 300, 440

    def __init__(self):
        super().__init__()
        self.title("PID Tank Level Control")
        self.configure(bg="#1e1e2e")
        self.resizable(True, True)

        # Process objects
        self.tank   = Tank(h0=1.5, drain_coeff=0.04)
        self.valve  = ControlValve()
        self.sensor = LevelSensor()
        self.pid    = PIDController()

        # ── Slider variables ──────────────────────────────────────────────────
        # PID base gains
        self.var_sp    = tk.DoubleVar(value=3.0)
        self.var_kp    = tk.DoubleVar(value=50.0)
        self.var_ki    = tk.DoubleVar(value=5.0)
        self.var_kd    = tk.DoubleVar(value=2.0)
        self.var_man   = tk.DoubleVar(value=0.0)
        # Gain scheduling
        self.var_gs_factor = tk.DoubleVar(value=2.0)   # 0 = off, 5 = 5× max boost
        self.var_gs_scale  = tk.DoubleVar(value=1.0)   # m error at which max boost applies
        # Process
        self.var_drain = tk.DoubleVar(value=0.04)
        self.var_dist  = tk.DoubleVar(value=0.0)
        # Safety interlocks
        self.var_ll    = tk.DoubleVar(value=0.5)        # LL trip level (m)
        self.var_hh    = tk.DoubleVar(value=4.5)        # HH trip level (m)

        # Live-sync traces
        for _v in (self.var_kp, self.var_ki, self.var_kd):
            _v.trace_add("write", self._sync_pid_base)
        self.var_drain.trace_add("write", self._sync_drain)

        # ── Runtime state ─────────────────────────────────────────────────────
        self.running    = False
        self.auto_mode  = True
        self.autotuning = False
        self.at_engine  = None
        self.sim_time   = 0.0

        # Interlock state (with hysteresis)
        self.ll_active = False
        self.hh_active = False

        # Live effective gains (updated each step)
        self.kp_eff  = self.var_kp.get()
        self.ki_eff  = self.var_ki.get()
        self.gs_mult = 1.0

        # Strip-chart history
        self.t_buf  = deque([0.0] * HISTORY_LEN, maxlen=HISTORY_LEN)
        self.pv_buf = deque([1.5] * HISTORY_LEN, maxlen=HISTORY_LEN)
        self.sp_buf = deque([3.0] * HISTORY_LEN, maxlen=HISTORY_LEN)
        self.mv_buf = deque([0.0] * HISTORY_LEN, maxlen=HISTORY_LEN)

        self._build_ui()
        self._draw_tank()

    # ── Traces ────────────────────────────────────────────────────────────────

    def _sync_pid_base(self, *_):
        self.pid.Kp = self.var_kp.get()
        self.pid.Ki = self.var_ki.get()
        self.pid.Kd = self.var_kd.get()

    def _sync_drain(self, *_):
        self.tank.drain_coeff = self.var_drain.get()

    # ── Gain scheduling ───────────────────────────────────────────────────────

    def _scheduled_gains(self, error: float):
        """
        Linear gain scheduling: at |error| = 0, gains = base values.
        At |error| >= gs_scale, gains are boosted by (1 + gs_factor).
        Ki is boosted at half the rate of Kp to limit integrator wind-up.
        Returns (kp_eff, ki_eff, kd_eff, gs_mult).
        """
        base_kp    = self.var_kp.get()
        base_ki    = self.var_ki.get()
        base_kd    = self.var_kd.get()
        gs_factor  = self.var_gs_factor.get()
        gs_scale   = max(self.var_gs_scale.get(), 0.01)

        sched   = min(abs(error) / gs_scale, 1.0)   # 0 → 1
        gs_mult = 1.0 + gs_factor * sched

        kp_eff = base_kp * gs_mult
        ki_eff = base_ki * (1.0 + gs_factor * sched * 0.5)
        kd_eff = base_kd
        return kp_eff, ki_eff, kd_eff, gs_mult

    # ── Safety interlocks ─────────────────────────────────────────────────────

    def _update_interlocks(self, pv: float):
        """
        LL: trips when pv <= ll_sp, resets when pv > ll_sp + 0.05 m (hysteresis).
            Effect: outlet valve forced closed (tank.outlet_open = False).
        HH: trips when pv >= hh_sp, resets when pv < hh_sp - 0.05 m.
            Effect: inlet valve demand forced to 0 % immediately.
        """
        ll_sp = self.var_ll.get()
        hh_sp = self.var_hh.get()

        if not self.ll_active and pv <= ll_sp:
            self.ll_active = True
        elif self.ll_active and pv > ll_sp + 0.05:
            self.ll_active = False

        if not self.hh_active and pv >= hh_sp:
            self.hh_active = True
        elif self.hh_active and pv < hh_sp - 0.05:
            self.hh_active = False

        self.tank.outlet_open = not self.ll_active

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        left  = tk.Frame(self, bg="#1e1e2e")
        right = tk.Frame(self, bg="#1e1e2e")
        left.pack(side=tk.LEFT, fill=tk.BOTH, padx=6, pady=6)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)

        self._build_tank_panel(left)
        self._build_chart(right)
        self._build_controls(right)
        self._build_safety_panel(right)
        self._build_autotune_panel(right)

    # ── Left panel: P&ID + readouts ───────────────────────────────────────────

    def _build_tank_panel(self, parent):
        tk.Label(parent, text="P&ID Diagram", bg="#1e1e2e",
                 fg="#cdd6f4", font=("Courier", 11, "bold")).pack()

        self.canvas = tk.Canvas(parent, width=self._CW, height=self._CH,
                                bg="#11111b", highlightthickness=1,
                                highlightbackground="#45475a")
        self.canvas.pack(pady=4)

        rf = tk.Frame(parent, bg="#1e1e2e")
        rf.pack(fill=tk.X, padx=4)

        # Process values
        self.ro_level   = self._ro(rf, "Level  (PV)", "1.500 m")
        self.ro_sp      = self._ro(rf, "Setpoint   ", "3.000 m")
        self.ro_valve   = self._ro(rf, "Valve (in) ", "0.0 %")
        self.ro_inflow  = self._ro(rf, "Inflow     ", "0.0000 m³/s")
        self.ro_outflow = self._ro(rf, "Outflow    ", "0.0000 m³/s")
        self.ro_err     = self._ro(rf, "Error      ", "0.000 m")
        self.ro_time    = self._ro(rf, "Sim time   ", "0.0 s")

        ttk.Separator(rf, orient="horizontal").pack(fill=tk.X, pady=(4, 2))
        tk.Label(rf, text="Active Gains", bg="#1e1e2e", fg="#6c7086",
                 font=("Courier", 7, "bold")).pack(anchor="w")

        # Live effective gains
        self.ro_kp_eff  = self._ro(rf, "Kp_eff     ", "50.000",  val_color="#a6e3a1")
        self.ro_ki_eff  = self._ro(rf, "Ki_eff     ", "5.000",   val_color="#a6e3a1")
        self.ro_kd_live = self._ro(rf, "Kd         ", "2.000",   val_color="#a6e3a1")
        self.ro_gs_mult = self._ro(rf, "GS Mult    ", "1.00 ×",  val_color="#f9e2af")

        ttk.Separator(rf, orient="horizontal").pack(fill=tk.X, pady=(4, 2))
        tk.Label(rf, text="Interlocks", bg="#1e1e2e", fg="#6c7086",
                 font=("Courier", 7, "bold")).pack(anchor="w")

        self.ro_ll_stat = self._ro(rf, "LL switch  ", "OK",      val_color="#a6e3a1")
        self.ro_hh_stat = self._ro(rf, "HH switch  ", "OK",      val_color="#a6e3a1")

    def _ro(self, parent, label, init, val_color="#89dceb"):
        row = tk.Frame(parent, bg="#1e1e2e")
        row.pack(fill=tk.X, pady=1)
        tk.Label(row, text=f"{label}:", bg="#1e1e2e", fg="#a6adc8",
                 font=("Courier", 9), width=14, anchor="w").pack(side=tk.LEFT)
        var = tk.StringVar(value=init)
        lbl = tk.Label(row, textvariable=var, bg="#1e1e2e", fg=val_color,
                       font=("Courier", 9, "bold"), width=14, anchor="w")
        lbl.pack(side=tk.LEFT)
        return var, lbl   # return both so we can recolor on alarm

    # ── Strip chart ───────────────────────────────────────────────────────────

    def _build_chart(self, parent):
        self.fig = Figure(figsize=(6.2, 3.2), dpi=90, facecolor="#181825")
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212, sharex=self.ax1)
        self.fig.subplots_adjust(hspace=0.48, left=0.10, right=0.97,
                                 top=0.92, bottom=0.13)
        for ax in (self.ax1, self.ax2):
            ax.set_facecolor("#1e1e2e")
            ax.tick_params(colors="#a6adc8", labelsize=7)
            for s in ax.spines.values(): s.set_color("#45475a")

        self.ax1.set_title("Level — PV & SP", color="#cdd6f4", fontsize=8, pad=3)
        self.ax1.set_ylabel("m", color="#cdd6f4", fontsize=8)
        self.ax1.set_ylim(0, MAX_LEVEL + 0.2)
        self.ax2.set_title("Valve Position (MV)", color="#cdd6f4", fontsize=8, pad=3)
        self.ax2.set_ylabel("%", color="#cdd6f4", fontsize=8)
        self.ax2.set_xlabel("Time (s)", color="#cdd6f4", fontsize=8)
        self.ax2.set_ylim(-5, 110)

        t = list(self.t_buf)
        self.line_pv, = self.ax1.plot(t, list(self.pv_buf), color="#89b4fa", lw=1.5, label="PV")
        self.line_sp, = self.ax1.plot(t, list(self.sp_buf), color="#f38ba8", lw=1.0, ls="--", label="SP")
        self.line_mv, = self.ax2.plot(t, list(self.mv_buf), color="#a6e3a1", lw=1.5)

        # LL / HH horizontal lines on level chart
        self.ll_line = self.ax1.axhline(self.var_ll.get(), color="#f9e2af",
                                         lw=0.8, ls=":", label="LL")
        self.hh_line = self.ax1.axhline(self.var_hh.get(), color="#f38ba8",
                                         lw=0.8, ls=":", label="HH")
        self.ax1.legend(loc="upper right", fontsize=7,
                        facecolor="#313244", labelcolor="#cdd6f4", framealpha=0.8)

        # Update chart LL/HH when sliders move
        self.var_ll.trace_add("write", self._update_chart_limits)
        self.var_hh.trace_add("write", self._update_chart_limits)

        self.chart_widget = FigureCanvasTkAgg(self.fig, master=parent)
        self.chart_widget.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _update_chart_limits(self, *_):
        self.ll_line.set_ydata([self.var_ll.get()])
        self.hh_line.set_ydata([self.var_hh.get()])

    # ── Controls ──────────────────────────────────────────────────────────────

    def _build_controls(self, parent):
        box = tk.LabelFrame(parent, text="  Controls  ",
                            bg="#1e1e2e", fg="#cdd6f4",
                            font=("Courier", 9, "bold"), bd=1, relief=tk.GROOVE)
        box.pack(fill=tk.X, pady=(6, 0))

        # Button row (pack only — no grid here)
        br = tk.Frame(box, bg="#1e1e2e")
        br.pack(fill=tk.X, padx=8, pady=(6, 2))

        self.btn_run = tk.Button(br, text="▶  Start", command=self.toggle_run,
                                 width=9, bg="#a6e3a1", fg="#1e1e2e",
                                 font=("Courier", 9, "bold"))
        self.btn_run.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_mode = tk.Button(br, text="Mode: AUTO", command=self.toggle_mode,
                                  width=12, bg="#89b4fa", fg="#1e1e2e",
                                  font=("Courier", 9, "bold"))
        self.btn_mode.pack(side=tk.LEFT, padx=(0, 4))

        tk.Button(br, text="Reset PID", command=self._reset_pid,
                  width=9, bg="#f38ba8", fg="#1e1e2e",
                  font=("Courier", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))

        self.btn_at = tk.Button(br, text="⚙ Auto Tune", command=self.start_autotune,
                                width=11, bg="#cba6f7", fg="#1e1e2e",
                                font=("Courier", 9, "bold"))
        self.btn_at.pack(side=tk.LEFT)

        # Slider groups (grid only inside sf)
        sf = tk.Frame(box, bg="#1e1e2e")
        sf.pack(fill=tk.X, padx=4, pady=(0, 4))

        # PID
        self._section_label(sf, 0, "── PID ──")
        sliders_pid = [
            ("Setpoint (m)",    self.var_sp,         0.0,  MAX_LEVEL, 0.05),
            ("Kp  (base)",      self.var_kp,         0.0,  200.0,     0.5),
            ("Ki  (base)",      self.var_ki,         0.0,   20.0,     0.1),
            ("Kd",              self.var_kd,         0.0,   20.0,     0.1),
            ("Manual MV (%)",   self.var_man,        0.0,  100.0,     1.0),
        ]
        for i, (lbl, var, lo, hi, res) in enumerate(sliders_pid, start=1):
            self._slider_row(sf, i, lbl, var, lo, hi, res)

        # Gain scheduling
        row_gs = 1 + len(sliders_pid)
        self._section_label(sf, row_gs, "── Gain Scheduling ──")
        sliders_gs = [
            ("GS Factor (×)",   self.var_gs_factor,  0.0,   5.0,     0.1),
            ("GS Scale  (m)",   self.var_gs_scale,   0.1,   3.0,     0.05),
        ]
        for i, (lbl, var, lo, hi, res) in enumerate(sliders_gs, start=row_gs + 1):
            self._slider_row(sf, i, lbl, var, lo, hi, res)

        # Process
        row_proc = row_gs + 1 + len(sliders_gs)
        self._section_label(sf, row_proc, "── Process ──")
        sliders_proc = [
            ("Outflow k (m/s)", self.var_drain,      0.005, 0.12,    0.001),
            ("Disturbance",     self.var_dist,      -0.05,  0.05,    0.001),
        ]
        for i, (lbl, var, lo, hi, res) in enumerate(sliders_proc, start=row_proc + 1):
            self._slider_row(sf, i, lbl, var, lo, hi, res)

        sf.columnconfigure(1, weight=1)

    def _section_label(self, parent, row, text):
        tk.Label(parent, text=text, bg="#1e1e2e", fg="#45475a",
                 font=("Courier", 7)).grid(row=row, column=0, columnspan=3,
                                           padx=8, pady=(4, 0), sticky="w")

    def _slider_row(self, parent, row, label, var, lo, hi, _res):
        tk.Label(parent, text=label, bg="#1e1e2e", fg="#a6adc8",
                 font=("Courier", 8), width=18, anchor="w"
                 ).grid(row=row, column=0, padx=(8, 2), pady=2, sticky="w")
        ttk.Scale(parent, from_=lo, to=hi, variable=var,
                  orient=tk.HORIZONTAL, length=250
                  ).grid(row=row, column=1, padx=4, pady=2, sticky="ew")
        disp = tk.StringVar(value=self._fmt(var.get()))
        var.trace_add("write", lambda *_, v=var, d=disp: d.set(self._fmt(v.get())))
        tk.Label(parent, textvariable=disp, bg="#1e1e2e", fg="#89dceb",
                 font=("Courier", 8), width=9, anchor="w"
                 ).grid(row=row, column=2, padx=(2, 8), sticky="w")

    @staticmethod
    def _fmt(v: float) -> str:
        av = abs(v)
        if av >= 100:  return f"{v:.1f}"
        if av >= 10:   return f"{v:.2f}"
        if av >= 1:    return f"{v:.3f}"
        if av >= 0.01: return f"{v:.4f}"
        return f"{v:.5f}"

    # ── Safety interlocks panel ───────────────────────────────────────────────

    def _build_safety_panel(self, parent):
        box = tk.LabelFrame(parent, text="  Safety Interlocks  ",
                            bg="#1e1e2e", fg="#f38ba8",
                            font=("Courier", 9, "bold"), bd=1, relief=tk.GROOVE)
        box.pack(fill=tk.X, pady=(4, 0))

        sf = tk.Frame(box, bg="#1e1e2e")
        sf.pack(fill=tk.X, padx=4, pady=(2, 0))
        self._slider_row(sf, 0, "LL Setpoint (m)", self.var_ll, 0.1, 2.5, 0.1)
        self._slider_row(sf, 1, "HH Setpoint (m)", self.var_hh, 2.5, 4.9, 0.1)
        sf.columnconfigure(1, weight=1)

        # Alarm indicator row (pack only — separate frame)
        ar = tk.Frame(box, bg="#1e1e2e")
        ar.pack(fill=tk.X, padx=10, pady=(4, 6))

        tk.Label(ar, text="Outlet:", bg="#1e1e2e", fg="#a6adc8",
                 font=("Courier", 8)).pack(side=tk.LEFT)
        self.lbl_ll = tk.Label(ar, text=" OPEN ", bg="#313244", fg="#a6e3a1",
                                font=("Courier", 8, "bold"), padx=4, relief=tk.RAISED)
        self.lbl_ll.pack(side=tk.LEFT, padx=(3, 20))

        tk.Label(ar, text="Inlet:", bg="#1e1e2e", fg="#a6adc8",
                 font=("Courier", 8)).pack(side=tk.LEFT)
        self.lbl_hh = tk.Label(ar, text=" OPEN ", bg="#313244", fg="#a6e3a1",
                                font=("Courier", 8, "bold"), padx=4, relief=tk.RAISED)
        self.lbl_hh.pack(side=tk.LEFT, padx=3)

    # ── Autotune status panel ─────────────────────────────────────────────────

    def _build_autotune_panel(self, parent):
        box = tk.LabelFrame(parent, text="  Auto Tune — Lambda / IMC  ",
                            bg="#1e1e2e", fg="#cba6f7",
                            font=("Courier", 9, "bold"), bd=1, relief=tk.GROOVE)
        box.pack(fill=tk.X, pady=(4, 0))

        r1 = tk.Frame(box, bg="#1e1e2e")
        r1.pack(fill=tk.X, padx=8, pady=(4, 0))
        tk.Label(r1, text="Phase:", bg="#1e1e2e", fg="#a6adc8",
                 font=("Courier", 8)).pack(side=tk.LEFT)
        self.at_phase = tk.StringVar(value="IDLE")
        tk.Label(r1, textvariable=self.at_phase, bg="#1e1e2e", fg="#f9e2af",
                 font=("Courier", 8, "bold"), width=12).pack(side=tk.LEFT, padx=(4, 8))
        self.at_prog = tk.DoubleVar(value=0.0)
        ttk.Progressbar(r1, variable=self.at_prog, maximum=1.0,
                        length=200).pack(side=tk.LEFT, fill=tk.X, expand=True)

        r2 = tk.Frame(box, bg="#1e1e2e")
        r2.pack(fill=tk.X, padx=8, pady=1)
        tk.Label(r2, text="Model:", bg="#1e1e2e", fg="#a6adc8",
                 font=("Courier", 8)).pack(side=tk.LEFT)
        self.at_model = tk.StringVar(value="K=—   τ=—   θ=—   λ=—")
        tk.Label(r2, textvariable=self.at_model, bg="#1e1e2e", fg="#89dceb",
                 font=("Courier", 8)).pack(side=tk.LEFT, padx=6)

        r3 = tk.Frame(box, bg="#1e1e2e")
        r3.pack(fill=tk.X, padx=8, pady=1)
        tk.Label(r3, text="Gains:", bg="#1e1e2e", fg="#a6adc8",
                 font=("Courier", 8)).pack(side=tk.LEFT)
        self.at_gains = tk.StringVar(value="Kp=—   Ki=—   Kd=0  (PI only)")
        tk.Label(r3, textvariable=self.at_gains, bg="#1e1e2e", fg="#a6e3a1",
                 font=("Courier", 8, "bold")).pack(side=tk.LEFT, padx=6)

        self.at_status = tk.StringVar(
            value="Press 'Auto Tune' to identify the process and compute Lambda/IMC gains.")
        tk.Label(box, textvariable=self.at_status, bg="#1e1e2e", fg="#6c7086",
                 font=("Courier", 7), wraplength=500, justify=tk.LEFT, anchor="w"
                 ).pack(fill=tk.X, padx=8, pady=(1, 5))

    # ── Tank canvas ───────────────────────────────────────────────────────────

    def _draw_tank(self):
        c = self.canvas
        c.delete("all")

        tx, ty = 85, 70
        tw, th = 130, 270
        wt = 5

        frac = self.tank.level / MAX_LEVEL
        wh   = int(th * frac)
        wy   = ty + th - wh

        # ── Inlet pipe & valve ────────────────────────────────────────────────
        pcx = tx + 40
        c.create_rectangle(pcx - 10, 12, pcx + 10, ty, fill="#585b70", outline="#6c7086")
        vx, vy = pcx, ty - 24
        # HH trip forces inlet closed → show valve red regardless of position
        if self.hh_active:
            vc = "#f38ba8"
            vpos_show = 0.0
        else:
            vc = self._valve_color(self.valve.position)
            vpos_show = self.valve.position
        c.create_polygon(vx-12, vy-10, vx+12, vy-10, vx, vy, fill=vc, outline="#cdd6f4", width=1)
        c.create_polygon(vx-12, vy+10, vx+12, vy+10, vx, vy, fill=vc, outline="#cdd6f4", width=1)
        c.create_text(vx+30, vy, text=f"FV-101\n{vpos_show:.1f}%",
                      fill="#cdd6f4", font=("Courier", 7), justify=tk.LEFT)

        # ── Tank walls ────────────────────────────────────────────────────────
        c.create_rectangle(tx-wt, ty,    tx,       ty+th+wt, fill="#585b70", outline="")
        c.create_rectangle(tx+tw, ty,    tx+tw+wt, ty+th+wt, fill="#585b70", outline="")
        c.create_rectangle(tx-wt, ty+th, tx+tw+wt, ty+th+wt, fill="#585b70", outline="")

        # ── Water fill ────────────────────────────────────────────────────────
        if wh > 0:
            water_col = "#1e66f5" if not self.ll_active else "#3050a0"
            c.create_rectangle(tx, wy, tx+tw, ty+th, fill=water_col, outline="")
            c.create_line(tx, wy, tx+tw, wy, fill="#89b4fa", width=2)
        c.create_rectangle(tx, ty, tx+tw, wy if wh > 0 else ty+th, fill="#11111b", outline="")
        c.create_rectangle(tx-wt, ty, tx+tw+wt, ty+th+wt, outline="#6c7086", width=2, fill="")

        # ── Level graduation marks ────────────────────────────────────────────
        for m in range(6):
            my = ty + th - int(th * m / MAX_LEVEL)
            c.create_line(tx-wt, my, tx-wt-8, my, fill="#a6adc8")
            c.create_text(tx-wt-10, my, text=str(m), fill="#a6adc8", font=("Courier", 7), anchor="e")

        # ── HH setpoint line ──────────────────────────────────────────────────
        hh = self.var_hh.get()
        hh_y = ty + th - int(th * hh / MAX_LEVEL)
        hh_col = "#f38ba8" if self.hh_active else "#5a3040"
        c.create_line(tx, hh_y, tx+tw, hh_y, fill=hh_col, width=1, dash=(3, 3))
        c.create_text(tx+tw+wt+4, hh_y, text="HH", fill=hh_col, font=("Courier", 7), anchor="w")

        # ── LL setpoint line ──────────────────────────────────────────────────
        ll = self.var_ll.get()
        ll_y = ty + th - int(th * ll / MAX_LEVEL)
        ll_col = "#f9e2af" if self.ll_active else "#5a5030"
        c.create_line(tx, ll_y, tx+tw, ll_y, fill=ll_col, width=1, dash=(3, 3))
        c.create_text(tx+tw+wt+4, ll_y, text="LL", fill=ll_col, font=("Courier", 7), anchor="w")

        # ── Setpoint line ─────────────────────────────────────────────────────
        sp   = self.var_sp.get()
        sp_y = ty + th - int(th * sp / MAX_LEVEL)
        c.create_line(tx, sp_y, tx+tw, sp_y, fill="#f38ba8", width=1, dash=(5, 3))
        c.create_text(tx-wt-12, sp_y, text="SP", fill="#f38ba8", font=("Courier", 7), anchor="e")

        # ── Level transmitter ─────────────────────────────────────────────────
        sx    = tx + tw + wt + 28
        dot_y = wy if wh > 0 else ty + th
        c.create_line(sx, ty+10, sx, dot_y, fill="#fab387", width=1, dash=(2, 3))
        c.create_oval(sx-5, dot_y-5, sx+5, dot_y+5, fill="#fab387", outline="#cdd6f4")
        c.create_text(sx+2, dot_y-14, text="LT-101", fill="#fab387", font=("Courier", 7))

        # ── Outlet pipe + valve ───────────────────────────────────────────────
        ox = tx + 50
        outlet_col = "#f38ba8" if self.ll_active else "#585b70"
        c.create_rectangle(ox, ty+th+wt, ox+20, ty+th+wt+30, fill=outlet_col, outline="#6c7086")
        state_txt = "CLOSED" if self.ll_active else f"{self.tank.last_qout:.4f}"
        state_col = "#f38ba8" if self.ll_active else "#89dceb"
        c.create_text(ox+10, ty+th+wt+38, text=state_txt, fill=state_col, font=("Courier", 7))
        c.create_text(ox+10, ty+th+wt+48, text=f"k={self.tank.drain_coeff:.3f}",
                      fill="#6c7086", font=("Courier", 7))

        # ── Level value + alarm badges ────────────────────────────────────────
        c.create_text(tx+tw//2, ty+th//2, text=f"{self.tank.level:.3f} m",
                      fill="#cdd6f4", font=("Courier", 12, "bold"))

        if self.hh_active:
            c.create_rectangle(tx+2, ty+4, tx+tw-2, ty+22, fill="#f38ba8", outline="")
            c.create_text(tx+tw//2, ty+13, text="⚠  HIGH LEVEL  ⚠",
                          fill="#1e1e2e", font=("Courier", 7, "bold"))
        if self.ll_active:
            c.create_rectangle(tx+2, ty+th-22, tx+tw-2, ty+th-4, fill="#f9e2af", outline="")
            c.create_text(tx+tw//2, ty+th-13, text="⚠  LOW LEVEL  ⚠",
                          fill="#1e1e2e", font=("Courier", 7, "bold"))

        # Gain scheduling indicator (top-right corner)
        gs_txt = f"GS: {self.gs_mult:.2f}×"
        gs_col = "#f9e2af" if self.gs_mult > 1.05 else "#45475a"
        c.create_text(tx+tw-4, ty+8, text=gs_txt, fill=gs_col,
                      font=("Courier", 7, "bold"), anchor="e")

        c.create_text(self._CW//2, self._CH - 12, text="TK-101",
                      fill="#6c7086", font=("Courier", 9, "bold"))

    @staticmethod
    def _valve_color(pct: float) -> str:
        if pct > 70: return "#a6e3a1"
        if pct > 30: return "#f9e2af"
        return "#f38ba8"

    # ── Simulation loop ───────────────────────────────────────────────────────

    def _step(self):
        if not self.running:
            return

        sp   = self.var_sp.get()
        dist = self.var_dist.get()
        pv   = self.sensor.read(self.tank.level)

        # Interlock check (updates ll_active, hh_active, tank.outlet_open)
        self._update_interlocks(pv)

        if self.autotuning:
            mv         = self.at_engine.step(pv, DT)
            display_sp = self.at_engine.op_level
            self._update_autotune_display()
            if self.at_engine.state == "DONE":
                self._finish_autotune()
        elif self.auto_mode:
            err = sp - pv
            kp_eff, ki_eff, kd_eff, gs_mult = self._scheduled_gains(err)
            self.kp_eff  = kp_eff
            self.ki_eff  = ki_eff
            self.gs_mult = gs_mult
            # Apply scheduled gains directly to PID before computing
            self.pid.Kp = kp_eff
            self.pid.Ki = ki_eff
            self.pid.Kd = kd_eff
            mv         = self.pid.compute(sp, pv, DT)
            display_sp = sp
        else:
            self.kp_eff  = self.var_kp.get()
            self.ki_eff  = self.var_ki.get()
            self.gs_mult = 1.0
            mv         = self.var_man.get()
            display_sp = sp

        # HH interlock: force inlet closed
        if self.hh_active:
            mv = 0.0

        self.valve.set_demand(mv)
        self.valve.update(DT)
        self.tank.update(self.valve.flow, DT, disturbance=dist)
        self.sim_time += DT

        self.t_buf.append(self.sim_time)
        self.pv_buf.append(pv)
        self.sp_buf.append(display_sp)
        self.mv_buf.append(self.valve.position)

        self._update_readouts(pv, display_sp)
        self._update_interlock_indicators()
        self._draw_tank()
        self._update_chart()
        self.after(UPDATE_MS, self._step)

    def _update_readouts(self, pv, display_sp):
        self.ro_level[0].set(f"{pv:.3f} m")
        self.ro_sp[0].set(f"{display_sp:.2f} m")
        self.ro_valve[0].set(f"{self.valve.position:.1f} %")
        self.ro_inflow[0].set(f"{self.valve.flow:.4f} m³/s")
        self.ro_outflow[0].set(f"{self.tank.last_qout:.4f} m³/s")
        self.ro_err[0].set(f"{display_sp - pv:+.3f} m")
        self.ro_time[0].set(f"{self.sim_time:.1f} s")
        self.ro_kp_eff[0].set(f"{self.kp_eff:.3f}")
        self.ro_ki_eff[0].set(f"{self.ki_eff:.4f}")
        self.ro_kd_live[0].set(f"{self.var_kd.get():.3f}")
        self.ro_gs_mult[0].set(f"{self.gs_mult:.3f} ×")

    def _update_interlock_indicators(self):
        # LL indicator
        if self.ll_active:
            self.lbl_ll.config(text=" CLOSED ", bg="#f9e2af", fg="#1e1e2e")
            self.ro_ll_stat[0].set("⚠ TRIP — outlet closed")
            self.ro_ll_stat[1].config(fg="#f9e2af")
        else:
            self.lbl_ll.config(text=" OPEN ", bg="#313244", fg="#a6e3a1")
            self.ro_ll_stat[0].set("OK")
            self.ro_ll_stat[1].config(fg="#a6e3a1")

        # HH indicator
        if self.hh_active:
            self.lbl_hh.config(text=" CLOSED ", bg="#f38ba8", fg="#1e1e2e")
            self.ro_hh_stat[0].set("⚠ TRIP — inlet closed")
            self.ro_hh_stat[1].config(fg="#f38ba8")
        else:
            self.lbl_hh.config(text=" OPEN ", bg="#313244", fg="#a6e3a1")
            self.ro_hh_stat[0].set("OK")
            self.ro_hh_stat[1].config(fg="#a6e3a1")

    def _update_chart(self):
        t = list(self.t_buf)
        self.line_pv.set_data(t, list(self.pv_buf))
        self.line_sp.set_data(t, list(self.sp_buf))
        self.line_mv.set_data(t, list(self.mv_buf))
        self.ax1.set_xlim(t[0], max(t[-1], 1.0))
        self.ax2.set_xlim(t[0], max(t[-1], 1.0))
        self.chart_widget.draw_idle()

    # ── Autotune control ──────────────────────────────────────────────────────

    def start_autotune(self):
        if self.autotuning:
            return
        self.at_engine  = AutotuneEngine(op_level=self.var_sp.get())
        self.at_engine.start()
        self.autotuning = True
        self.btn_at.config(text="⚙ Tuning...", bg="#f9e2af", state=tk.DISABLED)
        if not self.running:
            self.running = True
            self.btn_run.config(text="⏸  Pause", bg="#f9e2af")
            self._step()

    def _update_autotune_display(self):
        eng = self.at_engine
        self.at_phase.set(eng.state)
        self.at_prog.set(eng.progress)
        self.at_status.set(eng.status)
        if eng.K is not None:
            self.at_model.set(f"K={eng.K:.4f} m/%   τ={eng.tau:.1f}s   "
                              f"θ={eng.theta:.1f}s   λ={eng.lam:.1f}s")
        if eng.Kp_t is not None:
            self.at_gains.set(f"Kp={eng.Kp_t:.4f}   Ki={eng.Ki_t:.6f}   Kd=0")

    def _finish_autotune(self):
        self.autotuning = False
        eng = self.at_engine
        if eng.Kp_t is not None:
            self.var_kp.set(round(eng.Kp_t, 4))
            self.var_ki.set(round(eng.Ki_t, 6))
            self.var_kd.set(0.0)
            self.auto_mode = True
            self.btn_mode.config(text="Mode: AUTO", bg="#89b4fa")
            self.pid.reset()
        self.at_phase.set("DONE")
        self.at_prog.set(1.0)
        self.btn_at.config(text="⚙ Auto Tune", bg="#cba6f7", state=tk.NORMAL)

    # ── Button callbacks ──────────────────────────────────────────────────────

    def toggle_run(self):
        self.running = not self.running
        if self.running:
            self.btn_run.config(text="⏸  Pause", bg="#f9e2af")
            self._step()
        else:
            self.btn_run.config(text="▶  Start", bg="#a6e3a1")

    def toggle_mode(self):
        if self.autotuning:
            return
        self.auto_mode = not self.auto_mode
        if self.auto_mode:
            self.btn_mode.config(text="Mode: AUTO",   bg="#89b4fa")
            self.pid.reset()
        else:
            self.gs_mult = 1.0
            self.btn_mode.config(text="Mode: MANUAL", bg="#f9e2af")

    def _reset_pid(self):
        self.pid.reset()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = TankControlApp()
    app.mainloop()
