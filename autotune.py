"""
PID Autotuner — Tank Level System
==================================
Algorithm
---------
Phase 1  STABILISE   : P-only controller brings tank to operating point (2.5 m).
                        Records steady-state MV (bias) once settled.
Phase 2  STEP TEST   : Open-loop MV step (+15 %) applied; PV recorded for 160 s.
Phase 3  IDENTIFY    : FOPDT fit using the 63.2 % / 86.5 % two-point method.
                        K  = ΔPV_∞ / ΔMV          (process steady-state gain)
                        τ  = t₈₆ − t₆₃            (time constant)
                        θ  = t₆₃ − τ              (apparent dead time)
Phase 4  TUNE        : Lambda / IMC PI controller.
                        λ  = max(5τ, 8(θ+τᵥₐₗᵥₑ), 30 s)   → ≈ 0 % overshoot
                        Kp = τ / [K(λ+θ)]
                        Ki = Kp / τ
                        Kd = 0   (derivative omitted — noisy level signal)
Phase 5  VALIDATE    : Closed-loop step test (+1.0 m SP).
                        Measures peak overshoot and reports PASS / FAIL vs 10 mm.

Why Lambda / IMC?
-----------------
Ziegler-Nichols gives ≈ 25 % overshoot. Tyreus-Luyben still gives 5-15 %.
Lambda tuning maps directly to a desired closed-loop time constant λ. With a
pure first-order model, the ideal setpoint response is y(t) = SP·(1−e^{−t/λ})
— zero overshoot by design. A large λ makes the controller sluggish but
guarantees the overshoot constraint even in the presence of model mismatch
and the Torricelli non-linearity.
"""

import tkinter as tk
from tkinter import ttk
from collections import deque

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ── Process constants (match tank_pid.py) ────────────────────────────────────
TANK_AREA    = 1.0
MAX_LEVEL    = 5.0
MAX_FLOW_IN  = 0.15
DRAIN_COEFF  = 0.04
VALVE_TAU    = 2.0
SENSOR_NOISE = 0.02
DT           = 0.1
UPDATE_MS    = 100

# ── Physics models ────────────────────────────────────────────────────────────

class LevelSensor:
    def __init__(self, noise_std=SENSOR_NOISE):
        self.noise_std = noise_std

    def read(self, h: float) -> float:
        return float(np.clip(h + np.random.normal(0, self.noise_std), 0, MAX_LEVEL))


class ControlValve:
    def __init__(self):
        self.demand   = 0.0
        self.position = 0.0

    def set_demand(self, pct: float):
        self.demand = float(np.clip(pct, 0, 100))

    def update(self, dt: float):
        a = dt / (VALVE_TAU + dt)
        self.position += a * (self.demand - self.position)

    @property
    def flow(self) -> float:
        return (self.position / 100) * MAX_FLOW_IN


class Tank:
    def __init__(self, h0: float = 2.5):
        self.level = float(h0)

    def update(self, qin: float, dt: float) -> float:
        qout = DRAIN_COEFF * np.sqrt(max(0.0, self.level))
        self.level = float(np.clip(
            self.level + (qin - qout) * dt / TANK_AREA, 0, MAX_LEVEL))
        return qout


class PIDController:
    def __init__(self, Kp=0.0, Ki=0.0, Kd=0.0):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self._i  = 0.0
        self._pe = 0.0

    def reset(self):
        self._i = 0.0
        self._pe = 0.0

    def compute(self, sp: float, pv: float, dt: float) -> float:
        e   = sp - pv
        d   = (e - self._pe) / dt if dt > 0 else 0.0
        raw = self.Kp * e + self.Ki * self._i + self.Kd * d
        out = float(np.clip(raw, 0, 100))
        if out == raw:
            self._i += e * dt
        self._pe = e
        return out


# ── Autotune state machine ────────────────────────────────────────────────────

class AutotuneEngine:
    OP_LEVEL   = 2.5    # m   target operating level
    STEP_SIZE  = 15.0   # %   open-loop MV step
    STAB_T     = 90.0   # s   max stabilisation time
    STEP_T     = 160.0  # s   step-test recording window
    LAM_FAC    = 5.0    # λ = LAM_FAC × τ
    SETTLE_T   = 50.0   # s   re-settle before validation step
    VAL_STEP   = 1.0    # m   setpoint step for validation
    VAL_T      = 150.0  # s   validation recording window

    def __init__(self):
        self.state    = "IDLE"
        self._t       = 0.0     # global sim time
        self._pt      = 0.0     # phase elapsed time
        self.status   = "Press 'Start Autotune' to begin."
        self.progress = 0.0

        # Stabilisation
        self._bias   = None
        self._spid   = PIDController(Kp=80, Ki=3)
        self._ok_t   = 0.0

        # Step test
        self._step_t0  = None
        self._step_pv0 = None
        self._rt  = []
        self._rpv = []

        # Identified model
        self.K     = None
        self.tau   = None
        self.theta = None
        self.lam   = None

        # Tuned gains
        self.Kp_t = None
        self.Ki_t = None
        self.Kd_t = 0.0

        # Validation
        self._vpid      = None
        self._vsp       = None
        self._vpeak     = -np.inf
        self._vt0       = None
        self._settled   = False
        self.val_t      = []
        self.val_pv     = []
        self.val_sp_arr = []
        self.overshoot  = None

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self):
        self.state  = "STABILISE"
        self._pt    = 0.0
        self._ok_t  = 0.0
        self._spid.reset()
        self.status   = "Phase 1/4 — Stabilising at 2.5 m..."
        self.progress = 0.0

    def step(self, pv: float, dt: float) -> float:
        """Advance one simulation step; returns valve demand (%)."""
        self._t  += dt
        self._pt += dt

        if self.state == "STABILISE":
            return self._run_stabilise(pv, dt)

        elif self.state == "STEP_TEST":
            return self._run_step_test(pv)

        elif self.state == "VALIDATE":
            return self._run_validate(pv, dt)

        return self._bias or 50.0

    # ── Phase handlers ────────────────────────────────────────────────────────

    def _run_stabilise(self, pv, dt):
        mv = self._spid.compute(self.OP_LEVEL, pv, dt)
        if abs(pv - self.OP_LEVEL) < 0.05:
            self._ok_t += dt
        else:
            self._ok_t = 0.0
        self.progress = min(self._pt / self.STAB_T, 1.0)
        if self._ok_t > 25.0 or self._pt >= self.STAB_T:
            self._bias = mv
            self.state = "STEP_TEST"
            self._pt   = 0.0
            self.status = (f"Phase 2/4 — Step applied: "
                           f"bias={self._bias:.1f}% → +{self.STEP_SIZE:.0f}% ...")
        return mv

    def _run_step_test(self, pv):
        if self._step_t0 is None:
            self._step_t0  = self._t
            self._step_pv0 = pv
        rel = self._t - self._step_t0
        self._rt.append(rel)
        self._rpv.append(pv)
        self.progress = min(rel / self.STEP_T, 1.0)
        if rel >= self.STEP_T:
            self._identify()
        return self._bias + self.STEP_SIZE

    def _run_validate(self, pv, dt):
        mv  = self._vpid.compute(self._vsp, pv, dt)
        rel = self._t - self._vt0
        self.val_t.append(rel)
        self.val_pv.append(pv)
        self.val_sp_arr.append(self._vsp)
        # Track peak only after the SP step
        if self._settled and pv > self._vpeak:
            self._vpeak = pv
        self.progress = min(rel / (self.SETTLE_T + self.VAL_T), 1.0)
        # Transition from settle → step
        if not self._settled and rel >= self.SETTLE_T:
            self._settled = True
            self._vsp     = self.OP_LEVEL + self.VAL_STEP
            self._vpeak   = pv
            self._vpid.reset()
            self.status = (f"Phase 4/4 — SP step to {self._vsp:.2f} m. "
                           f"Measuring overshoot...")
        if rel >= self.SETTLE_T + self.VAL_T:
            self._finish_validate()
        return mv

    # ── Identification ────────────────────────────────────────────────────────

    def _identify(self):
        t   = np.array(self._rt)
        pv  = np.array(self._rpv)
        pv0 = self._step_pv0

        # 5-point moving-average filter (reduces noise before pick-off)
        kernel = np.ones(5) / 5
        pvs = np.convolve(pv, kernel, mode='same')

        n        = len(pvs)
        pv_final = float(np.mean(pvs[int(0.85 * n):]))
        dpv      = pv_final - pv0

        if abs(dpv) < 0.05:
            self.status = "ERROR: Response too small — increase STEP_SIZE."
            self.state  = "IDLE"
            return

        self.K = dpv / self.STEP_SIZE   # m per %MV

        # Two-point method: t₆₃ and t₈₆
        t63 = t86 = None
        for i in range(1, n):
            rp = pvs[i-1] - pv0
            rc = pvs[i]   - pv0
            if t63 is None and rc >= 0.632 * dpv:
                f   = (0.632*dpv - rp) / (rc - rp + 1e-12)
                t63 = t[i-1] + f * (t[i] - t[i-1])
            if t63 is not None and t86 is None and rc >= 0.865 * dpv:
                f   = (0.865*dpv - rp) / (rc - rp + 1e-12)
                t86 = t[i-1] + f * (t[i] - t[i-1])
                break

        if t63 is None: t63 = t[-1] * 0.5
        if t86 is None: t86 = t[-1] * 0.85

        self.tau   = max(t86 - t63, 2.0)
        self.theta = max(t63 - self.tau, DT * 2)

        # Lambda / IMC tuning
        # Add valve lag to dead-time estimate (valve τ ≈ extra dead time)
        theta_eff = self.theta + VALVE_TAU
        self.lam  = max(self.LAM_FAC * self.tau, 8 * theta_eff, 30.0)
        self.Kp_t = self.tau  / (self.K * (self.lam + theta_eff))
        self.Ki_t = self.Kp_t / self.tau
        self.Kd_t = 0.0

        self.status = (f"Phase 3/4 — K={self.K:.4f} m/%, "
                       f"τ={self.tau:.1f} s, θ={self.theta:.1f} s, "
                       f"λ={self.lam:.1f} s  →  "
                       f"Kp={self.Kp_t:.3f}, Ki={self.Ki_t:.5f}")

        # Enter validation
        self._vpid    = PIDController(Kp=self.Kp_t, Ki=self.Ki_t, Kd=self.Kd_t)
        self._vsp     = self.OP_LEVEL
        self._vpeak   = -np.inf
        self._vt0     = self._t
        self._settled = False
        self.val_t = []; self.val_pv = []; self.val_sp_arr = []
        self.state  = "VALIDATE"
        self._pt    = 0.0
        self.status = f"Phase 4/4 — Re-settling to {self.OP_LEVEL} m..."

    def _finish_validate(self):
        sp            = self.OP_LEVEL + self.VAL_STEP
        self.overshoot = max(0.0, self._vpeak - sp)
        ok = self.overshoot <= 0.01
        self.state  = "DONE"
        self.progress = 1.0
        self.status = (
            f"COMPLETE — Overshoot = {self.overshoot*1000:.2f} mm  "
            f"({'✓ PASS  ≤ 10 mm' if ok else '✗ FAIL  > 10 mm — increase LAM_FAC'})"
        )


# ── GUI application ───────────────────────────────────────────────────────────

class AutotuneApp(tk.Tk):
    _HIST = 700

    def __init__(self):
        super().__init__()
        self.title("PID Autotune — Tank Level System")
        self.configure(bg="#1e1e2e")
        self.resizable(True, True)

        self.tank   = Tank(h0=2.5)
        self.valve  = ControlValve()
        self.sensor = LevelSensor()
        self.engine = AutotuneEngine()

        self.sim_t  = 0.0
        self.running = False

        self.t_buf  = deque(maxlen=self._HIST)
        self.pv_buf = deque(maxlen=self._HIST)
        self.mv_buf = deque(maxlen=self._HIST)
        self.sp_buf = deque(maxlen=self._HIST)

        self._build_ui()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        chart_frame = tk.Frame(self, bg="#1e1e2e")
        chart_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)

        info_frame = tk.Frame(self, bg="#1e1e2e", width=248)
        info_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 6), pady=6)
        info_frame.pack_propagate(False)

        self._build_chart(chart_frame)
        self._build_info(info_frame)

    def _build_chart(self, parent):
        self.fig = Figure(figsize=(7.2, 5.2), dpi=88, facecolor="#181825")
        self.ax1  = self.fig.add_subplot(211)
        self.ax2  = self.fig.add_subplot(212, sharex=self.ax1)
        self.fig.subplots_adjust(hspace=0.42, left=0.09, right=0.97,
                                 top=0.93, bottom=0.09)

        for ax in (self.ax1, self.ax2):
            ax.set_facecolor("#1e1e2e")
            ax.tick_params(colors="#a6adc8", labelsize=7)
            for sp in ax.spines.values():
                sp.set_color("#45475a")

        self.ax1.set_title("Level — PV & SP", color="#cdd6f4", fontsize=9, pad=3)
        self.ax1.set_ylabel("m", color="#cdd6f4", fontsize=8)
        self.ax1.set_ylim(-0.1, MAX_LEVEL + 0.4)
        self.ax2.set_title("Valve Demand (MV)", color="#cdd6f4", fontsize=9, pad=3)
        self.ax2.set_ylabel("%", color="#cdd6f4", fontsize=8)
        self.ax2.set_xlabel("Simulation time (s)", color="#cdd6f4", fontsize=8)
        self.ax2.set_ylim(-5, 110)

        self.l_pv,  = self.ax1.plot([], [], color="#89b4fa", lw=1.5, label="PV")
        self.l_sp,  = self.ax1.plot([], [], color="#f38ba8", lw=1.0, ls="--", label="SP")
        self.l_fit, = self.ax1.plot([], [], color="#a6e3a1", lw=1.2, ls=":", label="FOPDT fit")
        self.l_lam, = self.ax1.plot([], [], color="#fab387", lw=1.0, ls="-.", label="λ response")
        self.l_mv,  = self.ax2.plot([], [], color="#cba6f7", lw=1.5)

        self.ax1.legend(loc="upper right", fontsize=7,
                        facecolor="#313244", labelcolor="#cdd6f4", framealpha=0.8)

        self._phase_text = self.ax1.text(
            0.01, 0.96, "", transform=self.ax1.transAxes,
            color="#f9e2af", fontsize=7, va="top", ha="left")

        cw = FigureCanvasTkAgg(self.fig, master=parent)
        cw.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._cw = cw

    def _build_info(self, parent):
        tk.Label(parent, text="Autotune", bg="#1e1e2e", fg="#cdd6f4",
                 font=("Courier", 13, "bold")).pack(pady=(10, 3))

        self.lbl_phase = tk.Label(parent, text="● IDLE", bg="#1e1e2e",
                                  fg="#f9e2af", font=("Courier", 9, "bold"))
        self.lbl_phase.pack()

        self.prog_var = tk.DoubleVar(value=0.0)
        ttk.Progressbar(parent, variable=self.prog_var, maximum=1.0,
                        length=210).pack(pady=5)

        self.lbl_status = tk.Label(parent, text="Press Start to begin.",
                                   bg="#1e1e2e", fg="#a6adc8",
                                   font=("Courier", 7), wraplength=230,
                                   justify=tk.LEFT, anchor="nw")
        self.lbl_status.pack(fill=tk.X, padx=6, pady=(0, 8))

        # FOPDT model box
        pbox = tk.LabelFrame(parent, text=" FOPDT Model ",
                             bg="#1e1e2e", fg="#89b4fa",
                             font=("Courier", 8, "bold"), bd=1, relief=tk.GROOVE)
        pbox.pack(fill=tk.X, padx=6, pady=3)
        self.ro_K     = self._ro(pbox, "Process gain K",  "m / %MV")
        self.ro_tau   = self._ro(pbox, "Time const   τ",  "s")
        self.ro_theta = self._ro(pbox, "Dead time    θ",  "s")
        self.ro_lam   = self._ro(pbox, "Lambda       λ",  "s")

        # Tuned gains box
        gbox = tk.LabelFrame(parent, text=" Lambda-Tuned Gains (PI) ",
                             bg="#1e1e2e", fg="#a6e3a1",
                             font=("Courier", 8, "bold"), bd=1, relief=tk.GROOVE)
        gbox.pack(fill=tk.X, padx=6, pady=3)
        self.ro_kp = self._ro(gbox, "Kp", "")
        self.ro_ki = self._ro(gbox, "Ki", "")
        self.ro_kd = self._ro(gbox, "Kd", "(0 — PI only)")

        # Validation box
        vbox = tk.LabelFrame(parent, text=" Validation (+1.0 m step) ",
                             bg="#1e1e2e", fg="#f38ba8",
                             font=("Courier", 8, "bold"), bd=1, relief=tk.GROOVE)
        vbox.pack(fill=tk.X, padx=6, pady=3)
        self.ro_os = self._ro(vbox, "Overshoot", "mm")
        self.ro_ok = self._ro(vbox, "Result",    "")

        # Buttons
        tk.Button(parent, text="▶  Start Autotune",
                  command=self._start,
                  bg="#a6e3a1", fg="#1e1e2e",
                  font=("Courier", 9, "bold"), width=20
                  ).pack(pady=(14, 4))
        tk.Button(parent, text="✕  Close",
                  command=self.destroy,
                  bg="#f38ba8", fg="#1e1e2e",
                  font=("Courier", 9, "bold"), width=20
                  ).pack()

    def _ro(self, parent, label, unit):
        """Single readout row — uses only pack, never grid."""
        row = tk.Frame(parent, bg="#1e1e2e")
        row.pack(fill=tk.X, padx=5, pady=1)
        tk.Label(row, text=f"{label}:", bg="#1e1e2e", fg="#a6adc8",
                 font=("Courier", 8), width=17, anchor="w").pack(side=tk.LEFT)
        var = tk.StringVar(value="—")
        tk.Label(row, textvariable=var, bg="#1e1e2e", fg="#89dceb",
                 font=("Courier", 8, "bold"), anchor="w").pack(side=tk.LEFT)
        if unit:
            tk.Label(row, text=unit, bg="#1e1e2e", fg="#585b70",
                     font=("Courier", 7), anchor="w").pack(side=tk.LEFT, padx=(2, 0))
        return var

    # ── Control flow ──────────────────────────────────────────────────────────

    def _start(self):
        if self.engine.state in ("IDLE", "DONE"):
            self.tank   = Tank(h0=2.5)
            self.valve  = ControlValve()
            self.sensor = LevelSensor()
            self.engine = AutotuneEngine()
            self.sim_t  = 0.0
            for b in (self.t_buf, self.pv_buf, self.mv_buf, self.sp_buf):
                b.clear()
            self.l_fit.set_data([], [])
            self.l_lam.set_data([], [])
            self.engine.start()
            if not self.running:
                self.running = True
                self._loop()

    def _loop(self):
        if not self.running:
            return

        pv = self.sensor.read(self.tank.level)
        mv = self.engine.step(pv, DT)

        self.valve.set_demand(mv)
        self.valve.update(DT)
        self.tank.update(self.valve.flow, DT)
        self.sim_t += DT

        sp = self._current_sp()
        self.t_buf.append(self.sim_t)
        self.pv_buf.append(pv)
        self.mv_buf.append(mv)
        self.sp_buf.append(sp)

        self._update_info()
        self._update_chart()

        if self.engine.state == "DONE":
            self.running = False
        else:
            self.after(UPDATE_MS, self._loop)

    def _current_sp(self):
        e = self.engine
        if e.state in ("STABILISE",):
            return e.OP_LEVEL
        if e.state == "VALIDATE":
            return e._vsp if e._vsp is not None else e.OP_LEVEL
        return e.OP_LEVEL

    # ── Display updates ───────────────────────────────────────────────────────

    def _update_info(self):
        e = self.engine
        self.lbl_phase.config(text=f"● {e.state}")
        self.lbl_status.config(text=e.status)
        self.prog_var.set(e.progress)

        if e.K is not None:
            self.ro_K.set(f"{e.K:.5f}")
            self.ro_tau.set(f"{e.tau:.2f}")
            self.ro_theta.set(f"{e.theta:.2f}")
            self.ro_lam.set(f"{e.lam:.2f}")
        if e.Kp_t is not None:
            self.ro_kp.set(f"{e.Kp_t:.4f}")
            self.ro_ki.set(f"{e.Ki_t:.6f}")
            self.ro_kd.set("0")
        if e.overshoot is not None:
            self.ro_os.set(f"{e.overshoot * 1000:.2f}")
            ok = e.overshoot <= 0.01
            self.ro_ok.set("✓ PASS" if ok else "✗ FAIL")

    def _update_chart(self):
        e  = self.engine
        t  = list(self.t_buf)
        pv = list(self.pv_buf)
        mv = list(self.mv_buf)
        sp = list(self.sp_buf)

        self.l_pv.set_data(t, pv)
        self.l_sp.set_data(t, sp)
        self.l_mv.set_data(t, mv)

        # FOPDT fit overlay — shown once model is identified
        if e.K is not None and e._step_t0 is not None:
            t0  = e._step_t0
            tf  = np.linspace(0, e.STEP_T, 300)
            pv_fit = np.where(
                tf >= e.theta,
                e._step_pv0 + e.K * e.STEP_SIZE * (1 - np.exp(-(tf - e.theta) / e.tau)),
                e._step_pv0
            )
            self.l_fit.set_data(t0 + tf, pv_fit)

        # Lambda ideal closed-loop response — shown during/after VALIDATE step
        if e.lam is not None and e._vt0 is not None and e._settled:
            vsp = e.OP_LEVEL + e.VAL_STEP
            t0v = e._vt0 + e.SETTLE_T
            tv  = np.linspace(0, e.VAL_T, 300)
            pv_lam = vsp - (vsp - e.OP_LEVEL) * np.exp(-tv / e.lam)
            self.l_lam.set_data(t0v + tv, pv_lam)

        if t:
            span = 400
            self.ax1.set_xlim(max(0, t[-1] - span), max(t[-1] + 5, span))
            self.ax2.set_xlim(max(0, t[-1] - span), max(t[-1] + 5, span))

        self._phase_text.set_text(e.state)
        self._cw.draw_idle()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = AutotuneApp()
    app.mainloop()
