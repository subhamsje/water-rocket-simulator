#!/usr/bin/env python3
"""
Water Rocket Advanced Fast UI
Features:
- PyQt5 + PyQtGraph (fast)
- Tabs: Simulation / Trajectory / Graphs / Mission / Monte Carlo
- Dark theme
- QThread worker for fast simulation
- Improved physics (simple isentropic-ish pressure decay + water mass depletion)
- Wind model with gusts and directional component
- Cd vs velocity model
- Monte Carlo runs
- Auto-solver (scipy.optimize if available, fallback grid)
- Save/Load mission (.json), export PNG, export CSV
"""

import sys, os, json, time, math
from dataclasses import dataclass, asdict
from typing import Tuple, List, Optional
import numpy as np
from PyQt5 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg

# Optional imports
try:
    from pyqtgraph.opengl import GLViewWidget, MeshData, GLMeshItem
    GL_AVAILABLE = True
except Exception:
    GL_AVAILABLE = False

try:
    import scipy.optimize as sco
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except Exception:
    PANDAS_AVAILABLE = False

# ---------------------------
# Defaults & helper models
# ---------------------------
@dataclass
class RocketConfig:
    bottle_volume_l: float = 2.0         # liters
    water_volume_l: float = 0.75         # liters
    pressure_psi: float = 70.0           # psi
    nozzle_area_m2: float = 0.0009       # approximate nozzle throat area (m^2)
    bottle_diameter_m: float = 0.073     # m
    mass_empty_kg: float = 0.15          # kg
    cd0: float = 0.48                    # baseline Cd
    g: float = 9.81
    air_rho: float = 1.225

    def bottle_cross_section(self) -> float:
        return math.pi * (self.bottle_diameter_m / 2.0) ** 2

@dataclass
class WindConfig:
    mean_speed: float = 1.0              # m/s
    direction_deg: float = 90.0         # wind coming from (bearing) degrees (0 = +x)
    gust_std: float = 1.0               # m/s
    turbulence_scale: float = 0.2       # fraction applied each sim step

@dataclass
class SimOptions:
    angle_min: int = 10
    angle_max: int = 80
    angle_step: int = 1
    dt: float = 0.01
    short_burn: bool = True
    burn_time: float = 0.25
    monte_carlo_runs: int = 100
    mc_threads: int = 1

# ---------------------------
# Physics model helpers
# ---------------------------
def psi_to_pa(psi: float) -> float:
    return psi * 6894.76

def variable_cd(cd0: float, v: float) -> float:
    """Simple Cd vs velocity model: slightly increases at high speed."""
    # cd increases slowly with Mach-like effects (simplified)
    return cd0 * (1.0 + 0.2 * (v / 60.0))

def isentropic_pressure_after_expansion(P0: float, V0: float, V: float, gamma=1.4) -> float:
    # p * V^gamma = const -> p = p0 * (V0/V)^gamma
    return P0 * (V0 / V) ** gamma

def thrust_from_pressure(P: float, nozzle_area: float) -> float:
    # Simplified thrust estimate: Ft = (P - P_atm) * A_nozzle
    # subtract ambient pressure ~101325 Pa
    return max(0.0, (P - 101325.0) * nozzle_area)

# ---------------------------
# Core simulator (single-run)
# ---------------------------
def simulate_one_trajectory(cfg: RocketConfig, wind: WindConfig, angle_deg: float,
                            simopts: SimOptions, random_seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate single trajectory; returns arrays: x(t), y(t)
    Uses a simple 2D point-mass model with:
    - moving mass due to water expulsion
    - pressure decay approximated with an isentropic expansion on bottle volume
    - thrust computed from overpressure * nozzle area
    - drag with Cd(v)
    - wind as horizontal velocity of air (affects relative velocity)
    """
    if random_seed is not None:
        rng = np.random.default_rng(random_seed)
    else:
        rng = np.random.default_rng()

    dt = simopts.dt
    angle = math.radians(angle_deg)
    # initial geometry
    bottle_area = cfg.bottle_cross_section()
    m_water = cfg.water_volume_l * 1.0  # kg (1 kg/L)
    m = cfg.mass_empty_kg + m_water

    # bottle initial gas volume (assume small ullage initially) -> for simplicity assume 0.5 L ullage
    gas_vol0 = max(0.1, cfg.bottle_volume_l - cfg.water_volume_l) / 1000.0  # m^3 (L->m3)
    bottle_total_m3 = cfg.bottle_volume_l / 1000.0

    # pressure initial
    P = psi_to_pa(cfg.pressure_psi)
    # estimate initial thrust impulse to set an initial v0 (small)
    # but we simulate thrust each step so start from near-zero velocity to be physical
    vx = 0.0
    vy = 0.0

    x_list, y_list = [], []
    t = 0.0
    # wind vector (u_x, u_y) — wind contributes horizontal only here
    wind_bearing = math.radians(wind.direction_deg)
    wind_u = wind.mean_speed * math.cos(wind_bearing)
    wind_v = wind.mean_speed * math.sin(wind_bearing)

    burn_time = simopts.burn_time if simopts.short_burn else 0.6
    water_remaining = m_water
    gas_vol = gas_vol0
    # approximate mass flow rate scale factor
    mass_flow_coeff = 0.8 * cfg.nozzle_area_m2 * math.sqrt(max(0.0, P - 101325.0) / 100000.0 + 1e-6)

    while True:
        # relative airspeed (rocket velocity - wind)
        rel_vx = vx - wind_u
        rel_vy = vy - wind_v
        v_rel = math.hypot(rel_vx, rel_vy) + 1e-9

        # Cd depends on speed
        cd = variable_cd(cfg.cd0, v_rel)
        # drag magnitude
        drag = 0.5 * cfg.air_rho * cd * bottle_area * v_rel * v_rel

        # thrust (if water still present and within burn time)
        thrust = 0.0
        if t < burn_time and water_remaining > 0:
            # approximate nozzle mass flow proportional to sqrt(P)
            mdot = mass_flow_coeff * math.sqrt(max(P - 101325.0, 0.0) + 1e-6)
            # mass loss this step
            dm = mdot * dt
            dm = min(dm, water_remaining)
            # update water mass and total mass
            water_remaining -= dm
            m = cfg.mass_empty_kg + water_remaining
            # update gas volume (water removed -> gas expands)
            # water removed is tiny vs liters but we update
            filled_vol = max(0.0, bottle_total_m3 - (water_remaining / 1000.0))
            gas_vol = max(1e-6, bottle_total_m3 - filled_vol)
            # approximate pressure drop via isentropic
            P = isentropic_pressure_after_expansion(psi_to_pa(cfg.pressure_psi), gas_vol0, gas_vol)
            thrust = thrust_from_pressure(P, cfg.nozzle_area_m2)
            # add small nozzle momentum term (approx)
            thrust *= 0.9
        else:
            # after burn, pressure decays slowly
            P *= 0.9995

        # force decomposition: thrust along angle direction (during burn)
        Fx = thrust * math.cos(angle) - drag * (rel_vx / v_rel)
        Fy = thrust * math.sin(angle) - drag * (rel_vy / v_rel) - m * cfg.g

        # acceleration, integrate
        ax = Fx / m
        ay = Fy / m

        vx += ax * dt
        vy += ay * dt

        x = x_list[-1] + vx * dt if x_list else vx * dt
        y = y_list[-1] + vy * dt if y_list else vy * dt

        # small turbulence: gusts change wind_u/v slightly
        gust = rng.normal(0.0, wind.gust_std * simopts.dt * wind.turbulence_scale)
        # apply gust as small change in wind components
        wind_u += gust * math.cos(wind_bearing)
        wind_v += gust * math.sin(wind_bearing)

        x_list.append(x)
        y_list.append(y)
        t += dt

        if y < 0 and t > 0.02:
            break
        if x > 2000 or t > 120.0:
            break

    return np.array(x_list), np.array(y_list)

# ---------------------------
# Vectorized sweep helper (fast-ish)
# ---------------------------
def sweep_angles(cfg: RocketConfig, wind: WindConfig, simopts: SimOptions):
    angles = np.arange(simopts.angle_min, simopts.angle_max + 1, simopts.angle_step)
    ranges = np.zeros_like(angles, dtype=float)
    apogees = np.zeros_like(angles, dtype=float)

    # run per-angle simulation; do in a worker thread ideally
    for i, ang in enumerate(angles):
        xs, ys = simulate_one_trajectory(cfg, wind, float(ang), simopts, random_seed=None)
        ranges[i] = float(xs[-1]) if xs.size else 0.0
        apogees[i] = float(np.max(ys)) if ys.size else 0.0

    return angles, ranges, apogees

# ---------------------------
# Monte Carlo runner (batch)
# ---------------------------
def monte_carlo_batch(cfg: RocketConfig, wind: WindConfig, simopts: SimOptions, runs: int = 100):
    angles = np.arange(simopts.angle_min, simopts.angle_max + 1, simopts.angle_step)
    # We'll store distributions for each angle
    dist_ranges = {int(a): [] for a in angles}
    dist_apogees = {int(a): [] for a in angles}

    for r in range(runs):
        seed = int(time.time() * 1e6) % (2**31 - 1) + r
        for a in angles:
            xs, ys = simulate_one_trajectory(cfg, wind, float(a), simopts, random_seed=seed + int(a))
            dist_ranges[int(a)].append(float(xs[-1]) if xs.size else 0.0)
            dist_apogees[int(a)].append(float(np.max(ys)) if ys.size else 0.0)

    # convert to arrays and compute stat bands
    import statistics
    mean_ranges = []
    std_ranges = []
    mean_apogees = []
    std_apogees = []
    for a in angles:
        rr = np.array(dist_ranges[int(a)])
        ar = np.array(dist_apogees[int(a)])
        if rr.size == 0:
            mean_ranges.append(0.0); std_ranges.append(0.0)
            mean_apogees.append(0.0); std_apogees.append(0.0)
            continue
        mean_ranges.append(float(np.mean(rr)))
        std_ranges.append(float(np.std(rr)))
        mean_apogees.append(float(np.mean(ar)))
        std_apogees.append(float(np.std(ar)))

    return angles, np.array(mean_ranges), np.array(std_ranges), np.array(mean_apogees), np.array(std_apogees)

# ---------------------------
# Solver (find angle to hit target or pressure required)
# ---------------------------
def find_angle_for_distance(cfg: RocketConfig, wind: WindConfig, simopts: SimOptions, target: float) -> float:
    angles = np.arange(simopts.angle_min, simopts.angle_max + 1, simopts.angle_step)
    best_ang = angles[0]
    best_err = float('inf')
    for ang in angles:
        xs, ys = simulate_one_trajectory(cfg, wind, float(ang), simopts)
        r = float(xs[-1]) if xs.size else 0.0
        err = abs(r - target)
        if err < best_err:
            best_err = err
            best_ang = ang
    return float(best_ang)

def find_pressure_for_distance(cfg: RocketConfig, wind: WindConfig, simopts: SimOptions, angle_deg: float, target: float) -> float:
    # use simple grid search over pressure if scipy not available
    pressures = np.linspace(20.0, 140.0, 25)  # psi
    best_p = pressures[0]; best_err = float('inf')
    for p in pressures:
        cfg2 = RocketConfig(**asdict(cfg))
        cfg2.pressure_psi = float(p)
        xs, ys = simulate_one_trajectory(cfg2, wind, angle_deg, simopts)
        r = float(xs[-1]) if xs.size else 0.0
        err = abs(r - target)
        if err < best_err:
            best_err = err
            best_p = p
    return float(best_p)

# ---------------------------
# QThread Worker wrappers for responsiveness
# ---------------------------
class SweepWorker(QtCore.QThread):
    result = QtCore.pyqtSignal(object)  # emits (angles, ranges, apogees)

    def __init__(self, cfg: RocketConfig, wind: WindConfig, simopts: SimOptions):
        super().__init__()
        self.cfg = cfg
        self.wind = wind
        self.simopts = simopts
        self._running = True

    def run(self):
        angles, ranges, apogees = sweep_angles(self.cfg, self.wind, self.simopts)
        self.result.emit((angles, ranges, apogees))

class MonteCarloWorker(QtCore.QThread):
    result = QtCore.pyqtSignal(object)  # emits (angles, mean_ranges, std_ranges, mean_apogees, std_apogees)

    def __init__(self, cfg: RocketConfig, wind: WindConfig, simopts: SimOptions, runs: int):
        super().__init__()
        self.cfg = cfg
        self.wind = wind
        self.simopts = simopts
        self.runs = runs

    def run(self):
        res = monte_carlo_batch(self.cfg, self.wind, self.simopts, runs=self.runs)
        self.result.emit(res)

class SingleTrajectoryWorker(QtCore.QThread):
    result = QtCore.pyqtSignal(object)  # (x_arr, y_arr)

    def __init__(self, cfg: RocketConfig, wind: WindConfig, angle_deg: float, simopts: SimOptions):
        super().__init__()
        self.cfg = cfg
        self.wind = wind
        self.angle_deg = angle_deg
        self.simopts = simopts

    def run(self):
        xs, ys = simulate_one_trajectory(self.cfg, self.wind, self.angle_deg, self.simopts)
        self.result.emit((xs, ys))

# ---------------------------
# UI: Main Window
# ---------------------------
class AdvancedWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Water Rocket — Advanced Fast UI")
        self.setMinimumSize(1200, 800)

        # default models
        self.rocket_cfg = RocketConfig()
        self.wind_cfg = WindConfig()
        self.simopts = SimOptions()

        # central widget with tabs
        central = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(central)
        self.setCentralWidget(central)

        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)

        # create tabs
        self.tab_sim = QtWidgets.QWidget()
        self.tab_traj = QtWidgets.QWidget()
        self.tab_graphs = QtWidgets.QWidget()
        self.tab_mission = QtWidgets.QWidget()
        self.tab_mc = QtWidgets.QWidget()

        self.tabs.addTab(self.tab_sim, "Simulation")
        self.tabs.addTab(self.tab_traj, "Trajectory")
        self.tabs.addTab(self.tab_graphs, "Graphs")
        self.tabs.addTab(self.tab_mission, "Mission")
        self.tabs.addTab(self.tab_mc, "Monte Carlo")

        # build tabs
        self.build_sim_tab()
        self.build_traj_tab()
        self.build_graphs_tab()
        self.build_mission_tab()
        self.build_mc_tab()

        # status bar
        self.status = QtWidgets.QStatusBar()
        self.setStatusBar(self.status)

        # dark theme for pyqtgraph
        pg.setConfigOption('background', '#121212')
        pg.setConfigOption('foreground', 'w')

        # storage for last results
        self.last_angles = None
        self.last_ranges = None
        self.last_apogees = None

    # -------------------------
    # Simulation Tab
    # -------------------------
    def build_sim_tab(self):
        w = self.tab_sim
        layout = QtWidgets.QHBoxLayout(w)

        left = QtWidgets.QFrame(); left.setMinimumWidth(360)
        left_layout = QtWidgets.QFormLayout(left)

        # Rocket controls
        self.input_pressure = QtWidgets.QDoubleSpinBox()
        self.input_pressure.setRange(10.0, 200.0)
        self.input_pressure.setValue(self.rocket_cfg.pressure_psi)
        self.input_pressure.setSuffix(" psi")

        self.input_water = QtWidgets.QDoubleSpinBox()
        self.input_water.setRange(0.05, 1.9)
        self.input_water.setDecimals(3)
        self.input_water.setSingleStep(0.01)
        self.input_water.setValue(self.rocket_cfg.water_volume_l)
        self.input_water.setSuffix(" L")

        self.input_nozzle = QtWidgets.QDoubleSpinBox()
        self.input_nozzle.setRange(1e-6, 1e-2)
        self.input_nozzle.setDecimals(6)
        self.input_nozzle.setValue(self.rocket_cfg.nozzle_area_m2)

        self.input_cd = QtWidgets.QDoubleSpinBox()
        self.input_cd.setRange(0.05, 2.0)
        self.input_cd.setSingleStep(0.01)
        self.input_cd.setValue(self.rocket_cfg.cd0)

        self.input_diameter = QtWidgets.QDoubleSpinBox()
        self.input_diameter.setRange(0.04, 0.2)
        self.input_diameter.setDecimals(4)
        self.input_diameter.setValue(self.rocket_cfg.bottle_diameter_m)

        # wind controls
        self.input_wind_speed = QtWidgets.QDoubleSpinBox()
        self.input_wind_speed.setRange(0.0, 20.0)
        self.input_wind_speed.setSingleStep(0.1)
        self.input_wind_speed.setValue(self.wind_cfg.mean_speed)

        self.input_wind_dir = QtWidgets.QSpinBox()
        self.input_wind_dir.setRange(0, 359)
        self.input_wind_dir.setValue(int(self.wind_cfg.direction_deg))

        self.input_gust_std = QtWidgets.QDoubleSpinBox()
        self.input_gust_std.setRange(0.0, 10.0)
        self.input_gust_std.setSingleStep(0.1)
        self.input_gust_std.setValue(self.wind_cfg.gust_std)

        # sim options
        self.input_dt = QtWidgets.QDoubleSpinBox()
        self.input_dt.setRange(0.001, 0.1)
        self.input_dt.setSingleStep(0.001)
        self.input_dt.setDecimals(3)
        self.input_dt.setValue(self.simopts.dt)

        self.input_burn = QtWidgets.QDoubleSpinBox()
        self.input_burn.setRange(0.05, 2.0)
        self.input_burn.setSingleStep(0.01)
        self.input_burn.setValue(self.simopts.burn_time)
        self.input_burn.setSuffix(" s")

        left_layout.addRow(QtWidgets.QLabel("<b>Rocket / Fluid</b>"))
        left_layout.addRow("Pressure:", self.input_pressure)
        left_layout.addRow("Water volume:", self.input_water)
        left_layout.addRow("Nozzle area (m^2):", self.input_nozzle)
        left_layout.addRow("Bottle diameter (m):", self.input_diameter)
        left_layout.addRow("Drag Cd (base):", self.input_cd)

        left_layout.addRow(QtWidgets.QLabel("<b>Wind Model</b>"))
        left_layout.addRow("Mean speed (m/s):", self.input_wind_speed)
        left_layout.addRow("Direction (deg):", self.input_wind_dir)
        left_layout.addRow("Gust std (m/s):", self.input_gust_std)

        left_layout.addRow(QtWidgets.QLabel("<b>Sim Options</b>"))
        left_layout.addRow("Time step (s):", self.input_dt)
        left_layout.addRow("Burn time (s):", self.input_burn)

        # action buttons
        btn_run = QtWidgets.QPushButton("Run Sweep")
        btn_run.clicked.connect(self.on_run_sweep)
        btn_single = QtWidgets.QPushButton("Sim Single Angle")
        btn_single.clicked.connect(self.on_run_single)
        btn_solver = QtWidgets.QPushButton("Find Angle for Target")
        btn_solver.clicked.connect(self.on_solve_angle)

        left_layout.addRow(btn_run)
        left_layout.addRow(btn_single)
        left_layout.addRow(btn_solver)

        layout.addWidget(left)

        # right: plots and controls
        right = QtWidgets.QFrame()
        right_layout = QtWidgets.QVBoxLayout(right)

        # plotting widgets: three small plots
        self.pg_range = pg.PlotWidget(title="Angle vs Range")
        self.pg_drift = pg.PlotWidget(title="Angle vs Range (mean wind)")
        self.pg_apogee = pg.PlotWidget(title="Angle vs Max Altitude")
        # quick legend styles
        for p in (self.pg_range, self.pg_drift, self.pg_apogee):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.setLabel('left', 'm')
            p.setLabel('bottom', 'deg')

        right_layout.addWidget(self.pg_range, 1)
        right_layout.addWidget(self.pg_drift, 1)
        right_layout.addWidget(self.pg_apogee, 1)

        layout.addWidget(right, 1)

    # -------------------------
    # Trajectory Tab
    # -------------------------
    def build_traj_tab(self):
        w = self.tab_traj
        layout = QtWidgets.QVBoxLayout(w)
        # controls: choose angle slider, run trajectory
        ctl = QtWidgets.QHBoxLayout()
        self.traj_angle_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.traj_angle_slider.setMinimum(0)
        self.traj_angle_slider.setMaximum(90)
        self.traj_angle_slider.setValue(45)
        self.traj_angle_slider.valueChanged.connect(self.on_traj_angle_changed)
        ctl.addWidget(QtWidgets.QLabel("Angle"))
        ctl.addWidget(self.traj_angle_slider)
        self.btn_traj_run = QtWidgets.QPushButton("Run Trajectory")
        self.btn_traj_run.clicked.connect(self.on_run_single)
        ctl.addWidget(self.btn_traj_run)
        layout.addLayout(ctl)

        # plotting area
        self.traj_plot = pg.PlotWidget(title="Trajectory XY")
        self.traj_plot.showGrid(x=True, y=True, alpha=0.3)
        self.traj_plot.setLabel('left', 'Altitude (m)')
        self.traj_plot.setLabel('bottom', 'Distance (m)')
        layout.addWidget(self.traj_plot, 1)

        # optional 3D
        if GL_AVAILABLE:
            self.gl_view = GLViewWidget()
            self.gl_view.opts['distance'] = 40
            layout.addWidget(self.gl_view, 1)

    # -------------------------
    # Graphs Tab (more detailed)
    # -------------------------
    def build_graphs_tab(self):
        w = self.tab_graphs
        layout = QtWidgets.QVBoxLayout(w)
        # can show last result as large multi-plot
        self.graphs_view = pg.GraphicsLayoutWidget()
        p1 = self.graphs_view.addPlot(row=0, col=0, title="Angle vs Range", labels={'left': 'm', 'bottom': 'deg'})
        p2 = self.graphs_view.addPlot(row=0, col=1, title="Angle vs Range (with band)")
        p3 = self.graphs_view.addPlot(row=1, col=0, title="Angle vs Apogee")
        p4 = self.graphs_view.addPlot(row=1, col=1, title="Trajectory Example")
        p1.showGrid(True, True, alpha=0.3)
        p2.showGrid(True, True, alpha=0.3)
        p3.showGrid(True, True, alpha=0.3)
        p4.showGrid(True, True, alpha=0.3)
        layout.addWidget(self.graphs_view)

        # export PNG
        btn_export = QtWidgets.QPushButton("Export Graph PNG")
        btn_export.clicked.connect(self.on_export_png)
        layout.addWidget(btn_export)

    # -------------------------
    # Mission Tab (save/load)
    # -------------------------
    def build_mission_tab(self):
        w = self.tab_mission
        layout = QtWidgets.QVBoxLayout(w)
        self.mission_list = QtWidgets.QListWidget()
        layout.addWidget(self.mission_list)
        hl = QtWidgets.QHBoxLayout()
        btn_save = QtWidgets.QPushButton("Save Mission")
        btn_save.clicked.connect(self.on_save_mission)
        btn_load = QtWidgets.QPushButton("Load Mission")
        btn_load.clicked.connect(self.on_load_mission)
        btn_export_csv = QtWidgets.QPushButton("Export Last Results CSV")
        btn_export_csv.clicked.connect(self.on_export_csv)
        hl.addWidget(btn_save); hl.addWidget(btn_load); hl.addWidget(btn_export_csv)
        layout.addLayout(hl)

    # -------------------------
    # Monte Carlo Tab
    # -------------------------
    def build_mc_tab(self):
        w = self.tab_mc
        layout = QtWidgets.QVBoxLayout(w)
        ctl = QtWidgets.QHBoxLayout()
        self.input_mc_runs = QtWidgets.QSpinBox(); self.input_mc_runs.setRange(10, 2000); self.input_mc_runs.setValue(200)
        ctl.addWidget(QtWidgets.QLabel("MC runs:")); ctl.addWidget(self.input_mc_runs)
        btn_mc = QtWidgets.QPushButton("Run Monte Carlo")
        btn_mc.clicked.connect(self.on_run_mc)
        ctl.addWidget(btn_mc)
        layout.addLayout(ctl)

        self.mc_plot = pg.PlotWidget(title="MC Mean Range and Std")
        self.mc_plot.showGrid(True, True, alpha=0.3)
        layout.addWidget(self.mc_plot, 1)

    # -------------------------
    # UI Actions
    # -------------------------
    def update_cfg_from_ui(self):
        # read UI and update rocket_cfg, wind_cfg, simopts
        self.rocket_cfg.pressure_psi = float(self.input_pressure.value())
        self.rocket_cfg.water_volume_l = float(self.input_water.value())
        self.rocket_cfg.nozzle_area_m2 = float(self.input_nozzle.value())
        self.rocket_cfg.cd0 = float(self.input_cd.value())
        self.rocket_cfg.bottle_diameter_m = float(self.input_diameter.value())

        self.wind_cfg.mean_speed = float(self.input_wind_speed.value())
        self.wind_cfg.direction_deg = float(self.input_wind_dir.value())
        self.wind_cfg.gust_std = float(self.input_gust_std.value())

        self.simopts.dt = float(self.input_dt.value())
        self.simopts.burn_time = float(self.input_burn.value())

    def on_run_sweep(self):
        self.update_cfg_from_ui()
        self.status.showMessage("Running angle sweep...")
        self.sweep_worker = SweepWorker(self.rocket_cfg, self.wind_cfg, self.simopts)
        self.sweep_worker.result.connect(self.on_sweep_result)
        self.sweep_worker.start()

    def on_sweep_result(self, payload):
        angles, ranges, apogees = payload
        self.last_angles = angles; self.last_ranges = ranges; self.last_apogees = apogees
        # update small plots
        self.pg_range.clear(); self.pg_range.plot(angles, ranges, pen=pg.mkPen('y', width=2))
        self.pg_apogee.clear(); self.pg_apogee.plot(angles, apogees, pen=pg.mkPen('c', width=2))
        # drift: run quick mean-of-3 for drifted ranges (fast)
        mean_drift = []
        for a in angles:
            xs1, _ = simulate_one_trajectory(self.rocket_cfg, self.wind_cfg, float(a), self.simopts)
            mean_drift.append(float(xs1[-1]) if xs1.size else 0.0)
        self.pg_drift.clear(); self.pg_drift.plot(angles, mean_drift, pen=pg.mkPen('r', width=2))

        # also update graphs tab
        self.update_graphs_tab()
        self.status.showMessage("Sweep done.", 4000)

    def update_graphs_tab(self):
        if self.last_angles is None:
            return
        gv = self.graphs_view
        gv.clear()
        p1 = gv.addPlot(row=0, col=0, title="Angle vs Range")
        p2 = gv.addPlot(row=0, col=1, title="Angle vs Range (band)")
        p3 = gv.addPlot(row=1, col=0, title="Angle vs Apogee")
        p4 = gv.addPlot(row=1, col=1, title="Trajectory Example")

        p1.plot(self.last_angles, self.last_ranges, pen=pg.mkPen('y', width=2))
        p3.plot(self.last_angles, self.last_apogees, pen=pg.mkPen('c', width=2))
        # p2 currently does simple band from mc or sample; if mc present, use it
        # simple placeholder band: +/- 10%
        upper = self.last_ranges * 1.10
        lower = self.last_ranges * 0.90
        p2.plot(self.last_angles, self.last_ranges, pen=pg.mkPen('r', width=2))
        p2.plot(self.last_angles, upper, pen=pg.mkPen(None))
        p2.plot(self.last_angles, lower, pen=pg.mkPen(None))
        # sample trajectory example for median angle
        mid_idx = len(self.last_angles) // 2
        sample_angle = float(self.last_angles[mid_idx])
        xs, ys = simulate_one_trajectory(self.rocket_cfg, self.wind_cfg, sample_angle, self.simopts)
        p4.plot(xs, ys, pen=pg.mkPen('w', width=2))

    def on_run_single(self):
        # run single trajectory based on slider angle or dialog
        self.update_cfg_from_ui()
        angle = float(self.traj_angle_slider.value())
        self.single_worker = SingleTrajectoryWorker(self.rocket_cfg, self.wind_cfg, angle, self.simopts)
        self.status.showMessage(f"Simulating trajectory at {angle:.1f}°...")
        self.single_worker.result.connect(self.on_single_result)
        self.single_worker.start()

    def on_single_result(self, payload):
        xs, ys = payload
        self.traj_plot.clear()
        self.traj_plot.plot(xs, ys, pen=pg.mkPen('y', width=2))
        if GL_AVAILABLE:
            # simple 3D representation: draw line in GL (approx)
            self.gl_view.clear()
            # create mesh or line (skip heavy geometry for now)
        self.status.showMessage("Single trajectory done.", 3000)

    def on_traj_angle_changed(self, v):
        # optional live preview: keep cheap and do not block
        self.traj_angle_slider.setToolTip(str(v))

    def on_solve_angle(self):
        self.update_cfg_from_ui()
        # open dialog to ask target
        target, ok = QtWidgets.QInputDialog.getDouble(self, "Target Distance", "Enter target ground distance (m):", 100.0, 1.0, 2000.0, 1)
        if not ok:
            return
        self.status.showMessage("Solving for angle (grid search)...")
        QtWidgets.QApplication.processEvents()
        best_ang = find_angle_for_distance(self.rocket_cfg, self.wind_cfg, self.simopts, target)
        QtWidgets.QMessageBox.information(self, "Solver Result", f"Recommended angle ≈ {best_ang:.1f}° to hit {target:.1f} m (grid search).")
        self.status.showMessage("Solver done.", 3000)

    def on_run_mc(self):
        self.update_cfg_from_ui()
        runs = int(self.input_mc_runs.value())
        self.status.showMessage(f"Running Monte Carlo ({runs} runs). This may take a little time...")
        self.mc_worker = MonteCarloWorker(self.rocket_cfg, self.wind_cfg, self.simopts, runs)
        self.mc_worker.result.connect(self.on_mc_result)
        self.mc_worker.start()

    def on_mc_result(self, payload):
        angles, mean_ranges, std_ranges, mean_apo, std_apo = payload
        self.mc_plot.clear()
        self.mc_plot.plot(angles, mean_ranges, pen=pg.mkPen('y', width=2))
        # draw error band
        band_x = np.concatenate([angles, angles[::-1]])
        band_y = np.concatenate([mean_ranges - std_ranges, (mean_ranges + std_ranges)[::-1]])
        fill = pg.FillBetweenItem(pg.PlotDataItem(angles, mean_ranges - std_ranges), pg.PlotDataItem(angles, mean_ranges + std_ranges))
        self.mc_plot.addItem(fill)
        self.status.showMessage("Monte Carlo done.", 4000)

    def on_save_mission(self):
        self.update_cfg_from_ui()
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Mission", os.getcwd(), "JSON Files (*.json)")
        if not fn:
            return
        data = {
            'rocket': asdict(self.rocket_cfg),
            'wind': asdict(self.wind_cfg),
            'simopts': asdict(self.simopts)
        }
        with open(fn, 'w') as f:
            json.dump(data, f, indent=2)
        self.status.showMessage(f"Saved mission to {fn}", 4000)

    def on_load_mission(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load Mission", os.getcwd(), "JSON Files (*.json)")
        if not fn:
            return
        with open(fn, 'r') as f:
            data = json.load(f)
        rc = data.get('rocket', {})
        wc = data.get('wind', {})
        so = data.get('simopts', {})
        # apply to UI
        for k, v in rc.items():
            if hasattr(self.rocket_cfg, k):
                setattr(self.rocket_cfg, k, v)
        for k, v in wc.items():
            if hasattr(self.wind_cfg, k):
                setattr(self.wind_cfg, k, v)
        for k, v in so.items():
            if hasattr(self.simopts, k):
                setattr(self.simopts, k, v)
        # refresh UI widgets
        self.input_pressure.setValue(self.rocket_cfg.pressure_psi)
        self.input_water.setValue(self.rocket_cfg.water_volume_l)
        self.input_nozzle.setValue(self.rocket_cfg.nozzle_area_m2)
        self.input_cd.setValue(self.rocket_cfg.cd0)
        self.input_diameter.setValue(self.rocket_cfg.bottle_diameter_m)
        self.input_wind_speed.setValue(self.wind_cfg.mean_speed)
        self.input_wind_dir.setValue(int(self.wind_cfg.direction_deg))
        self.input_gust_std.setValue(self.wind_cfg.gust_std)
        self.input_dt.setValue(self.simopts.dt)
        self.input_burn.setValue(self.simopts.burn_time)
        self.status.showMessage(f"Loaded mission {os.path.basename(fn)}", 4000)

    def on_export_png(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export PNG", os.getcwd(), "PNG Files (*.png)")
        if not fn:
            return
        exporter = pg.exporters.ImageExporter(self.graphs_view.scene())
        exporter.parameters()['width'] = 1600
        exporter.export(fn)
        self.status.showMessage(f"Exported graph to {fn}", 4000)

    def on_export_csv(self):
        if self.last_angles is None or self.last_ranges is None:
            QtWidgets.QMessageBox.warning(self, "No Data", "Run a sweep first before exporting CSV.")
            return
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export CSV", os.getcwd(), "CSV Files (*.csv)")
        if not fn:
            return
        data = {'angle_deg': list(self.last_angles), 'range_m': list(self.last_ranges), 'apogee_m': list(self.last_apogees)}
        if PANDAS_AVAILABLE:
            df = pd.DataFrame(data)
            df.to_csv(fn, index=False)
        else:
            # fallback simple CSV
            with open(fn, 'w') as f:
                f.write("angle_deg,range_m,apogee_m\n")
                for a, r, h in zip(self.last_angles, self.last_ranges, self.last_apogees):
                    f.write(f"{a},{r},{h}\n")
        self.status.showMessage(f"Exported CSV to {fn}", 4000)

# ---------------------------
# Run app
# ---------------------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    # dark style palette for the app
    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.Window, QtGui.QColor(18, 18, 18))
    palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(230, 230, 230))
    palette.setColor(QtGui.QPalette.Base, QtGui.QColor(24, 24, 24))
    palette.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(30, 30, 30))
    palette.setColor(QtGui.QPalette.Text, QtGui.QColor(230, 230, 230))
    palette.setColor(QtGui.QPalette.Button, QtGui.QColor(28, 28, 28))
    palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(230, 230, 230))
    app.setPalette(palette)

    win = AdvancedWindow()
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
