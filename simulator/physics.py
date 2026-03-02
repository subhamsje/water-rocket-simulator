"""
Water Rocket Physics Engine
---------------------------
Core physics simulation module for water rocket flight.

Features:
- Isentropic pressure decay
- Variable drag coefficient model
- Wind model with gusts
- Angle sweep
- Monte Carlo simulation
- Target solver utilities
"""

import math
import time
import numpy as np
from dataclasses import dataclass, asdict
from typing import Tuple, Optional


# ------------------------------------------------
# Configuration Models
# ------------------------------------------------

@dataclass
class RocketConfig:
    bottle_volume_l: float = 2.0
    water_volume_l: float = 0.75
    pressure_psi: float = 70.0
    nozzle_area_m2: float = 0.0009
    bottle_diameter_m: float = 0.073
    mass_empty_kg: float = 0.15
    cd0: float = 0.48
    g: float = 9.81
    air_rho: float = 1.225

    def bottle_cross_section(self) -> float:
        return math.pi * (self.bottle_diameter_m / 2.0) ** 2


@dataclass
class WindConfig:
    mean_speed: float = 1.0
    direction_deg: float = 90.0
    gust_std: float = 1.0
    turbulence_scale: float = 0.2


@dataclass
class SimOptions:
    angle_min: int = 10
    angle_max: int = 80
    angle_step: int = 1
    dt: float = 0.01
    burn_time: float = 0.25


# ------------------------------------------------
# Helper Models
# ------------------------------------------------

def psi_to_pa(psi: float) -> float:
    return psi * 6894.76


def variable_cd(cd0: float, v: float) -> float:
    """Velocity-dependent drag coefficient model."""
    return cd0 * (1.0 + 0.2 * (v / 60.0))


def isentropic_pressure(P0: float, V0: float, V: float, gamma=1.4) -> float:
    return P0 * (V0 / V) ** gamma


def thrust_from_pressure(P: float, nozzle_area: float) -> float:
    return max(0.0, (P - 101325.0) * nozzle_area)


# ------------------------------------------------
# Core Simulation
# ------------------------------------------------

def simulate_one_trajectory(
    cfg: RocketConfig,
    wind: WindConfig,
    angle_deg: float,
    simopts: SimOptions,
    random_seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:

    rng = np.random.default_rng(random_seed)

    dt = simopts.dt
    angle = math.radians(angle_deg)

    bottle_area = cfg.bottle_cross_section()
    m_water = cfg.water_volume_l * 1.0
    m = cfg.mass_empty_kg + m_water

    gas_vol0 = max(0.1, cfg.bottle_volume_l - cfg.water_volume_l) / 1000.0
    bottle_total_m3 = cfg.bottle_volume_l / 1000.0

    P = psi_to_pa(cfg.pressure_psi)

    vx = 0.0
    vy = 0.0
    x_list, y_list = [], []

    wind_bearing = math.radians(wind.direction_deg)
    wind_u = wind.mean_speed * math.cos(wind_bearing)
    wind_v = wind.mean_speed * math.sin(wind_bearing)

    water_remaining = m_water
    gas_vol = gas_vol0
    t = 0.0

    while True:

        rel_vx = vx - wind_u
        rel_vy = vy - wind_v
        v_rel = math.hypot(rel_vx, rel_vy) + 1e-9

        cd = variable_cd(cfg.cd0, v_rel)
        drag = 0.5 * cfg.air_rho * cd * bottle_area * v_rel**2

        thrust = 0.0

        if t < simopts.burn_time and water_remaining > 0:

            dP = max(P - 101325.0, 0.0)
            mdot = cfg.nozzle_area_m2 * math.sqrt(dP + 1e-6)
            dm = min(mdot * dt, water_remaining)

            water_remaining -= dm
            m = cfg.mass_empty_kg + water_remaining

            filled_vol = bottle_total_m3 - (water_remaining / 1000.0)
            gas_vol = max(1e-6, bottle_total_m3 - filled_vol)

            P = isentropic_pressure(
                psi_to_pa(cfg.pressure_psi),
                gas_vol0,
                gas_vol
            )

            thrust = thrust_from_pressure(P, cfg.nozzle_area_m2)

        Fx = thrust * math.cos(angle) - drag * (rel_vx / v_rel)
        Fy = thrust * math.sin(angle) - drag * (rel_vy / v_rel) - m * cfg.g

        ax = Fx / m
        ay = Fy / m

        vx += ax * dt
        vy += ay * dt

        x = x_list[-1] + vx * dt if x_list else vx * dt
        y = y_list[-1] + vy * dt if y_list else vy * dt

        gust = rng.normal(0.0, wind.gust_std * wind.turbulence_scale)
        wind_u += gust * math.cos(wind_bearing) * dt
        wind_v += gust * math.sin(wind_bearing) * dt

        x_list.append(x)
        y_list.append(y)
        t += dt

        if y < 0 and t > 0.02:
            break
        if t > 120:
            break

    return np.array(x_list), np.array(y_list)


# ------------------------------------------------
# Sweep Angles
# ------------------------------------------------

def sweep_angles(cfg: RocketConfig, wind: WindConfig, simopts: SimOptions):
    angles = np.arange(simopts.angle_min,
                       simopts.angle_max + 1,
                       simopts.angle_step)

    ranges = []
    apogees = []

    for ang in angles:
        xs, ys = simulate_one_trajectory(cfg, wind, ang, simopts)
        ranges.append(xs[-1] if xs.size else 0.0)
        apogees.append(np.max(ys) if ys.size else 0.0)

    return angles, np.array(ranges), np.array(apogees)


# ------------------------------------------------
# Monte Carlo
# ------------------------------------------------

def monte_carlo_batch(cfg, wind, simopts, runs=100):
    angles = np.arange(simopts.angle_min,
                       simopts.angle_max + 1,
                       simopts.angle_step)

    mean_ranges = []
    std_ranges = []

    for ang in angles:
        samples = []
        for r in range(runs):
            xs, _ = simulate_one_trajectory(
                cfg, wind, ang, simopts,
                random_seed=r + int(time.time())
            )
            samples.append(xs[-1] if xs.size else 0.0)

        mean_ranges.append(np.mean(samples))
        std_ranges.append(np.std(samples))

    return angles, np.array(mean_ranges), np.array(std_ranges)


# ------------------------------------------------
# Target Solver
# ------------------------------------------------

def find_angle_for_distance(cfg, wind, simopts, target):
    angles = np.arange(simopts.angle_min,
                       simopts.angle_max + 1,
                       simopts.angle_step)

    best_angle = angles[0]
    best_error = float("inf")

    for ang in angles:
        xs, _ = simulate_one_trajectory(cfg, wind, ang, simopts)
        r = xs[-1] if xs.size else 0.0
        err = abs(r - target)

        if err < best_error:
            best_error = err
            best_angle = ang

    return best_angle