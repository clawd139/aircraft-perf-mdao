"""
Aircraft Performance Analysis using OpenMDAO.

Computes fuel burn per mission segment (taxi, takeoff, cruise, land),
optimal cruise speed, and optimal loiter speed from basic aircraft stats.

Mission segments are defined by time and/or distance. The optimizer
finds the best cruise and loiter speeds to minimize fuel burn.
"""

import openmdao.api as om
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

G = 9.80665            # m/s²
RHO_SL = 1.225         # kg/m³ at sea level
RHO_11KM = 0.36391     # kg/m³ at 11 km (tropopause)
SOUND_SPEED_SL = 340.29  # m/s at sea level


# ──────────────────────────────────────────────
# Atmosphere model (ISA up to 11 km)
# ──────────────────────────────────────────────

def atmosphere(altitude_m: float) -> dict:
    """International Standard Atmosphere up to 11 km."""
    T0 = 288.15
    L = 0.0065  # lapse rate K/m
    T = T0 - L * altitude_m
    if altitude_m <= 11000:
        rho = RHO_SL * (T / T0) ** 4.256
    else:
        # Simplified: hold at tropopause value above 11 km
        rho = RHO_11KM
    a = np.sqrt(1.4 * 287.05 * T)  # speed of sound
    return {"T": T, "rho": rho, "a": a}


# ──────────────────────────────────────────────
# Aircraft input dataclass
# ──────────────────────────────────────────────

@dataclass
class AircraftParams:
    """Basic aircraft parameters — the inputs to the performance model."""
    wingspan: float          # m
    chord: float             # m (mean aerodynamic chord)
    CL_max: float            # max lift coefficient (for takeoff/landing)
    CL_cruise: float         # cruise lift coefficient
    CD0: float               # zero-lift drag coefficient
    k: float                 # induced drag factor (1/(pi * e * AR))
    # -- if k not known, compute from e:
    # k = 1 / (pi * e * AR),  AR = wingspan / (wingspan * chord / wingspan) = wingspan/chord
    MTOW: float              # max takeoff weight, kg
    OEW: float               # operating empty weight, kg
    fuel_capacity: float     # kg
    TSFC: float              # thrust-specific fuel consumption, 1/s (kg fuel / N thrust / s)
    # Typical turbofan: ~1.5e-5 to 2.5e-5 1/s at cruise
    # Typical turboprop: ~6e-6 to 1e-5 1/s
    num_engines: int = 2
    thrust_per_engine: float = 50000.0  # N (sea-level static thrust)
    wing_area: Optional[float] = None   # m², computed from span*chord if None
    altitude_cruise: float = 10668.0    # m (35,000 ft default)
    altitude_field: float = 0.0         # m (field elevation)
    # --- Turboprop support ---
    propulsion_type: str = "jet"        # "jet" or "turboprop"
    BSFC: float = 0.0                   # brake-specific fuel consumption, kg/(kW·s)
    # Typical turboprop: 0.286 kg/kWh = 7.94e-5 kg/(kW·s) for PW123
    eta_prop: float = 0.82              # propeller efficiency
    power_per_engine: float = 0.0       # W (shaft power per engine)

    def __post_init__(self):
        if self.wing_area is None:
            self.wing_area = self.wingspan * self.chord
        self.AR = self.wingspan ** 2 / self.wing_area


@dataclass
class MissionSegment:
    """A single mission segment."""
    name: str          # "taxi", "takeoff", "cruise", "land"
    duration_s: float = 0.0   # seconds (for taxi, takeoff, land)
    distance_m: float = 0.0   # meters (for cruise)
    altitude_m: float = 0.0   # segment altitude


@dataclass
class Mission:
    """A full mission profile."""
    segments: List[MissionSegment] = field(default_factory=list)

    def add(self, name: str, duration_s: float = 0.0, distance_m: float = 0.0,
            altitude_m: float = 0.0):
        self.segments.append(MissionSegment(name, duration_s, distance_m, altitude_m))
        return self


# ──────────────────────────────────────────────
# OpenMDAO Components
# ──────────────────────────────────────────────

class DragPolar(om.ExplicitComponent):
    """Compute drag force from aircraft parameters and flight condition."""

    def setup(self):
        self.add_input('rho', units='kg/m**3', desc='air density')
        self.add_input('V', units='m/s', desc='true airspeed')
        self.add_input('CL', desc='lift coefficient')
        self.add_input('CD0', desc='zero-lift drag coefficient')
        self.add_input('k', desc='induced drag factor')
        self.add_input('S', units='m**2', desc='wing area')
        self.add_input('weight', units='N', desc='aircraft weight')
        self.add_output('CD', desc='total drag coefficient')
        self.add_output('drag', units='N', desc='total drag force')
        self.add_output('lift', units='N', desc='lift force')

    def compute(self, inputs, outputs):
        rho = inputs['rho']
        V = inputs['V']
        CL = inputs['CL']
        CD0 = inputs['CD0']
        k = inputs['k']
        S = inputs['S']
        weight = inputs['weight']

        q = 0.5 * rho * V ** 2  # dynamic pressure
        CD = CD0 + k * CL ** 2
        drag = q * S * CD
        lift = q * S * CL

        outputs['CD'] = CD
        outputs['drag'] = drag
        outputs['lift'] = lift


class FuelBurn(om.ExplicitComponent):
    """Compute fuel burn for a segment given thrust, TSFC, and time."""

    def setup(self):
        self.add_input('thrust', units='N', desc='thrust required')
        self.add_input('TSFC', units='1/s', desc='thrust-specific fuel consumption')
        self.add_input('duration', units='s', desc='segment duration')
        self.add_output('fuel_burn', units='kg', desc='fuel burned in segment')
        self.add_output('fuel_rate', units='kg/s', desc='fuel burn rate')

    def compute(self, inputs, outputs):
        thrust = inputs['thrust']
        tsfc = inputs['TSFC']
        duration = inputs['duration']
        fuel_rate = tsfc * thrust
        outputs['fuel_rate'] = fuel_rate
        outputs['fuel_burn'] = fuel_rate * duration


class SegmentPerf(om.Group):
    """Performance for a single mission segment."""

    def initialize(self):
        self.options.declare('segment_name', types=str)
        self.options.declare('altitude', types=float)
        self.options.declare('is_cruise', types=bool, default=False)

    def setup(self):
        alt = self.options['altitude']
        atm = atmosphere(alt)
        rho = atm['rho']

        self.set_input_defaults('rho', val=rho, units='kg/m**3')
        self.set_input_defaults('TSFC', units='1/s')

        self.add_subsystem('drag', DragPolar(), promotes=['*'])
        self.add_subsystem('fuel', FuelBurn(), promotes=['fuel_burn', 'fuel_rate'])

        # Connect drag output to fuel thrust input
        self.connect('drag', 'fuel.thrust')


class CruiseOptimization(om.Group):
    """
    Optimize cruise speed to minimize fuel burn for a given distance.
    Also computes optimal loiter speed (max endurance).
    """

    def initialize(self):
        self.options.declare('params', types=AircraftParams)
        self.options.declare('cruise_altitude', types=float)

    def setup(self):
        params = self.options['params']
        alt = self.options['cruise_altitude']
        atm = atmosphere(alt)
        rho = atm['rho']

        # Indep var comp with all the aircraft params
        ivc = om.IndepVarComp()
        ivc.add_output('V_cruise', val=200.0, units='m/s',
                       desc='cruise true airspeed (will be optimized)')
        ivc.add_output('V_loiter', val=150.0, units='m/s',
                       desc='loiter true airspeed (will be optimized)')
        ivc.add_output('rho', val=rho, units='kg/m**3')
        ivc.add_output('S', val=params.wing_area, units='m**2')
        ivc.add_output('CD0', val=params.CD0)
        ivc.add_output('k', val=params.k)
        ivc.add_output('weight', val=params.MTOW * G, units='N')
        ivc.add_output('TSFC', val=params.TSFC, units='1/s')
        self.add_subsystem('ivc', ivc, promotes=['*'])

        # Cruise drag + fuel
        cruise = self.add_subsystem('cruise', DragPolar(), promotes=['CD0', 'k', 'S', 'weight'])
        self.connect('V_cruise', 'cruise.V')
        self.connect('rho', 'cruise.rho')

        # For cruise, CL is determined by level flight: W = L = q*S*CL
        # CL = W / (q * S)
        # We compute it implicitly via a balance component
        self.add_subsystem('cruise_CL', om.ExecComp(
            'CL = weight / (0.5 * rho * V**2 * S)',
            CL={'val': 0.5},
            weight={'units': 'N'},
            rho={'units': 'kg/m**3'},
            V={'units': 'm/s'},
            S={'units': 'm**2'},
        ), promotes=['weight', 'rho', 'S'])
        self.connect('V_cruise', 'cruise_CL.V')
        self.connect('cruise_CL.CL', 'cruise.CL')

        # Cruise fuel burn rate
        self.add_subsystem('cruise_fuel', om.ExecComp(
            'rate = TSFC * drag',
            rate={'units': 'kg/s'},
            drag={'units': 'N'},
            TSFC={'units': '1/s'},
        ), promotes=['TSFC'])
        self.connect('cruise.drag', 'cruise_fuel.drag')

        # Loiter drag + fuel (same structure, different speed)
        loiter = self.add_subsystem('loiter', DragPolar(), promotes=['CD0', 'k', 'S', 'weight'])
        self.connect('V_loiter', 'loiter.V')
        self.connect('rho', 'loiter.rho')

        self.add_subsystem('loiter_CL', om.ExecComp(
            'CL = weight / (0.5 * rho * V**2 * S)',
            CL={'val': 0.5},
            weight={'units': 'N'},
            rho={'units': 'kg/m**3'},
            V={'units': 'm/s'},
            S={'units': 'm**2'},
        ), promotes=['weight', 'rho', 'S'])
        self.connect('V_loiter', 'loiter_CL.V')
        self.connect('loiter_CL.CL', 'loiter.CL')

        self.add_subsystem('loiter_fuel', om.ExecComp(
            'rate = TSFC * drag',
            rate={'units': 'kg/s'},
            drag={'units': 'N'},
            TSFC={'units': '1/s'},
        ), promotes=['TSFC'])
        self.connect('loiter.drag', 'loiter_fuel.drag')


# ──────────────────────────────────────────────
# Analytical optimal speeds (Breguet-style)
# ──────────────────────────────────────────────

def optimal_speeds(params: AircraftParams) -> dict:
    """
    Compute optimal cruise and loiter speeds analytically.

    For a parabolic drag polar CD = CD0 + k*CL²:

    **JET (thrust-rated, TSFC):**
    - Max endurance (loiter): CL = sqrt(CD0/k) — min drag
    - Max range (cruise): CL = sqrt(CD0/(3k)) — drag is higher but V is much higher

    **TURBOPROP (power-rated, BSFC):**
    - Max range (cruise): CL = sqrt(CD0/k) — max L/D (fuel per distance = BSFC*D*V/(eta*V) = BSFC*D/eta)
      Minimizing D minimizes power, and power/V = D, so min D = min fuel per distance for props
    - Max endurance (loiter): CL = sqrt(3*CD0/k) — minimizes power required (D*V/eta)
      Minimizing D*V: d(D*V)/dCL = 0 gives CL = sqrt(3*CD0/k)
    """
    atm = atmosphere(params.altitude_cruise)
    rho = atm['rho']
    W = params.MTOW * G
    S = params.wing_area
    CD0 = params.CD0
    k = params.k

    if params.propulsion_type == "turboprop":
        # Turboprop: cruise at max L/D, loiter at min power speed
        CL_cruise = np.sqrt(CD0 / k)       # max L/D → max range for prop
        V_cruise = np.sqrt(2 * W / (rho * S * CL_cruise))
        CD_cruise = 2 * np.sqrt(CD0 * k)
        LD_cruise = CL_cruise / CD_cruise

        CL_loiter = np.sqrt(3 * CD0 / k)   # min power → max endurance for prop
        V_loiter = np.sqrt(2 * W / (rho * S * CL_loiter))
        CD_loiter = CD0 + k * CL_loiter ** 2
        LD_loiter = CL_loiter / CD_loiter
    else:
        # Jet: cruise at sqrt(CD0/3k), loiter at max L/D
        CL_cruise = np.sqrt(CD0 / (3 * k))
        V_cruise = np.sqrt(2 * W / (rho * S * CL_cruise))
        CD_cruise = CD0 + k * CL_cruise ** 2
        LD_cruise = CL_cruise / CD_cruise

        CL_loiter = np.sqrt(CD0 / k)       # max L/D → max endurance for jet
        V_loiter = np.sqrt(2 * W / (rho * S * CL_loiter))
        CD_loiter = 2 * np.sqrt(CD0 * k)
        LD_loiter = CL_loiter / CD_loiter

    # Max L/D (same for both types)
    CL_maxLD = np.sqrt(CD0 / k)
    V_maxLD = np.sqrt(2 * W / (rho * S * CL_maxLD))
    LD_max = 1 / (2 * np.sqrt(CD0 * k))

    # Mach numbers
    a = atm['a']
    M_loiter = V_loiter / a
    M_cruise = V_cruise / a

    return {
        "cruise_speed_ms": V_cruise,
        "cruise_speed_kt": V_cruise * 1.94384,
        "cruise_CL": CL_cruise,
        "cruise_LD": LD_cruise,
        "cruise_mach": M_cruise,
        "loiter_speed_ms": V_loiter,
        "loiter_speed_kt": V_loiter * 1.94384,
        "loiter_CL": CL_loiter,
        "loiter_LD": LD_loiter,
        "loiter_mach": M_loiter,
        "max_LD": LD_max,
        "max_LD_speed_ms": V_maxLD,
        "max_LD_speed_kt": V_maxLD * 1.94384,
    }


# ──────────────────────────────────────────────
# Mission fuel burn calculation
# ──────────────────────────────────────────────

def _fuel_rate(params: AircraftParams, drag_N: float, V_ms: float) -> float:
    """Compute fuel burn rate (kg/s) for the propulsion type."""
    if params.propulsion_type == "turboprop":
        power_W = drag_N * V_ms / params.eta_prop  # P = D*V/eta
        return params.BSFC * power_W / 1000.0      # BSFC in kg/(kW·s), power in W → /1000
    else:
        return params.TSFC * drag_N


def segment_fuel(params: AircraftParams, segment: MissionSegment,
                 current_weight_kg: float) -> dict:
    """
    Compute fuel burn for a single mission segment.

    Returns dict with fuel_burn_kg, fuel_rate_kg_s, duration_s, speed_ms, thrust_N.
    """
    W = current_weight_kg * G  # N
    S = params.wing_area
    CD0 = params.CD0
    k = params.k

    if segment.name == "taxi":
        # Taxi: idle thrust/power, low speed
        duration = segment.duration_s
        if params.propulsion_type == "turboprop":
            power = params.num_engines * params.power_per_engine * 0.07
            fuel_rate = params.BSFC * power / 1000.0
            thrust = power * params.eta_prop / 5.0  # equiv thrust at taxi speed
        else:
            thrust = params.num_engines * params.thrust_per_engine * 0.07
            fuel_rate = params.TSFC * thrust
        fuel_burn = fuel_rate * duration
        return {
            "fuel_burn_kg": fuel_burn,
            "fuel_rate_kg_s": fuel_rate,
            "duration_s": duration,
            "speed_ms": 5.0,
            "thrust_N": thrust,
        }

    elif segment.name == "takeoff":
        duration = segment.duration_s
        if params.propulsion_type == "turboprop":
            power = params.num_engines * params.power_per_engine  # max power
            fuel_rate = params.BSFC * power / 1000.0
            # equiv thrust at takeoff speed
            rho_field = atmosphere(params.altitude_field)["rho"]
            V_stall = np.sqrt(2 * W / (rho_field * S * params.CL_max))
            V_to = 1.2 * V_stall
            thrust = power * params.eta_prop / V_to
        else:
            thrust = params.num_engines * params.thrust_per_engine
            fuel_rate = params.TSFC * thrust
            rho_field = atmosphere(params.altitude_field)["rho"]
            V_stall = np.sqrt(2 * W / (rho_field * S * params.CL_max))
            V_to = 1.2 * V_stall
        fuel_burn = fuel_rate * duration
        return {
            "fuel_burn_kg": fuel_burn,
            "fuel_rate_kg_s": fuel_rate,
            "duration_s": duration,
            "speed_ms": V_to,
            "thrust_N": thrust,
        }

    elif segment.name == "cruise":
        # Cruise: distance-based, fly at optimal cruise speed
        opt = optimal_speeds(params)
        V = opt["cruise_speed_ms"]
        CL = opt["cruise_CL"]
        duration = segment.distance_m / V
        rho = atmosphere(segment.altitude_m or params.altitude_cruise)["rho"]
        q = 0.5 * rho * V ** 2
        CD = CD0 + k * CL ** 2
        drag = q * S * CD
        fuel_rate = _fuel_rate(params, drag, V)
        fuel_burn = fuel_rate * duration
        return {
            "fuel_burn_kg": fuel_burn,
            "fuel_rate_kg_s": fuel_rate,
            "duration_s": duration,
            "speed_ms": V,
            "thrust_N": drag,
        }

    elif segment.name == "land":
        duration = segment.duration_s
        rho_field = atmosphere(params.altitude_field)["rho"]
        V_stall = np.sqrt(2 * W / (rho_field * S * params.CL_max))
        V_land = 1.3 * V_stall
        if params.propulsion_type == "turboprop":
            power = params.num_engines * params.power_per_engine * 0.05
            fuel_rate = params.BSFC * power / 1000.0
            thrust = power * params.eta_prop / V_land
        else:
            thrust = params.num_engines * params.thrust_per_engine * 0.05
            fuel_rate = params.TSFC * thrust
        fuel_burn = fuel_rate * duration
        return {
            "fuel_burn_kg": fuel_burn,
            "fuel_rate_kg_s": fuel_rate,
            "duration_s": duration,
            "speed_ms": V_land,
            "thrust_N": thrust,
        }

    else:
        # Generic segment
        if segment.duration_s > 0:
            duration = segment.duration_s
        elif segment.distance_m > 0:
            opt = optimal_speeds(params)
            duration = segment.distance_m / opt["cruise_speed_ms"]
        else:
            duration = 0.0
        if params.propulsion_type == "turboprop":
            power = params.num_engines * params.power_per_engine * 0.30
            fuel_rate = params.BSFC * power / 1000.0
            thrust = power * params.eta_prop / 50.0
        else:
            thrust = params.num_engines * params.thrust_per_engine * 0.30
            fuel_rate = params.TSFC * thrust
        fuel_burn = fuel_rate * duration
        return {
            "fuel_burn_kg": fuel_burn,
            "fuel_rate_kg_s": fuel_rate,
            "duration_s": duration,
            "speed_ms": 0.0,
            "thrust_N": thrust,
        }


def run_mission(params: AircraftParams, mission: Mission,
                verbose: bool = True) -> dict:
    """
    Execute a full mission profile and compute total fuel burn.

    Iterates through segments, subtracting burned fuel from the aircraft
    weight as it goes (weight drops → less lift needed → less drag →
    less fuel in subsequent segments).
    """
    current_weight = params.MTOW
    total_fuel = 0.0
    segment_results = []

    for seg in mission.segments:
        result = segment_fuel(params, seg, current_weight)
        total_fuel += result["fuel_burn_kg"]
        current_weight -= result["fuel_burn_kg"]
        result["segment"] = seg.name
        result["weight_start_kg"] = current_weight + result["fuel_burn_kg"]
        result["weight_end_kg"] = current_weight
        segment_results.append(result)

    opt = optimal_speeds(params)

    summary = {
        "total_fuel_kg": total_fuel,
        "total_fuel_lb": total_fuel * 2.20462,
        "total_fuel_gal": total_fuel * 0.33,  # approx Jet-A: ~0.8 kg/L → 1.25 L/kg → 0.33 gal/kg
        "fuel_remaining_kg": params.fuel_capacity - total_fuel,
        "start_weight_kg": params.MTOW,
        "end_weight_kg": current_weight,
        "segments": segment_results,
        "optimal_speeds": opt,
    }

    if verbose:
        print_mission_report(params, mission, summary)

    return summary


# ──────────────────────────────────────────────
# OpenMDAO-optimized cruise speed
# ──────────────────────────────────────────────

def optimize_cruise_speed(params: AircraftParams) -> dict:
    """
    Use OpenMDAO's optimizer to find the cruise speed that minimizes
    fuel burn per unit distance (i.e., maximizes range).

    For a jet: minimize TSFC * D / V  (fuel per distance = fuel_rate / V)
    Subject to: level flight (CL = W / (q * S)), CL < CL_max
    """
    prob = om.Problem()
    model = prob.model

    # Inputs
    ivc = om.IndepVarComp()
    ivc.add_output('V', val=100.0, units='m/s', lower=30.0, upper=400.0)
    ivc.add_output('rho', val=atmosphere(params.altitude_cruise)['rho'], units='kg/m**3')
    ivc.add_output('S', val=params.wing_area, units='m**2')
    ivc.add_output('CD0', val=params.CD0)
    ivc.add_output('k', val=params.k)
    ivc.add_output('W', val=params.MTOW * G, units='N')
    ivc.add_output('TSFC', val=params.TSFC, units='1/s')
    ivc.add_output('BSFC', val=params.BSFC, units='kg/(kW*s)')
    ivc.add_output('eta_prop', val=params.eta_prop)
    model.add_subsystem('ivc', ivc, promotes=['*'])

    # CL from level flight balance
    model.add_subsystem('CL_calc', om.ExecComp(
        'CL = W / (0.5 * rho * V**2 * S)',
        CL={'val': 0.5},
        W={'units': 'N'},
        rho={'units': 'kg/m**3'},
        V={'units': 'm/s'},
        S={'units': 'm**2'},
    ), promotes=['W', 'rho', 'S'])
    model.connect('V', 'CL_calc.V')

    # Drag
    model.add_subsystem('drag_calc', om.ExecComp(
        'D = 0.5 * rho * V**2 * S * (CD0 + k * CL**2)',
        D={'units': 'N'},
        rho={'units': 'kg/m**3'},
        V={'units': 'm/s'},
        S={'units': 'm**2'},
    ), promotes=['rho', 'S', 'CD0', 'k'])
    model.connect('V', 'drag_calc.V')
    model.connect('CL_calc.CL', 'drag_calc.CL')

    if params.propulsion_type == "turboprop":
        # Fuel per distance = BSFC * P / (1000 * V) = BSFC * D * V / (eta * 1000 * V) = BSFC * D / (eta * 1000)
        # Minimizing D minimizes fuel per distance for turboprop
        model.add_subsystem('fuel_per_dist', om.ExecComp(
            'fpd = BSFC * D / (eta_prop * 1000.0)',
            fpd={'units': 'kg/m'},
            D={'units': 'N'},
            BSFC={'units': 'kg/(kW*s)'},
            eta_prop={'val': 0.82},
        ), promotes=['BSFC'])
        model.connect('drag_calc.D', 'fuel_per_dist.D')
    else:
        # Jet: fuel per distance = TSFC * D / V
        model.add_subsystem('fuel_per_dist', om.ExecComp(
            'fpd = TSFC * D / V',
            fpd={'units': 'kg/m'},
            D={'units': 'N'},
            V={'units': 'm/s'},
            TSFC={'units': '1/s'},
        ), promotes=['TSFC'])
        model.connect('drag_calc.D', 'fuel_per_dist.D')
        model.connect('V', 'fuel_per_dist.V')

    # Objective and design var — scale for optimizer convergence
    model.add_objective('fuel_per_dist.fpd', ref=0.01)
    model.add_design_var('V', lower=30.0, upper=400.0, ref=200.0)

    prob.driver = om.ScipyOptimizeDriver()
    prob.driver.options['optimizer'] = 'SLSQP'
    prob.driver.options['maxiter'] = 200
    prob.driver.options['tol'] = 1e-9

    prob.setup()
    prob.run_model()

    # Run optimization
    prob.run_driver()

    V_opt = prob.get_val('V')[0]
    CL_opt = prob.get_val('CL_calc.CL')[0]
    D_opt = prob.get_val('drag_calc.D')[0]
    fpd_opt = prob.get_val('fuel_per_dist.fpd')[0]

    return {
        "optimal_cruise_speed_ms": V_opt,
        "optimal_cruise_speed_kt": V_opt * 1.94384,
        "optimal_cruise_mach": V_opt / atmosphere(params.altitude_cruise)['a'],
        "optimal_cruise_CL": CL_opt,
        "optimal_cruise_drag_N": D_opt,
        "fuel_per_distance_kg_m": fpd_opt,
        "fuel_per_distance_lb_nm": fpd_opt * 2.20462 / 0.000539957,  # kg/m → lb/nm
    }


def optimize_loiter_speed(params: AircraftParams) -> dict:
    """
    Use OpenMDAO to find the loiter speed that minimizes fuel burn
    per unit time (i.e., maximizes endurance).

    Minimize TSFC * D (fuel rate) subject to level flight.
    """
    prob = om.Problem()
    model = prob.model

    ivc = om.IndepVarComp()
    ivc.add_output('V', val=100.0, units='m/s', lower=50.0, upper=300.0)
    ivc.add_output('rho', val=atmosphere(params.altitude_cruise)['rho'], units='kg/m**3')
    ivc.add_output('S', val=params.wing_area, units='m**2')
    ivc.add_output('CD0', val=params.CD0)
    ivc.add_output('k', val=params.k)
    ivc.add_output('W', val=params.MTOW * G, units='N')
    ivc.add_output('TSFC', val=params.TSFC, units='1/s')
    ivc.add_output('BSFC', val=params.BSFC, units='kg/(kW*s)')
    ivc.add_output('eta_prop', val=params.eta_prop)
    model.add_subsystem('ivc', ivc, promotes=['*'])

    model.add_subsystem('CL_calc', om.ExecComp(
        'CL = W / (0.5 * rho * V**2 * S)',
        CL={'val': 0.5},
        W={'units': 'N'},
        rho={'units': 'kg/m**3'},
        V={'units': 'm/s'},
        S={'units': 'm**2'},
    ), promotes=['W', 'rho', 'S'])
    model.connect('V', 'CL_calc.V')

    model.add_subsystem('drag_calc', om.ExecComp(
        'D = 0.5 * rho * V**2 * S * (CD0 + k * CL**2)',
        D={'units': 'N'},
        rho={'units': 'kg/m**3'},
        V={'units': 'm/s'},
        S={'units': 'm**2'},
    ), promotes=['rho', 'S', 'CD0', 'k'])
    model.connect('V', 'drag_calc.V')
    model.connect('CL_calc.CL', 'drag_calc.CL')

    if params.propulsion_type == "turboprop":
        # Fuel rate = BSFC * P / 1000 = BSFC * D * V / (eta * 1000)
        # Minimize D*V (power required) for max endurance
        model.add_subsystem('fuel_rate', om.ExecComp(
            'fr = BSFC * D * V / (eta_prop * 1000.0)',
            fr={'units': 'kg/s'},
            D={'units': 'N'},
            V={'units': 'm/s'},
            BSFC={'units': 'kg/(kW*s)'},
            eta_prop={'val': 0.82},
        ), promotes=['BSFC'])
        model.connect('drag_calc.D', 'fuel_rate.D')
        model.connect('V', 'fuel_rate.V')
    else:
        # Jet: fuel rate = TSFC * D (minimize D for max endurance)
        model.add_subsystem('fuel_rate', om.ExecComp(
            'fr = TSFC * D',
            fr={'units': 'kg/s'},
            D={'units': 'N'},
            TSFC={'units': '1/s'},
        ), promotes=['TSFC'])
        model.connect('drag_calc.D', 'fuel_rate.D')

    model.add_objective('fuel_rate.fr', ref=1.0)
    model.add_design_var('V', lower=50.0, upper=300.0, ref=150.0)

    prob.driver = om.ScipyOptimizeDriver()
    prob.driver.options['optimizer'] = 'SLSQP'
    prob.driver.options['maxiter'] = 200
    prob.driver.options['tol'] = 1e-9

    prob.setup()
    prob.run_driver()

    V_opt = prob.get_val('V')[0]
    CL_opt = prob.get_val('CL_calc.CL')[0]
    D_opt = prob.get_val('drag_calc.D')[0]
    fr_opt = prob.get_val('fuel_rate.fr')[0]

    return {
        "optimal_loiter_speed_ms": V_opt,
        "optimal_loiter_speed_kt": V_opt * 1.94384,
        "optimal_loiter_mach": V_opt / atmosphere(params.altitude_cruise)['a'],
        "optimal_loiter_CL": CL_opt,
        "optimal_loiter_drag_N": D_opt,
        "fuel_rate_kg_s": fr_opt,
        "endurance_h_per_kg": 1.0 / fr_opt / 3600.0,  # hours per kg of fuel
    }


# ──────────────────────────────────────────────
# Pretty printing
# ──────────────────────────────────────────────

def print_mission_report(params: AircraftParams, mission: Mission, summary: dict):
    """Print a formatted mission performance report."""
    print("=" * 64)
    print("  AIRCRAFT PERFORMANCE REPORT")
    print("=" * 64)
    print(f"  Aircraft MTOW:     {params.MTOW:>10.0f} kg  ({params.MTOW*2.20462:.0f} lb)")
    print(f"  OEW:               {params.OEW:>10.0f} kg  ({params.OEW*2.20462:.0f} lb)")
    print(f"  Fuel Capacity:     {params.fuel_capacity:>10.0f} kg  ({params.fuel_capacity*2.20462:.0f} lb)")
    print(f"  Wing Area:         {params.wing_area:>10.1f} m²")
    print(f"  Aspect Ratio:      {params.AR:>10.2f}")
    print(f"  CD0:               {params.CD0:>10.4f}")
    print(f"  k (induced):       {params.k:>10.4f}")
    if params.propulsion_type == "turboprop":
        print(f"  Propulsion:        TURBOPROP")
        print(f"  BSFC:              {params.BSFC*3600:>10.3f} kg/(kW·h)")
        print(f"  Prop efficiency:   {params.eta_prop:>10.2f}")
        print(f"  Engines:           {params.num_engines} x "
              f"{params.power_per_engine/1000:.0f} kW")
    else:
        print(f"  Propulsion:        JET")
        print(f"  TSFC:              {params.TSFC:>10.2e} 1/s")
        print(f"  Engines:           {params.num_engines} x "
              f"{params.thrust_per_engine/1000:.0f} kN")
    print()

    # Optimal speeds
    opt = summary["optimal_speeds"]
    print("-" * 64)
    print("  OPTIMAL SPEEDS (analytical)")
    print("-" * 64)
    print(f"  Optimal Cruise:    {opt['cruise_speed_ms']:>8.1f} m/s  "
          f"({opt['cruise_speed_kt']:.0f} kt,  M{opt['cruise_mach']:.2f})")
    print(f"    CL={opt['cruise_CL']:.3f}  L/D={opt['cruise_LD']:.1f}")
    print(f"  Optimal Loiter:    {opt['loiter_speed_ms']:>8.1f} m/s  "
          f"({opt['loiter_speed_kt']:.0f} kt,  M{opt['loiter_mach']:.2f})")
    print(f"    CL={opt['loiter_CL']:.3f}  L/D={opt['loiter_LD']:.1f}")
    print(f"  Max L/D:           {opt['max_LD']:.1f}  "
          f"at {opt['max_LD_speed_ms']:.1f} m/s ({opt['max_LD_speed_kt']:.0f} kt)")
    print()

    # Mission segments
    print("-" * 64)
    print("  MISSION PROFILE")
    print("-" * 64)
    print(f"  {'Segment':<10} {'Duration':>10} {'Speed':>10} {'Thrust':>10} "
          f"{'Fuel Rate':>12} {'Fuel Burn':>10} {'Wt End':>10}")
    print(f"  {'':<10} {'(s)':>10} {'(m/s)':>10} {'(kN)':>10} "
          f"{'(kg/s)':>12} {'(kg)':>10} {'(kg)':>10}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*12} {'-'*10} {'-'*10}")

    for seg in summary["segments"]:
        print(f"  {seg['segment']:<10} {seg['duration_s']:>10.1f} "
              f"{seg['speed_ms']:>10.1f} {seg['thrust_N']/1000:>10.1f} "
              f"{seg['fuel_rate_kg_s']:>12.4f} {seg['fuel_burn_kg']:>10.1f} "
              f"{seg['weight_end_kg']:>10.0f}")

    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*12} {'-'*10} {'-'*10}")
    total_duration = sum(s["duration_s"] for s in summary["segments"])
    print(f"  {'TOTAL':<10} {total_duration:>10.1f} {'':>10} {'':>10} "
          f"{'':>12} {summary['total_fuel_kg']:>10.1f} "
          f"{summary['end_weight_kg']:>10.0f}")
    print()

    # Summary
    print("-" * 64)
    print("  FUEL SUMMARY")
    print("-" * 64)
    print(f"  Total Fuel Burned:     {summary['total_fuel_kg']:.1f} kg  "
          f"({summary['total_fuel_lb']:.0f} lb,  ~{summary['total_fuel_gal']:.0f} gal Jet-A)")
    print(f"  Fuel Remaining:        {summary['fuel_remaining_kg']:.1f} kg  "
          f"({summary['fuel_remaining_kg']*2.20462:.0f} lb)")
    if summary['fuel_remaining_kg'] < 0:
        print(f"  *** INSUFFICIENT FUEL — mission exceeds capacity by "
              f"{abs(summary['fuel_remaining_kg']):.0f} kg ***")
    print(f"  Start Weight:          {summary['start_weight_kg']:.0f} kg")
    print(f"  End Weight:            {summary['end_weight_kg']:.0f} kg")
    print("=" * 64)


def print_optimization_results(cruise_opt: dict, loiter_opt: dict,
                               fuel_capacity: float = 0.0):
    """Print OpenMDAO optimization results."""
    print()
    print("=" * 64)
    print("  OPENMDAO OPTIMIZATION RESULTS")
    print("=" * 64)
    print()
    print("  Optimal Cruise Speed (min fuel/distance):")
    print(f"    Speed:     {cruise_opt['optimal_cruise_speed_ms']:.1f} m/s  "
          f"({cruise_opt['optimal_cruise_speed_kt']:.0f} kt,  "
          f"M{cruise_opt['optimal_cruise_mach']:.2f})")
    print(f"    CL:        {cruise_opt['optimal_cruise_CL']:.3f}")
    print(f"    Drag:      {cruise_opt['optimal_cruise_drag_N']/1000:.1f} kN")
    print(f"    Fuel/dist: {cruise_opt['fuel_per_distance_kg_m']*1000:.4f} kg/km  "
          f"({cruise_opt['fuel_per_distance_lb_nm']:.2f} lb/nm)")
    print()
    print("  Optimal Loiter Speed (min fuel rate, max endurance):")
    print(f"    Speed:     {loiter_opt['optimal_loiter_speed_ms']:.1f} m/s  "
          f"({loiter_opt['optimal_loiter_speed_kt']:.0f} kt,  "
          f"M{loiter_opt['optimal_loiter_mach']:.2f})")
    print(f"    CL:        {loiter_opt['optimal_loiter_CL']:.3f}")
    print(f"    Drag:      {loiter_opt['optimal_loiter_drag_N']/1000:.1f} kN")
    print(f"    Fuel rate: {loiter_opt['fuel_rate_kg_s']:.4f} kg/s  "
          f"({loiter_opt['fuel_rate_kg_s']*3600:.1f} kg/h)")
    endurance_h = loiter_opt['endurance_h_per_kg'] * fuel_capacity
    print(f"    Endurance: {loiter_opt['endurance_h_per_kg']:.4f} h per kg  "
          f"({endurance_h:.1f} h with full fuel)")
    print("=" * 64)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    """Run aircraft performance analysis."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Aircraft performance analysis using OpenMDAO")

    # Presets
    parser.add_argument('--preset', type=str, default=None,
                        choices=['737', 'cl415', 'c172'],
                        help='Aircraft preset: 737 (737-800), cl415 (CL-415), c172 (Cessna 172)')

    # Aircraft parameters
    parser.add_argument('--wingspan', type=float, default=None,
                        help='Wingspan in meters')
    parser.add_argument('--chord', type=float, default=None,
                        help='Mean aerodynamic chord in meters')
    parser.add_argument('--cl-max', type=float, default=None,
                        help='Max lift coefficient')
    parser.add_argument('--cl-cruise', type=float, default=None,
                        help='Cruise lift coefficient')
    parser.add_argument('--cd0', type=float, default=None,
                        help='Zero-lift drag coefficient')
    parser.add_argument('--k', type=float, default=None,
                        help='Induced drag factor')
    parser.add_argument('--mtow', type=float, default=None,
                        help='Max takeoff weight in kg')
    parser.add_argument('--oew', type=float, default=None,
                        help='Operating empty weight in kg')
    parser.add_argument('--fuel', type=float, default=None,
                        help='Fuel capacity in kg')
    parser.add_argument('--tsfc', type=float, default=None,
                        help='TSFC in 1/s (jet)')
    parser.add_argument('--bsfc', type=float, default=None,
                        help='BSFC in kg/kWh (turboprop, will be converted)')
    parser.add_argument('--eta-prop', type=float, default=None,
                        help='Propeller efficiency (turboprop)')
    parser.add_argument('--power', type=float, default=None,
                        help='Power per engine in W (turboprop)')
    parser.add_argument('--engines', type=int, default=None,
                        help='Number of engines')
    parser.add_argument('--thrust', type=float, default=None,
                        help='Thrust per engine in N (jet)')
    parser.add_argument('--altitude', type=float, default=None,
                        help='Cruise altitude in meters')
    parser.add_argument('--propulsion', type=str, default=None,
                        choices=['jet', 'turboprop'],
                        help='Propulsion type')
    parser.add_argument('--wing-area', type=float, default=None,
                        help='Wing area in m² (overrides span*chord)')

    # Mission parameters
    parser.add_argument('--taxi-time', type=float, default=600,
                        help='Taxi time in seconds (default: 600)')
    parser.add_argument('--takeoff-time', type=float, default=60,
                        help='Takeoff time in seconds (default: 60)')
    parser.add_argument('--cruise-distance', type=float, default=1852000,
                        help='Cruise distance in meters (default: 1852000 = 1000 nm)')
    parser.add_argument('--land-time', type=float, default=300,
                        help='Landing time in seconds (default: 300)')
    parser.add_argument('--no-optimize', action='store_true',
                        help='Skip OpenMDAO optimization (analytical only)')
    args = parser.parse_args()

    # --- Presets ---
    presets = {
        '737': dict(
            wingspan=35.79, chord=4.17, cl_max=2.2, cl_cruise=0.5,
            cd0=0.018, k=0.045, mtow=79010, oew=41130, fuel=21000,
            tsfc=1.78e-5, engines=2, thrust=121000, altitude=10668,
            propulsion='jet', cruise_distance=1852000,
        ),
        'cl415': dict(
            wingspan=28.38, wing_area=100.0, cl_max=2.19, cl_cruise=0.43,
            cd0=0.0414, k=0.0507, mtow=19890, oew=12880, fuel=4650,
            bsfc=0.286/3600, eta_prop=0.82, power=1775000, engines=2,
            altitude=1500, propulsion='turboprop',
            cruise_distance=2427000,  # ferry range
        ),
        'c172': dict(
            wingspan=11.0, chord=1.5, cl_max=1.8, cl_cruise=0.4,
            cd0=0.028, k=0.052, mtow=1110, oew=770, fuel=144,
            bsfc=0.286/3600, eta_prop=0.80, power=120000, engines=1,
            altitude=2438, propulsion='turboprop',
            cruise_distance=1277000,  # ~690 nm
        ),
    }

    p = {}
    if args.preset:
        p = presets[args.preset].copy()
    else:
        # Default to 737 if nothing specified
        p = presets['737'].copy()

    # Override with CLI args
    cli_map = {
        'wingspan': args.wingspan, 'chord': args.chord,
        'cl_max': args.cl_max, 'cl_cruise': args.cl_cruise,
        'cd0': args.cd0, 'k': args.k, 'mtow': args.mtow,
        'oew': args.oew, 'fuel': args.fuel, 'tsfc': args.tsfc,
        'bsfc': args.bsfc / 3600 if args.bsfc is not None else None, 'eta_prop': args.eta_prop,
        'power': args.power, 'engines': args.engines,
        'thrust': args.thrust, 'altitude': args.altitude,
        'propulsion': args.propulsion, 'wing_area': args.wing_area,
    }
    for key, val in cli_map.items():
        if val is not None:
            p[key] = val

    # Mission (use preset cruise distance if set, else CLI default)
    cruise_dist = p.pop('cruise_distance', args.cruise_distance)

    # Build aircraft params
    params = AircraftParams(
        wingspan=p['wingspan'],
        chord=p.get('chord', p['wingspan'] / 8.0),
        CL_max=p['cl_max'],
        CL_cruise=p['cl_cruise'],
        CD0=p['cd0'],
        k=p['k'],
        MTOW=p['mtow'],
        OEW=p['oew'],
        fuel_capacity=p['fuel'],
        TSFC=p.get('tsfc', 1.78e-5),
        num_engines=p.get('engines', 2),
        thrust_per_engine=p.get('thrust', 121000),
        wing_area=p.get('wing_area'),
        altitude_cruise=p.get('altitude', 10668),
        propulsion_type=p.get('propulsion', 'jet'),
        BSFC=p.get('bsfc', 0.0),
        eta_prop=p.get('eta_prop', 0.82),
        power_per_engine=p.get('power', 0.0),
    )

    # Build mission
    mission = Mission()
    mission.add("taxi", duration_s=args.taxi_time)
    mission.add("takeoff", duration_s=args.takeoff_time)
    mission.add("cruise", distance_m=cruise_dist,
                altitude_m=params.altitude_cruise)
    mission.add("land", duration_s=args.land_time)

    # Run mission analysis
    summary = run_mission(params, mission, verbose=True)

    # OpenMDAO optimization
    if not args.no_optimize:
        cruise_opt = optimize_cruise_speed(params)
        loiter_opt = optimize_loiter_speed(params)
        print_optimization_results(cruise_opt, loiter_opt,
                                   fuel_capacity=params.fuel_capacity)

    return summary


if __name__ == "__main__":
    main()
