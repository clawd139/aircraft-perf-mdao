# Aircraft Performance Analysis (OpenMDAO)

Computes aircraft performance numbers from basic design parameters using [OpenMDAO](https://openmdao.org/) for gradient-based optimization.

## What It Computes

- **Fuel burn per second** for each mission segment: taxi, takeoff, cruise, and landing
- **Mission fuel burn** — define a mission by time (taxi/takeoff/landing) and distance (cruise), and get total fuel consumed with weight progression
- **Optimal cruise speed** — maximizes range (minimizes fuel per distance), solved both analytically and via OpenMDAO SLSQP optimization
- **Optimal loiter speed** — maximizes endurance (minimizes fuel burn rate), solved both ways
- **Max L/D** and the speed at which it occurs

## Quick Start

### Prerequisites

- Python 3.9+
- OpenMDAO 3.x

### Install

```bash
pip install openmdao
```

### Run the Default Example (Boeing 737-800-class, 1000 nm mission)

```bash
python aircraft_perf.py
```

This runs a complete mission analysis with default values approximating a 737-800:
- Taxi: 600 s (10 min)
- Takeoff: 60 s (1 min)
- Cruise: 1852 km (1000 nm) at 35,000 ft
- Landing: 300 s (5 min)

### Sample Output

```
================================================================
  AIRCRAFT PERFORMANCE REPORT
================================================================
  Aircraft MTOW:          79010 kg  (174187 lb)
  Fuel Capacity:          21000 kg  (46297 lb)
  Wing Area:              149.2 m²
  Aspect Ratio:            8.58
  ...

----------------------------------------------------------------
  OPTIMAL SPEEDS (analytical)
----------------------------------------------------------------
  Optimal Cruise:       273.7 m/s  (532 kt,  M0.92)
  Optimal Loiter:       208.0 m/s  (404 kt,  M0.70)
  Max L/D:              17.6  at 208.0 m/s (404 kt)

----------------------------------------------------------------
  MISSION PROFILE
----------------------------------------------------------------
  Segment      Duration      Speed     Thrust    Fuel Rate  Fuel Burn
  taxi            600.0        5.0     16.9 kN    0.3015 kg/s    180.9 kg
  takeoff          60.0       74.4    242.0 kN    4.3076 kg/s    258.5 kg
  cruise         6766.5      273.7     50.9 kN    0.9065 kg/s   6133.8 kg
  land            300.0       77.3     12.1 kN    0.2154 kg/s     64.6 kg
  TOTAL          7726.5                              6637.8 kg

----------------------------------------------------------------
  FUEL SUMMARY
----------------------------------------------------------------
  Total Fuel Burned:     6637.8 kg  (14634 lb,  ~2190 gal Jet-A)
  Fuel Remaining:        14362.2 kg  (31663 lb)

================================================================
  OPENMDAO OPTIMIZATION RESULTS
================================================================
  Optimal Cruise Speed (min fuel/distance):
    Speed:     273.6 m/s  (532 kt,  M0.92)   ← matches analytical
  Optimal Loiter Speed (min fuel rate, max endurance):
    Speed:     207.9 m/s  (404 kt,  M0.70)   ← matches analytical
    Endurance: 7.4 h with full fuel
```

## Customizing Aircraft Parameters

All parameters can be set via command-line arguments:

```bash
python aircraft_perf.py \
  --wingspan 35.79 \
  --chord 4.17 \
  --cl-max 2.2 \
  --cl-cruise 0.5 \
  --cd0 0.018 \
  --k 0.045 \
  --mtow 79010 \
  --oew 41130 \
  --fuel 21000 \
  --tsfc 1.78e-5 \
  --engines 2 \
  --thrust 121000 \
  --altitude 10668 \
  --taxi-time 600 \
  --takeoff-time 60 \
  --cruise-distance 1852000 \
  --land-time 300
```

### Parameter Reference

| Parameter | Flag | Unit | Description |
|-----------|------|------|-------------|
| Wingspan | `--wingspan` | m | Wing span |
| Chord | `--chord` | m | Mean aerodynamic chord |
| CL_max | `--cl-max` | — | Max lift coefficient (takeoff/landing) |
| CL_cruise | `--cl-cruise` | — | Cruise lift coefficient (reference) |
| CD0 | `--cd0` | — | Zero-lift drag coefficient |
| k | `--k` | — | Induced drag factor = 1/(π·e·AR) |
| MTOW | `--mtow` | kg | Max takeoff weight |
| OEW | `--oew` | kg | Operating empty weight |
| Fuel | `--fuel` | kg | Fuel capacity |
| TSFC | `--tsfc` | 1/s | Thrust-specific fuel consumption |
| Engines | `--engines` | count | Number of engines |
| Thrust | `--thrust` | N | Thrust per engine (sea-level static) |
| Altitude | `--altitude` | m | Cruise altitude |
| Taxi time | `--taxi-time` | s | Taxi duration |
| Takeoff time | `--takeoff-time` | s | Takeoff duration |
| Cruise distance | `--cruise-distance` | m | Cruise distance |
| Land time | `--land-time` | s | Landing duration |

### Skipping Optimization

To get analytical results only (faster, no OpenMDAO optimizer):

```bash
python aircraft_perf.py --no-optimize
```

## Using as a Library

You can import the module and build custom missions programmatically:

```python
from aircraft_perf import AircraftParams, Mission, run_mission, optimal_speeds

# Define your aircraft
params = AircraftParams(
    wingspan=33.91,       # m
    chord=3.95,           # m
    CL_max=2.2,
    CL_cruise=0.5,
    CD0=0.020,
    k=0.040,
    MTOW=74060,
    OEW=38140,
    fuel_capacity=17000,
    TSFC=1.65e-5,         # 1/s
    num_engines=2,
    thrust_per_engine=105000,  # N
    altitude_cruise=11277,     # m (37,000 ft)
)

# Get optimal speeds
opt = optimal_speeds(params)
print(f"Cruise: {opt['cruise_speed_kt']:.0f} kt")
print(f"Loiter: {opt['loiter_speed_kt']:.0f} kt")

# Build a custom mission
mission = Mission()
mission.add("taxi", duration_s=900)          # 15 min taxi
mission.add("takeoff", duration_s=45)
mission.add("cruise", distance_m=2778000,    # 1500 nm
            altitude_m=11277)
mission.add("land", duration_s=240)

# Run it
results = run_mission(params, mission)
print(f"Total fuel: {results['total_fuel_kg']:.0f} kg")
print(f"Fuel remaining: {results['fuel_remaining_kg']:.0f} kg")
```

## How It Works

### Drag Polar

Uses the parabolic drag polar:

```
CD = CD0 + k·CL²
```

where `k = 1/(π·e·AR)` and `AR = wingspan² / wing_area`.

### Optimal Speeds (Analytical)

For a jet aircraft with parabolic drag polar:

- **Optimal cruise speed** (max range): CL = √(CD0 / 3k)
  - Minimizes fuel per unit distance (TSFC·D/V)
- **Optimal loiter speed** (max endurance): CL = √(CD0 / k)
  - Minimizes fuel burn rate (TSFC·D), which occurs at max L/D

### OpenMDAO Optimization

The same problems are solved with OpenMDAO's `ScipyOptimizeDriver` (SLSQP):

- **Cruise**: Minimize `TSFC · D / V` with V as the design variable, subject to level-flight constraint (CL = W / (q·S))
- **Loiter**: Minimize `TSFC · D` with V as the design variable, same level-flight constraint

The optimizer uses finite-difference totals and converges to the same answer as the analytical solution, serving as a verification of the closed-form equations.

### Mission Segments

| Segment | Model |
|---------|-------|
| **Taxi** | Idle thrust (~7% of max), fixed duration |
| **Takeoff** | Full thrust, 1.2× stall speed, fixed duration |
| **Cruise** | Optimal cruise speed, thrust = drag, duration = distance / speed |
| **Landing** | Idle thrust (~5%), 1.3× stall speed, fixed duration |

Weight decreases as fuel burns through each segment, so subsequent segments have lower drag and fuel burn.

### Atmosphere

Uses the International Standard Atmosphere (ISA) model up to 11 km with a lapse rate of 6.5 K/km.

## File Structure

```
aircraft-perf-mdao/
├── aircraft_perf.py    # Main script (all components)
├── README.md           # This file
└── requirements.txt    # Python dependencies
```

## License

MIT
