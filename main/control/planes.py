"""
Minimum-time traversal of an ordered list of gates (planes or points) with the multi-phase
formulation in aircraft.control.phases.

    python main/control/planes.py                         # F5B-style: x = 150 -> x = 0
    python main/control/planes.py --laps 2                # 150, 0, 150, 0
    python main/control/planes.py --from-config           # gates from problem_definition.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from aircraft.config import DATAPATH
from aircraft.control.phases import GATE_SOLVER_OPTIONS, Gate, GateTraversal
from aircraft.dynamics.aircraft import Aircraft, AircraftOpts
from aircraft.utils import TrajectoryConfiguration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(Path(DATAPATH) / 'glider' / 'problem_definition.json'))
    parser.add_argument('--from-config', action='store_true', help='use the config waypoints as gates')
    parser.add_argument('--base-a', type=float, default=0.0, help='x of plane A')
    parser.add_argument('--base-b', type=float, default=150.0, help='x of plane B')
    parser.add_argument('--laps', type=int, default=1, help='number of A->B->A laps')
    parser.add_argument('--dt-max', type=float, default=None, help='largest interval length [s]')
    parser.add_argument('--integration', default='trapezoidal', choices=['trapezoidal', 'explicit'])
    parser.add_argument('--substeps', type=int, default=1, help='RK4 substeps per interval (explicit only)')
    parser.add_argument('--altitude', type=float, default=None, help='override the start altitude [m]')
    parser.add_argument('--max-iter', type=int, default=3000)
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()

    config = TrajectoryConfiguration(json.load(open(args.config)))
    aircraft = Aircraft(opts=AircraftOpts(aircraft_config=config.aircraft,
                                          physical_integration_substeps=args.substeps))
    initial_state = np.array(config.waypoints.initial_state, dtype=float)
    if args.altitude is not None:
        initial_state[2] = -args.altitude                  # NED: z is down

    if args.from_config:
        gates = Gate.from_config(config)
    else:
        gates = []
        for _ in range(args.laps):
            gates += [Gate.plane('x', args.base_b, direction=+1), Gate.plane('x', args.base_a, direction=-1)]

    solver_options = {**GATE_SOLVER_OPTIONS, 'ipopt': {**GATE_SOLVER_OPTIONS['ipopt'], 'max_iter': args.max_iter}}
    problem = GateTraversal(aircraft=aircraft, gates=gates, initial_state=initial_state,
                            plotting=args.plot,
                            opts={'solver_options': solver_options, 'integration': args.integration,
                                  'dt_max': args.dt_max})
    print("Nodes per phase:", problem.phase_nodes, " guessed durations:", problem.kinematic.durations.round(2))

    problem.setup(problem.initialise())
    sol = problem.solve()
    result = problem.solution(sol)
    check = problem.check_dynamics(result)

    print(f"success: {result['success']}")
    print(f"total time: {result['total_time']:.3f} s")
    print("gate times:", result['gate_times'].round(3))
    print("gate errors (optimiser):", result['gate_errors'].round(3))
    print(f"local integration defects (fine RK4 per interval): position {check['max_position_defect']:.3f} m, "
          f"velocity {check['max_velocity_defect']:.3f} m/s, body rate {check['max_rate_defect']:.3f} rad/s")

    if args.plot:
        import matplotlib.pyplot as plt
        problem.plot(sol)
        plt.show(block=True)


if __name__ == '__main__':
    main()
