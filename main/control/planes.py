"""
Minimum-time traversal of an ordered list of gates (planes or points) with the multi-phase
formulation in aircraft.control.phases.

    python main/control/planes.py                         # F5B-style: x = 150 -> x = 0
    python main/control/planes.py --laps 2                # 150, 0, 150, 0
    python main/control/planes.py --from-config           # gates from problem_definition.json
    python main/control/planes.py --model poly            # fitted polynomial aerodynamics
    python main/control/planes.py --laps 2 --incremental 2                       # lap 1, then both laps
    python main/control/planes.py --model poly --warm-start-model default        # default first, then poly
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from aircraft.config import DATAPATH, NETWORKPATH
from aircraft.control.phases import GATE_SOLVER_OPTIONS, Gate, GateTraversal
from aircraft.dynamics.aircraft import Aircraft, AircraftOpts
from aircraft.utils import TrajectoryConfiguration

# Default coefficient file and flight envelope [deg] per aerodynamic model. The polynomial fit was
# trained on alpha, beta in +-10 deg, so it is not trusted outside that range.
MODELS = {
    'default': {'path': '', 'alpha': [-20, 20], 'beta': [-10, 10]},
    'linear': {'path': str(Path(DATAPATH) / 'glider' / 'linearised.csv'), 'alpha': [-20, 20], 'beta': [-10, 10]},
    'poly': {'path': str(Path(NETWORKPATH) / 'fitted_models_casadi.pkl'), 'alpha': [-10, 10], 'beta': [-10, 10]},
    'nn': {'path': str(Path(NETWORKPATH) / 'model-dynamics.pth'), 'alpha': [-20, 20], 'beta': [-10, 10]},
}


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
    parser.add_argument('--model', default='default', choices=list(MODELS), help='aerodynamic coefficient model')
    parser.add_argument('--model-path', default=None, help='coefficient file (default depends on --model)')
    parser.add_argument('--alpha-limits', type=float, nargs=2, default=None, metavar=('MIN', 'MAX'),
                        help='angle-of-attack bounds [deg] (default depends on --model)')
    parser.add_argument('--beta-limits', type=float, nargs=2, default=None, metavar=('MIN', 'MAX'),
                        help='sideslip bounds [deg] (default depends on --model)')
    parser.add_argument('--warm-start-model', default=None, choices=list(MODELS),
                        help='solve with this model first and warm-start the --model solve from it')
    parser.add_argument('--incremental', type=int, default=0, metavar='STEP',
                        help='solve with STEP, 2*STEP, ... gates first, warm-starting each from the last')
    parser.add_argument('--no-scaling', action='store_true', help='disable variable scaling')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()

    config = TrajectoryConfiguration(json.load(open(args.config)))
    initial_state = np.array(config.waypoints.initial_state, dtype=float)
    if args.altitude is not None:
        initial_state[2] = -args.altitude                  # NED: z is down

    if args.from_config:
        gates = Gate.from_config(config)
    else:
        gates = []
        for _ in range(args.laps):
            gates += [Gate.plane('x', args.base_b, direction=+1), Gate.plane('x', args.base_a, direction=-1)]

    # Stages: optionally solve with fewer gates first (--incremental) and/or another aerodynamic
    # model (--warm-start-model); each stage starts from the previous stage's solution.
    K = len(gates)
    counts = list(range(args.incremental, K, args.incremental)) + [K] if args.incremental else [K]
    stages = []
    if args.warm_start_model and args.warm_start_model != args.model:
        stages += [(args.warm_start_model, n) for n in counts]
        stages.append((args.model, K))
    else:
        stages += [(args.model, n) for n in counts]

    solver_options = {**GATE_SOLVER_OPTIONS, 'ipopt': {**GATE_SOLVER_OPTIONS['ipopt'], 'max_iter': args.max_iter}}
    aircraft_cache = {}
    result = None
    for s, (name, n) in enumerate(stages):
        last = s == len(stages) - 1
        model = MODELS[name]
        if name not in aircraft_cache:
            aircraft_cache[name] = Aircraft(opts=AircraftOpts(
                aircraft_config=config.aircraft, coeff_model_type=name,
                coeff_model_path=(args.model_path if name == args.model and args.model_path else model['path']),
                physical_integration_substeps=args.substeps))
        problem = GateTraversal(aircraft=aircraft_cache[name], gates=gates[:n], initial_state=initial_state,
                                warm_start=result, plotting=args.plot and last,
                                alpha_limits=(args.alpha_limits if name == args.model and args.alpha_limits
                                              else model['alpha']),
                                beta_limits=(args.beta_limits if name == args.model and args.beta_limits
                                             else model['beta']),
                                opts={'solver_options': solver_options, 'integration': args.integration,
                                      'dt_max': args.dt_max, 'scaling': not args.no_scaling})
        print(f"\n=== stage {s + 1}/{len(stages)}: model {name}, {n} gates, "
              f"{'warm start' if result is not None else 'kinematic guess'} ===")
        print("Nodes per phase:", problem.phase_nodes, " guessed durations:", problem.T_guess.round(2))

        t0 = time.time()
        problem.setup(problem.initialise())
        sol = problem.solve()
        result = problem.solution(sol)
        stats = problem.opti.stats()
        print(f"stage {s + 1}: success {result['success']}, total time {result['total_time']:.3f} s, "
              f"{stats.get('iter_count')} iterations, {time.time() - t0:.1f} s wall")
        if not result['success'] and not last:
            print("warning: stage did not converge; continuing from its last iterate")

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
