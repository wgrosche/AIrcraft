"""
Tests for the non-dimensional damping fix and the multi-phase gate formulation.

The full solve is slow (minutes); it only runs with AIRCRAFT_SLOW_TESTS=1.
"""
import json
import os
import unittest
from pathlib import Path

import casadi as ca
import numpy as np

from aircraft.config import DATAPATH, NETWORKPATH
from aircraft.control.phases import GATE_SOLVER_OPTIONS, Gate, GateTraversal, kinematic_guess, guess_states
from aircraft.dynamics.aircraft import Aircraft, AircraftOpts
from aircraft.utils import TrajectoryConfiguration

CONFIG = Path(DATAPATH) / 'glider' / 'problem_definition.json'
X0 = np.array([0, 0, -200, 50, 0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=float)


def make_aircraft(substeps=1):
    config = TrajectoryConfiguration(json.load(open(CONFIG)))
    return Aircraft(opts=AircraftOpts(aircraft_config=config.aircraft, physical_integration_substeps=substeps)), config


def max_eig(aircraft, speed):
    J = ca.Function('J', [aircraft.state, aircraft.control],
                    [ca.jacobian(aircraft.state_derivative(aircraft.state, aircraft.control), aircraft.state)])
    x = X0.copy()
    x[3] = speed
    return np.max(np.abs(np.linalg.eigvals(np.array(J(x, np.zeros(aircraft.num_controls))))))


class TestDamping(unittest.TestCase):
    def test_stiffness_scales_linearly_with_speed(self):
        aircraft, _ = make_aircraft()
        e30, e60 = max_eig(aircraft, 30), max_eig(aircraft, 60)
        # dimensional damping gave ~V^2 scaling (ratio 4); non-dimensional gives ~V (ratio 2)
        self.assertAlmostEqual(e60 / e30, 2.0, delta=0.3)
        self.assertLess(max_eig(aircraft, 50), 60.0)

    def test_damping_opposes_rates(self):
        aircraft, _ = make_aircraft()
        u = np.zeros(aircraft.num_controls)
        for i in range(3):
            x = X0.copy()
            x[10 + i] = 1.0
            omega_dot = np.array(aircraft.state_derivative(x, u)).ravel()[10:13]
            self.assertLess(omega_dot[i], 0.0, f"rate {i} is not damped")


POLY_PATH = Path(NETWORKPATH) / 'fitted_models_casadi.pkl'


@unittest.skipUnless(POLY_PATH.exists(), 'polynomial model file not present')
class TestPolynomialModel(unittest.TestCase):
    def test_rebuilt_functions_match_sklearn(self):
        import warnings
        from aircraft.dynamics.coefficient_models import _SkipCasadiUnpickler, polynomial_function
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')                       # sklearn version warnings
            fitted = _SkipCasadiUnpickler(open(POLY_PATH, 'rb')).load()['fitted_models']
            rng = np.random.default_rng(0)
            X = np.c_[rng.uniform(400, 3000, 50), rng.uniform(-0.17, 0.17, (50, 2)), rng.uniform(-5, 5, (50, 2))]
            for name, fit in fitted.items():
                f = polynomial_function(name, fit)
                ours = np.array([float(f(x)) for x in X])
                ref = fit['model'].predict(fit['poly'].transform(X[:, 1:]))
                np.testing.assert_allclose(ours, ref, atol=1e-12, err_msg=name)

    def test_aircraft_builds_with_poly_model(self):
        config = TrajectoryConfiguration(json.load(open(CONFIG)))
        aircraft = Aircraft(opts=AircraftOpts(aircraft_config=config.aircraft, coeff_model_type='poly',
                                              coeff_model_path=str(POLY_PATH)))
        xdot = aircraft.state_derivative(X0, np.zeros(aircraft.num_controls))
        self.assertTrue(np.all(np.isfinite(np.array(xdot))))


class TestGate(unittest.TestCase):
    def test_constructors(self):
        g = Gate.plane('x', 150, direction=1)
        self.assertTrue(g.is_plane)
        self.assertEqual(g.axes, [0])
        p = Gate.point([1, 2, 3], tolerance=2.0)
        self.assertFalse(p.is_plane)
        self.assertAlmostEqual(p.error(np.array([1, 2, 5])), 2.0)
        with self.assertRaises(ValueError):
            Gate({0: 1.0, 1: 2.0}, direction=1)      # direction needs a single-axis gate
        with self.assertRaises(ValueError):
            Gate.plane('x', 0, direction=2)

    def test_from_config(self):
        _, config = make_aircraft()
        gates = Gate.from_config(config)
        raw = json.load(open(CONFIG))['waypoints']
        self.assertEqual(len(gates), len(raw['waypoints']))
        self.assertEqual(gates[0].axes, sorted(raw['waypoint_indices']))
        np.testing.assert_allclose(gates[0].values, np.array(raw['waypoints'][0])[raw['waypoint_indices']])


class TestKinematicGuess(unittest.TestCase):
    def test_reaches_planes_in_order(self):
        gates = [Gate.plane('x', 150, direction=1), Gate.plane('x', 0, direction=-1)]
        kg = kinematic_guess(gates, X0)
        self.assertEqual(len(kg.phases), 2)
        self.assertAlmostEqual(kg.phases[0]['p'][-1][0], 150.0, places=6)
        self.assertAlmostEqual(kg.phases[1]['p'][-1][0], 0.0, places=6)
        self.assertAlmostEqual(kg.durations[0], 150.0 / 50.0 / np.cos(np.arctan(0.1)), delta=0.05)

    def test_states_are_consistent_with_model(self):
        aircraft, _ = make_aircraft()
        kg = kinematic_guess([Gate.plane('x', 150, direction=1), Gate.plane('x', 0, direction=-1)], X0)
        s = guess_states(kg.phases[1], 60, mass=aircraft.mass, reference_area=aircraft.S)
        u = np.zeros(aircraft.num_controls)
        np.testing.assert_allclose(np.linalg.norm(s[6:10], axis=0), 1.0, atol=1e-9)
        beta = np.array([float(aircraft.beta(s[:, i], u)) for i in range(s.shape[1])])
        self.assertLess(np.max(np.abs(beta)), np.deg2rad(1.0))   # coordinated turn


class TestGateTraversalSetup(unittest.TestCase):
    def setUp(self):
        self.aircraft, _ = make_aircraft()
        self.gates = [Gate.plane('x', 150, direction=1), Gate.plane('x', 0, direction=-1)]
        self.problem = GateTraversal(aircraft=self.aircraft, gates=self.gates, initial_state=X0, plotting=False)
        self.guess = self.problem.initialise()
        self.problem.setup(self.guess)

    def test_phase_layout(self):
        pb = self.problem
        self.assertEqual(pb.num_nodes, sum(pb.phase_nodes))
        self.assertAlmostEqual(pb.opts['dt_max'], pb.opts['trapezoidal_dt_max'])
        for k, i in enumerate(pb.phase_end):
            self.assertAlmostEqual(self.guess[0, i], self.gates[k].values[0], places=6)
        np.testing.assert_allclose(self.guess[:13, 0], X0)

    def test_time_grid_uses_phase_durations(self):
        pb = self.problem
        T = np.array([2.0, 7.0])
        f = ca.Function('t', [pb.T_var], [pb.times, pb.time])
        times, total = (np.array(v).ravel() for v in f(T / pb.T_scale))
        self.assertAlmostEqual(float(total[0]), 9.0)
        self.assertAlmostEqual(times[pb.phase_end[0] - 1], 2.0)
        self.assertAlmostEqual(times[-1], 9.0)


    def test_state_variables_are_scaled(self):
        pb = self.problem
        self.assertEqual(list(pb.scale_state), pb.opts['state_scale'])
        # decision variables enter the state through the scale: d state / d var = scale
        v = pb.opti.x
        J = ca.Function('J', [v], [ca.jacobian(pb.state[:, 1], v)])(np.zeros(v.shape))
        self.assertAlmostEqual(float(ca.mmax(ca.fabs(J[0, :]))), 100.0)

    def fake_result(self, pb, guess):
        """A solution()-shaped dict built from a guess, standing in for a previous solve."""
        dts = np.repeat(pb.T_guess / np.array(pb.phase_nodes), pb.phase_nodes)
        return {'phase_durations': pb.T_guess, 'gate_nodes': [int(i) for i in pb.phase_end],
                'times': np.concatenate([[0.0], np.cumsum(dts)]),
                'state': guess[:13], 'control': guess[13:, :-1] + 1.0}

    def test_warm_start_reuses_previous_phases(self):
        prev = self.fake_result(self.problem, self.guess)
        aircraft, _ = make_aircraft()
        pb = GateTraversal(aircraft=aircraft, gates=self.problem.gates, initial_state=X0, plotting=False,
                           warm_start=prev, opts={'dt_max': 0.06})         # different node counts
        self.assertNotEqual(pb.phase_nodes, self.problem.phase_nodes)
        guess = pb.initialise()
        for k in range(2):                                                 # gate states carried over
            np.testing.assert_allclose(guess[:6, pb.phase_end[k]], self.guess[:6, self.problem.phase_end[k]],
                                       atol=1e-9)
        np.testing.assert_allclose(guess[13:16], 1.0)                      # controls carried over
        np.testing.assert_allclose(np.linalg.norm(guess[6:10], axis=0), 1.0)
        self.assertEqual(pb.solver_opts['ipopt']['mu_init'], pb.opts['warm_start_mu_init'])

    def test_warm_start_prefix_then_kinematic(self):
        aircraft, _ = make_aircraft()
        one = GateTraversal(aircraft=aircraft, gates=self.problem.gates[:1], initial_state=X0, plotting=False)
        prev = self.fake_result(one, one.initialise())
        pb = GateTraversal(aircraft=aircraft, gates=self.problem.gates, initial_state=X0, plotting=False,
                           warm_start=prev)
        self.assertEqual(pb.num_warm_phases, 1)
        guess = pb.initialise()
        self.assertGreater(guess[0, pb.phase_end[0]], 149.9)              # gate 0 from the warm start
        self.assertLess(guess[0, pb.phase_end[1]], 0.1)                   # gate 1 from the kinematic guess


@unittest.skipUnless(os.environ.get('AIRCRAFT_SLOW_TESTS'), "set AIRCRAFT_SLOW_TESTS=1 to run the full solve")
class TestGateTraversalSolve(unittest.TestCase):
    def test_two_planes(self):
        aircraft, _ = make_aircraft()
        gates = [Gate.plane('x', 150, direction=1), Gate.plane('x', 0, direction=-1)]
        opts = {'solver_options': {**GATE_SOLVER_OPTIONS,
                                   'ipopt': {**GATE_SOLVER_OPTIONS['ipopt'], 'print_level': 0}}}
        pb = GateTraversal(aircraft=aircraft, gates=gates, initial_state=X0, plotting=False, opts=opts)
        pb.setup(pb.initialise())
        result = pb.solution(pb.solve())
        self.assertTrue(result['success'])
        np.testing.assert_array_less(result['gate_errors'], 1e-4)
        self.assertLess(result['total_time'], pb.T_guess.sum())
        check = pb.check_dynamics(result)
        self.assertLess(check['max_position_defect'], 0.5)
        self.assertLess(check['max_velocity_defect'], 2.0)


if __name__ == '__main__':
    unittest.main()
