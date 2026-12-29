"""
Multi-phase minimum-time traversal of an ordered list of gates (planes or points).

Each gate k ends phase k. Phase k has a fixed number of nodes N_k and a free duration T_k, so
the time step inside phase k is T_k / N_k. The gate condition is a hard constraint on the last
node of its phase and the objective is the total time sum_k T_k (plus a small control-rate
regulariser). Because the gate order is known, no complementarity constraints are needed.

Example
-------
    gates = [Gate.plane('x', 150.0, direction=+1), Gate.plane('x', 0.0, direction=-1)]
    problem = GateTraversal(aircraft=aircraft, gates=gates, initial_state=x0, plotting=False)
    problem.setup(problem.initialise())
    sol = problem.solve()
    result = problem.solution(sol)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Union, Mapping, List

import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation as R

from aircraft.control.aircraft import AircraftControl
from aircraft.control.base import ControlNode
from aircraft.dynamics.aircraft import Aircraft

__all__ = ['Gate', 'GateTraversal', 'KinematicGuess', 'kinematic_guess']

AXES = {'x': 0, 'y': 1, 'z': 2, 'n': 0, 'e': 1, 'd': 2}
G = 9.81


def _axis(axis: Union[int, str]) -> int:
    if isinstance(axis, str):
        return AXES[axis.lower()]
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, 2 or one of {list(AXES)}; got {axis}")
    return int(axis)


@dataclass(frozen=True)
class Gate:
    """
    A goal on the NED position.

    target:    position axis -> required value. One axis is a plane, all three a point.
    tolerance: 0 for an exact condition, otherwise the allowed Euclidean distance over the
               targeted axes.
    direction: single-axis gates only: required sign (+1 or -1) of the velocity along the axis
               when the gate is reached, i.e. the side the plane must be crossed from.
    """
    target: Mapping[int, float]
    tolerance: float = 0.0
    direction: Optional[int] = None

    def __post_init__(self):
        if not self.target:
            raise ValueError("Gate needs at least one target axis")
        if self.direction is not None:
            if len(self.target) != 1:
                raise ValueError("direction is only defined for single-axis (plane) gates")
            if self.direction not in (-1, 1):
                raise ValueError("direction must be +1 or -1")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")

    @classmethod
    def plane(cls, axis: Union[int, str], value: float, direction: Optional[int] = None,
              tolerance: float = 0.0) -> "Gate":
        return cls({_axis(axis): float(value)}, tolerance=tolerance, direction=direction)

    @classmethod
    def point(cls, position: Sequence[float], tolerance: float = 0.0,
              axes: Sequence[Union[int, str]] = (0, 1, 2)) -> "Gate":
        axes_i = [_axis(a) for a in axes]
        if len(position) != len(axes_i):
            raise ValueError("position and axes must have the same length")
        return cls(dict(zip(axes_i, map(float, position))), tolerance=tolerance)

    @classmethod
    def from_config(cls, trajectory_config) -> List["Gate"]:
        """Gates from a TrajectoryConfiguration's waypoints, waypoint_indices and tolerance."""
        wp = trajectory_config.waypoints
        idx = list(wp.waypoint_indices)
        points = wp.waypoints[1:] if getattr(wp, 'initial_state', None) is not None else wp.waypoints
        return [cls.point(p[idx], tolerance=wp.tolerance, axes=idx) for p in points]

    @property
    def axes(self) -> List[int]:
        return sorted(self.target)

    @property
    def values(self) -> np.ndarray:
        return np.array([self.target[a] for a in self.axes])

    @property
    def is_plane(self) -> bool:
        return len(self.target) == 1

    def error(self, position: np.ndarray) -> float:
        """Distance from the gate over the targeted axes."""
        return float(np.linalg.norm(np.asarray(position)[self.axes] - self.values))


# --------------------------------------------------------------------------------------------
# Initial guess
# --------------------------------------------------------------------------------------------

@dataclass
class KinematicGuess:
    """Point-mass path through the gates, split into phases."""
    phases: List[dict] = field(default_factory=list)   # each: t, p, psi, phi, gamma, V

    @property
    def durations(self) -> np.ndarray:
        return np.array([ph['t'][-1] for ph in self.phases])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def kinematic_guess(gates: Sequence[Gate], initial_state: np.ndarray, *, bank_max: float = np.deg2rad(75),
                    glide_ratio: float = 10.0, speed: Optional[float] = None, max_climb: float = np.deg2rad(15),
                    heading_gain: float = 3.0, roll_rate_max: float = np.deg2rad(120), sim_dt: float = 0.01,
                    max_phase_time: float = 300.0) -> KinematicGuess:
    """
    Fly a constant-speed point mass through the gates with a bank-limited turn rate.
    Heading steers toward the gate (towards the plane along its normal, or towards the point);
    without an altitude target the path descends at the glide ratio. Bank (and so turn rate)
    changes at most at roll_rate_max.
    """
    x0 = np.asarray(initial_state, dtype=float).ravel()
    p = x0[:3].copy()
    V = float(speed) if speed is not None else float(np.linalg.norm(x0[3:6]))
    if V < 1.0:
        raise ValueError("initial speed too low for a kinematic guess; pass speed=")
    psi = float(np.arctan2(x0[4], x0[3]))
    phi = 0.0
    turn_rate_max = G * np.tan(bank_max) / V
    glide_gamma = -np.arctan(1.0 / glide_ratio)

    out = KinematicGuess()
    for k, gate in enumerate(gates):
        t = 0.0
        rec = {'t': [0.0], 'p': [p.copy()], 'psi': [psi], 'phi': [phi], 'gamma': [glide_gamma]}
        while True:
            # desired heading
            if gate.is_plane and gate.axes[0] == 2:
                psi_des = psi
            elif gate.is_plane:
                a = gate.axes[0]
                sign = gate.direction if gate.direction is not None else np.sign(gate.values[0] - p[a]) or 1.0
                e = np.zeros(2)
                e[a] = sign
                psi_des = np.arctan2(e[1], e[0])
            else:
                tgt = p.copy()
                for a, v in gate.target.items():
                    tgt[a] = v
                d = tgt[:2] - p[:2]
                psi_des = np.arctan2(d[1], d[0]) if np.linalg.norm(d) > 1e-6 else psi
            psi_dot_cmd = float(np.clip(heading_gain * _wrap(psi_des - psi), -turn_rate_max, turn_rate_max))
            if not gate.is_plane and abs(psi_dot_cmd) > 1e-9:
                # a point inside the turning circle on the turn side cannot be reached by turning:
                # fly straight until it can
                radius = V / turn_rate_max
                side = np.sign(psi_dot_cmd)                     # +1: right turn (NED, z down)
                centre = p[:2] + side * radius * np.array([-np.sin(psi), np.cos(psi)])
                if np.linalg.norm(tgt[:2] - centre) < radius:
                    psi_dot_cmd = 0.0
            phi_cmd = np.arctan(V * psi_dot_cmd / G)
            phi += float(np.clip(phi_cmd - phi, -roll_rate_max * sim_dt, roll_rate_max * sim_dt))
            psi_dot = G * np.tan(phi) / V

            # flight path angle (positive = climb; NED z decreases when climbing)
            if 2 in gate.target:
                dz = p[2] - gate.target[2]            # > 0: target is above
                horiz = max(np.linalg.norm([gate.target.get(0, p[0]) - p[0],
                                            gate.target.get(1, p[1]) - p[1]]), V * 0.5)
                gamma = float(np.clip(np.arctan2(dz, horiz), -max_climb, max_climb))
            else:
                gamma = glide_gamma

            p_prev = p.copy()
            psi += psi_dot * sim_dt
            p = p + sim_dt * V * np.array([np.cos(gamma) * np.cos(psi),
                                           np.cos(gamma) * np.sin(psi),
                                           -np.sin(gamma)])
            t += sim_dt

            # gate reached?
            reached, frac = False, 1.0
            if gate.is_plane:
                a, c = gate.axes[0], gate.values[0]
                s0, s1 = p_prev[a] - c, p[a] - c
                crossing = s0 != 0 and s0 * s1 <= 0       # s0 == 0: just left the previous gate here
                if crossing and (gate.direction is None or np.sign(s1 - s0) == gate.direction):
                    reached, frac = True, s0 / (s0 - s1)
                elif gate.tolerance > 0 and abs(s1) <= gate.tolerance and gate.direction is None:
                    reached = True
            else:
                reached = gate.error(p) <= max(gate.tolerance, V * sim_dt)

            if reached:
                p = p_prev + frac * (p - p_prev)
                t = t - sim_dt + frac * sim_dt
            rec['t'].append(t)
            rec['p'].append(p.copy())
            rec['psi'].append(psi)
            rec['phi'].append(phi)
            rec['gamma'].append(gamma)
            if reached:
                break
            if t > max_phase_time:
                raise ValueError(f"kinematic guess did not reach gate {k} ({gate}) within {max_phase_time}s; "
                                 "the gate may lie inside the turning circle - try a larger bank_max")
        rec = {key: np.array(val) for key, val in rec.items()}
        rec['V'] = V
        out.phases.append(rec)
    return out


def guess_states(phase: dict, num_nodes: int, *, mass: float, reference_area: float,
                 cl_alpha: float = 5.0, alpha_max: float = np.deg2rad(12)) -> np.ndarray:
    """Resample a kinematic phase to num_nodes + 1 full 13-dim states (p, v, q_xyzw, omega)."""
    t = phase['t']
    ts = np.linspace(0.0, t[-1], num_nodes + 1)
    p = np.stack([np.interp(ts, t, phase['p'][:, i]) for i in range(3)], axis=1)
    psi = np.interp(ts, t, np.unwrap(phase['psi']))
    phi_all = np.interp(ts, t, phase['phi'])
    phi_dot = np.gradient(phi_all, ts) if num_nodes > 1 else np.zeros_like(ts)
    gamma = np.interp(ts, t, phase['gamma'])
    V = phase['V']

    qbar = 0.5 * 1.225 * V**2
    states = np.zeros((13, num_nodes + 1))
    for i in range(num_nodes + 1):
        phi = phi_all[i]                                       # coordinated-turn bank
        psi_dot = G * np.tan(phi) / V
        n = 1.0 / np.cos(phi)
        alpha = float(np.clip(n * mass * G / (qbar * reference_area * cl_alpha), 0.0, alpha_max))
        # wind axes (heading, flight path, bank about velocity), then pitch up by alpha
        rot = R.from_euler('ZYX', [psi[i], gamma[i], phi]) * R.from_euler('Y', alpha)
        v_ned = V * np.array([np.cos(gamma[i]) * np.cos(psi[i]),
                              np.cos(gamma[i]) * np.sin(psi[i]),
                              -np.sin(gamma[i])])
        omega_body = rot.inv().apply([0.0, 0.0, psi_dot]) + np.array([phi_dot[i], 0.0, 0.0])
        states[:3, i] = p[i]
        states[3:6, i] = v_ned
        states[6:10, i] = rot.as_quat()                         # scipy order x, y, z, w
        states[10:13, i] = omega_body
    return states


# --------------------------------------------------------------------------------------------
# Optimal control problem
# --------------------------------------------------------------------------------------------

# Plain IPOPT settings. The tuned aircraft.config.default_solver_options (quality-function mu
# oracle, custom MUMPS pivoting) made multi-gate problems take minutes per iteration.
GATE_SOLVER_OPTIONS = {
    'ipopt': {
        'max_iter': 3000,
        'tol': 1e-6,
        'print_level': 5,
        'mumps_pivot_order': 2,   # METIS ordering aborts in this environment's MUMPS (see config.py)
    },
    'print_time': 0,
    'expand': True,
}

DEFAULT_OPTS = {
    'solver_options': GATE_SOLVER_OPTIONS,
    'time': 'fixed',            # the base class time machinery is bypassed via node_dt
    'quaternion': '',
    # 'trapezoidal' (default) is A-stable, so dt is limited by accuracy only and the exact Hessian
    # stays small. 'explicit' (RK4 shooting) must keep each RK4 step inside the stability region
    # of the roll mode and differentiates through the whole RK4 chain, which costs ~10 MB/step.
    'integration': 'trapezoidal',
    'dt_target': None,          # interval length used to pick nodes per phase; default 0.75 * dt_max
    'dt_min': 1e-3,
    'dt_max': None,             # default: trapezoidal_dt_max, or substeps * rk4_step_max for RK4
    'trapezoidal_dt_max': 0.04,   # keeps local defects small given the fast pitch dynamics
    'rk4_step_max': 0.03,       # one RK4 step stays stable for the roll mode up to ~100 m/s
    'min_nodes': 10,
    'w_control_rate': 1e-2,
    'bank_max_guess': np.deg2rad(75),
    'glide_ratio_guess': 10.0,
    # Variable scaling: the optimiser sees x / scale, so positions (hundreds of m), velocities
    # (tens of m/s), quaternions and rates are all O(1). Dynamics defects are scaled the same way.
    'scaling': True,
    'state_scale': [100.0] * 3 + [50.0] * 3 + [1.0] * 4 + [np.pi] * 3,
    'surface_scale': 5.0,       # deg; aileron, elevator, rudder (other controls: 1)
    # IPOPT barrier start when warm-started. The default (0.1) pushes a good guess away from its
    # active bounds; a smaller value keeps more of it. None: leave the solver options alone.
    'warm_start_mu_init': 1e-3,
}


def _phase_slices(result: dict) -> list:
    """Node index ranges [start, end] of each phase in a GateTraversal.solution() result."""
    ends = [int(i) for i in result['gate_nodes']]
    return list(zip([0] + ends[:-1], ends))


def resample_phase(result: dict, k: int, num_nodes: int) -> tuple:
    """
    Resample phase k of a previous solution onto num_nodes uniform intervals.

    Returns (states (13, num_nodes + 1), controls (n_u, num_nodes)) on the normalised phase time,
    so a phase can be reused with a different node count.
    """
    a, b = _phase_slices(result)[k]
    t = np.asarray(result['times'][a:b + 1], dtype=float)
    tau = (t - t[0]) / (t[-1] - t[0])
    tau_new = np.linspace(0.0, 1.0, num_nodes + 1)
    X = np.asarray(result['state'])[:, a:b + 1]
    states = np.stack([np.interp(tau_new, tau, row) for row in X])
    q = states[6:10]
    states[6:10] = q / np.linalg.norm(q, axis=0, keepdims=True)
    U = np.asarray(result['control'])[:, a:b]          # zero-order hold on [tau_i, tau_i+1)
    controls = np.stack([np.interp(tau_new[:-1], tau[:-1], row) for row in U])
    return states, controls


class GateTraversal(AircraftControl):
    """
    Minimum-time flight through an ordered list of gates.

    Args:
        aircraft: Aircraft dynamics.
        gates: ordered gates; gate k is met at the last node of phase k.
        initial_state: 13-dim start state (p, v, q_xyzw, omega).
        nodes_per_phase: optional fixed node counts; otherwise ceil(T_guess / dt_target).
        opts: overrides for DEFAULT_OPTS and base-class options (solver_options, ...).
        warm_start: a previous solution() result. Its first min(K_prev, K) phases are reused as the
            guess (resampled to this problem's grid), e.g. from another aerodynamic model, a coarser
            grid, or fewer gates. Remaining phases are guessed kinematically from its final state.
        control_limits, alpha_limits, beta_limits, plotting: forwarded to AircraftControl.
    """

    def __init__(self, *, aircraft: Aircraft, gates: Sequence[Gate], initial_state: Sequence[float],
                 nodes_per_phase: Optional[Sequence[int]] = None, opts: Optional[dict] = None,
                 warm_start: Optional[dict] = None, **kwargs):
        if len(gates) == 0:
            raise ValueError("need at least one gate")
        opts = {**DEFAULT_OPTS, **(opts or {})}
        if opts['dt_max'] is None:
            if opts['integration'] == 'explicit':
                opts['dt_max'] = max(1, int(aircraft.physical_integration_substeps)) * opts['rk4_step_max']
            else:
                opts['dt_max'] = opts['trapezoidal_dt_max']
        if opts['dt_target'] is None:
            opts['dt_target'] = 0.75 * opts['dt_max']
        self.gates = list(gates)
        x0 = np.asarray(initial_state, dtype=float).ravel()
        if x0.shape[0] != 13:
            raise ValueError(f"initial_state must have 13 entries, got {x0.shape[0]}")

        self.warm_start = warm_start
        self.num_warm_phases = 0 if warm_start is None else min(len(warm_start['phase_durations']), len(gates))
        T_guess = np.zeros(0)
        x_kin = x0
        if self.num_warm_phases:
            T_guess = np.asarray(warm_start['phase_durations'], dtype=float)[:self.num_warm_phases]
            x_kin = np.asarray(warm_start['state'])[:, int(warm_start['gate_nodes'][self.num_warm_phases - 1])]
        self.kinematic = None
        if self.num_warm_phases < len(gates):
            self.kinematic = kinematic_guess(self.gates[self.num_warm_phases:], x_kin,
                                             bank_max=opts['bank_max_guess'],
                                             glide_ratio=opts['glide_ratio_guess'])
            T_guess = np.concatenate([T_guess, self.kinematic.durations])
        self.T_guess = T_guess

        if opts['scaling']:
            opts.setdefault('scale_state', list(opts['state_scale']))
            opts.setdefault('scale_control', [opts['surface_scale']] * 3 + [1.0] * (aircraft.num_controls - 3))
        if warm_start is not None and opts['warm_start_mu_init'] is not None:
            so = dict(opts['solver_options'])
            so['ipopt'] = {**so.get('ipopt', {}), 'mu_init': opts['warm_start_mu_init']}
            opts['solver_options'] = so
        if nodes_per_phase is None:
            nodes_per_phase = [max(opts['min_nodes'], int(np.ceil(T / opts['dt_target']))) for T in T_guess]
        if len(nodes_per_phase) != len(self.gates):
            raise ValueError("nodes_per_phase must have one entry per gate")
        self.phase_nodes = [int(n) for n in nodes_per_phase]
        self.phase_end = np.cumsum(self.phase_nodes)                  # node index at which gate k is met
        self._interval_phase = np.repeat(np.arange(len(self.gates)), self.phase_nodes)

        super().__init__(aircraft=aircraft, num_nodes=int(self.phase_end[-1]), opts=opts,
                         dt=opts['dt_target'], **kwargs)
        self.x0 = x0

        K = len(self.gates)
        T_scale = np.maximum(T_guess, 0.1) if opts['scaling'] else np.ones(K)
        self.T_scale = T_scale
        self.T_var = self.opti.variable(K)                  # decision variable: T = T_scale * T_var
        self.T = ca.DM(T_scale) * self.T_var
        self.phase_dt = [self.T[k] / self.phase_nodes[k] for k in range(K)]
        for k in range(K):
            N = self.phase_nodes[k]
            self.constraint(self.opti.bounded(N * opts['dt_min'], self.T[k], N * opts['dt_max']),
                            description=f"phase {k} duration bounds")
        T_init = np.clip(T_guess, [N * opts['dt_min'] for N in self.phase_nodes],
                         [N * opts['dt_max'] for N in self.phase_nodes])
        self.opti.set_initial(self.T, T_init)

    # --- time grid ------------------------------------------------------------------------
    def node_dt(self, node: ControlNode):
        return self.phase_dt[int(self._interval_phase[node.index])]

    # --- constraints ----------------------------------------------------------------------
    def control_constraint(self, node: ControlNode) -> None:
        super().control_constraint(node)
        # Thrust does not enter the force model; pin it so it is not a free, cost-less variable.
        self.constraint(node.control[3:6] == 0, description=f"thrust pinned at node {node.index}")

    def gate_constraint(self, node: ControlNode, gate: Gate, k: int) -> None:
        pos = node.state[gate.axes]
        diff = pos - ca.DM(gate.values)
        if gate.tolerance > 0:
            self.constraint(ca.sumsqr(diff) <= gate.tolerance**2, description=f"gate {k} (tolerance)")
        else:
            self.constraint(diff == 0, description=f"gate {k}")
        if gate.direction is not None:
            self.constraint(gate.direction * node.state[3 + gate.axes[0]] >= 0,
                            description=f"gate {k} crossing direction")

    def _setup_variables(self, nodes) -> None:
        super()._setup_variables(nodes)
        self.nodes = nodes
        dts = ca.vertcat(*[self.node_dt(nodes[i]) for i in range(self.num_nodes)])
        self.times = ca.cumsum(dts)
        self.time = ca.sum1(self.T)
        for k, gate in enumerate(self.gates):
            self.gate_constraint(nodes[int(self.phase_end[k])], gate, k)
        # the last node's control does not act on anything: tie it to its predecessor
        self.constraint(nodes[-1].control == nodes[-2].control, description="terminal control")

    # --- objective ------------------------------------------------------------------------
    def loss(self, nodes, time=None):
        du = self.control[:3, 1:] - self.control[:3, :-1]
        return ca.sum1(self.T) + self.opts['w_control_rate'] * ca.sumsqr(du / 10)

    # --- guess / results ------------------------------------------------------------------
    def initialise(self) -> np.ndarray:
        """Full (state + control) x (num_nodes + 1) guess from the kinematic path."""
        ac = self.aircraft
        cols, ucols = [], []
        for k in range(len(self.gates)):
            N = self.phase_nodes[k]
            if k < self.num_warm_phases:
                s, u = resample_phase(self.warm_start, k, N)
            else:
                phase = self.kinematic.phases[k - self.num_warm_phases]
                s = guess_states(phase, N, mass=ac.mass, reference_area=ac.S,
                                 alpha_max=min(np.deg2rad(12), 0.9 * np.deg2rad(self.alpha_limits[1])))
                u = np.zeros((self.control_dim, N))
            cols.append(s if k == 0 else s[:, 1:])
            ucols.append(u)
        states = np.concatenate(cols, axis=1)
        controls = np.concatenate(ucols, axis=1)
        states[:, 0] = self.x0                       # the initial node is pinned to this exactly
        for i in range(1, states.shape[1]):          # q and -q are the same attitude: keep q continuous
            if np.dot(states[6:10, i], states[6:10, i - 1]) < 0:
                states[6:10, i] *= -1
        guess = np.zeros((self.state_dim + self.control_dim, self.num_nodes + 1))
        guess[:self.state_dim] = states
        guess[self.state_dim:, :-1] = controls
        guess[self.state_dim:, -1] = controls[:, -1]
        return guess

    def solution(self, sol) -> dict:
        state = np.array(sol.value(self.state))
        T = np.atleast_1d(np.array(sol.value(self.T))).ravel()
        node_times = np.concatenate([[0.0], np.array(sol.value(self.times)).ravel()])
        gate_nodes = [int(i) for i in self.phase_end]
        return {
            'success': bool(getattr(self, 'success', False)),
            'total_time': float(T.sum()),
            'phase_durations': T,
            'gate_times': np.cumsum(T),
            'gate_errors': np.array([g.error(state[:3, i]) for g, i in zip(self.gates, gate_nodes)]),
            'gate_nodes': gate_nodes,
            'times': node_times,
            'state': state,
            'control': np.array(sol.value(self.control)),
        }

    def check_dynamics(self, result: dict, substeps: int = 50) -> dict:
        """
        Integrate every interval from its optimised start node with a fine RK4 (zero-order-hold
        control) and compare with the optimised end node. Large local defects mean the time grid
        is too coarse for the dynamics and the optimiser is exploiting discretisation error: lower
        dt_max. (An open-loop rollout of the whole trajectory is not a useful check here: the
        airframe is open-loop unstable, so any tiny error grows.)
        """
        f = self.aircraft.state_derivative
        state, control = result['state'], result['control']
        dts = np.diff(result['times'])
        defects = np.zeros((self.state_dim, len(dts)))
        for i, dt in enumerate(dts):
            x = np.array(state[:, i], dtype=float)
            u = control[:, i]
            h = dt / substeps
            for _ in range(substeps):
                k1 = np.array(f(x, u)).ravel()
                k2 = np.array(f(x + h / 2 * k1, u)).ravel()
                k3 = np.array(f(x + h / 2 * k2, u)).ravel()
                k4 = np.array(f(x + h * k3, u)).ravel()
                x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            defects[:, i] = x - state[:, i + 1]
        return {
            'defects': defects,
            'max_position_defect': float(np.max(np.linalg.norm(defects[0:3], axis=0))),
            'max_velocity_defect': float(np.max(np.linalg.norm(defects[3:6], axis=0))),
            'max_rate_defect': float(np.max(np.linalg.norm(defects[10:13], axis=0))),
            'worst_interval': int(np.argmax(np.linalg.norm(defects[3:6], axis=0))),
        }
