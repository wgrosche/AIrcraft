
# AIrcraft

Model Predictive control for fixed wing drones.

Documentation on the models, development process and approaches can be found at [aircraft documentation](/public-docs/aircraft-documentation.pdf)

## Install

install with `pip install -e .`

## Minimum-time gate traversal

`aircraft.control.phases.GateTraversal` flies through an ordered list of gates (planes such as
`x = 150`, or points with a tolerance) in minimum total time. Each gate ends one phase with its own
free duration; the objective is the sum of the phase durations.

```python
from aircraft.control.phases import Gate, GateTraversal

gates = [Gate.plane('x', 150, direction=+1), Gate.plane('x', 0, direction=-1)]
problem = GateTraversal(aircraft=aircraft, gates=gates, initial_state=x0, plotting=False)
problem.setup(problem.initialise())
result = problem.solution(problem.solve())
print(result['total_time'], result['gate_times'])
print(problem.check_dynamics(result))    # local integration defects per interval
```

Example script: `python main/control/planes.py --laps 1` (`--from-config` uses the waypoints in
`data/glider/problem_definition.json`, `--altitude` overrides the start height).



