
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

A previous result can seed a new solve: `GateTraversal(..., warm_start=result)` reuses its phases
(resampled to the new grid) and guesses any extra gates kinematically from where it ended. Use it
to switch aerodynamic model, refine the grid, or add gates. State, control and phase-duration
variables are scaled to O(1) by default (`opts={'scaling': False}` turns this off).

Example script: `python main/control/planes.py --laps 1`. Options:

- `--from-config`: use the waypoints in `data/glider/problem_definition.json` as gates.
- `--altitude`: override the start height.
- `--model {default,linear,poly,nn}`: choose the aerodynamic model. With `poly`, α and β are
  limited to the ±10° training range.
- `--warm-start-model default`: solve with that model first, then warm-start the `--model` solve.
- `--incremental 2`: solve the first lap first, then add the following laps.
- `--plot`: plot the trajectory.



