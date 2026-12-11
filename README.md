# MEC Offloading: QUBO and QAOA Proof of Concept

This repository is being built in phases. **Phase 1** provides a tested
classical foundation for a mobile-edge-computing (MEC) task-offloading
simulation:

- reproducible random task generation;
- configurable mobile, edge, and cloud destinations;
- a shared delay/energy objective and explicit constraint checks;
- exact brute-force enumeration for small instances;
- a greedy baseline.

QUBO/QAOA, simulated annealing, PPO, experiment reporting, and plots are
intentionally reserved for later phases.

For the complete project specification, research basis, mathematical
assumptions, methodology, roadmap, and references, see
[README_PROJECT.md](README_PROJECT.md).

## Architecture

`task_generator.py` creates immutable `Task` records. `mec_environment.py`
defines destination parameters. `cost_model.py` is the single source of truth
for delay, energy, objective cost, deadline checks, and capacity checks.
`brute_force.py` and `greedy_solver.py` consume that same model, so their
results are directly comparable.

## Mathematical assumptions

For task `i` and destination `j`, data size is converted from MB to bits:
`bits = MB * 8,000,000`.

```
execution_time = required_cpu_cycles / processing_speed
transmission_time = bits / bandwidth
total_delay = execution_time + transmission_time + network_latency
computation_energy = computation_coefficient * required_cpu_cycles
transmission_energy = transmission_coefficient * bits
total_energy = computation_energy + transmission_energy
cost = delay_weight * total_delay + energy_weight * total_energy
```

Mobile execution has zero transmission time, latency, and transmission energy.
The energy model is deliberately simplified; it is not a physical battery or
network-power model. Destination capacity is modeled as an upper bound on the
sum of assigned CPU cycles for one experiment. A task is feasible only when its
delay meets its deadline and every destination load is within capacity. These
are hard constraints in Phase 1: infeasible assignments are reported and are
not returned as solver solutions.

The brute-force solver checks all `number_of_destinations ** number_of_tasks`
assignments and is therefore an exact baseline only for small task counts.
The greedy solver chooses the cheapest feasible destination for each task in
order; it is fast but not guaranteed to find the global optimum.

## Setup and Phase 1 run

Use Python 3.11 or a compatible recent Python 3 version:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy pytest
python -m pytest -q
```

The Phase 1 modules can be used from a Python shell:

```python
from src.brute_force import solve_brute_force
from src.greedy_solver import solve_greedy
from src.mec_environment import default_destinations
from src.task_generator import generate_tasks

tasks = generate_tasks(4, seed=42)
destinations = default_destinations()
print(solve_brute_force(tasks, destinations))
print(solve_greedy(tasks, destinations))
```

Or run the Phase 1 command-line demonstration:

```powershell
python main.py --tasks 4 --seed 42
```

## Limitations

This project is a small-scale simulation and proof of concept. Later QAOA
experiments will use a classical quantum circuit simulator and will not
establish quantum advantage or real-world MEC deployment performance.
