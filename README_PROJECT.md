# QUBO and QAOA for Edge-Computing Task Offloading

## A Qiskit Aer proof of concept with reinforcement-learning baselines

This project studies a small, reproducible mobile edge computing (MEC)
offloading problem. Each computational task is assigned to exactly one of:

1. the mobile device;
2. an edge server; or
3. a cloud server.

The assignment minimizes a weighted combination of execution delay and energy
while respecting task deadlines and destination capacity limits.

The planned comparison contains:

- an exact brute-force solver for small instances;
- a greedy heuristic;
- simulated annealing;
- QAOA executed with Qiskit Aer;
- a PPO reinforcement-learning agent implemented with Gymnasium and
  Stable-Baselines3.

The project is intentionally a proof of concept. It is designed to make the
optimization formulation and the comparison methodology understandable and
reproducible, not to claim quantum advantage or model a production MEC
deployment.

> **Current status:** Phase 1 is implemented and tested. Task generation,
> destination configuration, cost evaluation, brute force, greedy solving, and
> a command-line demo are available. QUBO, simulated annealing, QAOA, PPO,
> experiments, and plots are planned for later phases.

## Research question

Can a small MEC task-offloading problem be represented as a validated QUBO and
solved with QAOA on a classical quantum simulator, while giving an honest
comparison against exact search, classical heuristics, and a PPO agent?

The evaluation must report both solution quality and practical limitations:

- objective cost;
- total delay;
- total energy;
- deadline and capacity violations;
- feasibility rate;
- runtime;
- optimality gap when an exact solution is available;
- QAOA circuit evaluations and simulator cost;
- PPO training time separately from evaluation time.

## Problem statement

For `n` tasks and three destinations, define:

```text
x[i,j] = 1 if task i is assigned to destination j
         0 otherwise
```

There are `3n` binary decision variables. Every task must be assigned to
exactly one destination. The destination load is the sum of CPU-cycle
requirements of the tasks assigned to it.

The initial study uses small instances, including 2, 4, 6, and 8 tasks for
exact validation. Brute force checks `3^n` assignments, so its purpose is
validation rather than scalability.

## Why MEC offloading matters

Mobile devices have limited processing and battery resources. Moving work to
an edge server can reduce computation time and network latency compared with a
remote cloud, but transmission itself costs time and energy. The best
decision therefore depends on task size, CPU demand, deadline, network
conditions, energy coefficients, and available capacity.

This problem is a useful teaching example because it connects a familiar
networking problem to combinatorial optimization, QUBO/Ising modeling,
variational quantum algorithms, and reinforcement learning.

## System architecture

```text
Task generator
      |
      v
MEC destinations and configuration
      |
      v
Shared cost and constraint model
      |
      +--> brute force exact baseline
      +--> greedy baseline
      +--> simulated annealing
      +--> QUBO -> Ising -> QAOA/Aer
      +--> Gymnasium environment -> PPO
      |
      v
Common evaluation, CSV results, plots, and summary
```

The cost model must be shared by every solver. This prevents a solver from
appearing better merely because it uses different units or constraint rules.

## Repository structure

The current and planned structure is:

```text
mec-offload-qubo/
├── data/
│   └── results/
├── src/
│   ├── __init__.py
│   ├── task_generator.py
│   ├── mec_environment.py
│   ├── cost_model.py
│   ├── qubo_builder.py              # planned
│   ├── brute_force.py
│   ├── greedy_solver.py
│   ├── simulated_annealing.py       # planned
│   ├── qaoa_solver.py               # planned
│   ├── rl_environment.py            # planned
│   ├── ppo_solver.py                # planned
│   ├── evaluation.py                # planned
│   └── visualization.py             # planned
├── tests/
│   ├── test_task_generator.py
│   ├── test_cost_model.py
│   ├── test_qubo.py                 # planned
│   └── test_solvers.py
├── main.py
├── requirements.txt
├── README.md
└── README_PROJECT.md
```

## Mathematical model

### Task data

Each generated task contains:

- `task_id`;
- input `data_size_mb`;
- `required_cpu_cycles`;
- `deadline_s`;
- `energy_weight`;
- `delay_weight`.

NumPy is used for seeded generation. The seed is recorded so that the same
instance can be regenerated.

### Destinations

Each destination has configurable:

- processing speed in CPU cycles per second;
- bandwidth in bits per second;
- network latency in seconds;
- computation energy coefficient in joules per CPU cycle;
- transmission energy coefficient in joules per bit;
- maximum aggregate CPU-cycle capacity.

The default model uses no transmission time, latency, or transmission energy
for mobile execution. Edge has lower latency than cloud, while cloud has the
highest processing speed in the illustrative configuration.

### Delay

Data size is converted using:

```text
data_bits = data_size_mb * 8,000,000
```

For task `i` and destination `j`:

```text
execution_time[i,j]    = required_cpu_cycles[i] / processing_speed[j]
transmission_time[i,j] = data_bits[i] / bandwidth[j]
total_delay[i,j]       = execution_time[i,j]
                         + transmission_time[i,j]
                         + network_latency[j]
```

For mobile, transmission time and network latency are zero.

### Energy

The simplified energy model is:

```text
computation_energy[i,j] = computation_coefficient[j]
                           * required_cpu_cycles[i]
transmission_energy[i,j] = transmission_coefficient[j] * data_bits[i]
total_energy[i,j]        = computation_energy[i,j]
                           + transmission_energy[i,j]
```

Transmission energy is zero for mobile execution.

This is a configurable educational model, not a complete physical model of
CPU voltage/frequency scaling, radio power, queueing, cooling, or cloud
billing.

### Weighted objective

For each assignment:

```text
cost[i,j] = delay_weight[i] * total_delay[i,j]
            + energy_weight[i] * total_energy[i,j]
```

The implementation keeps delay in seconds and energy in joules and exposes the
weights explicitly. Future experiments should document any normalization or
scaling used to prevent one quantity from dominating because of units.

### Constraints

Exactly one destination:

```text
sum(j, x[i,j]) = 1  for every task i
```

Capacity:

```text
load[j] = sum(i, required_cpu_cycles[i] * x[i,j])
load[j] <= capacity[j]
```

Deadline:

```text
total_delay[i, assigned_destination] <= deadline[i]
```

In the classical Phase 1 solvers, these are hard constraints. In the QUBO,
constraints become penalty terms, so penalty weights must be tested rather
than assumed to be correct.

## QUBO formulation

The QUBO will minimize an unconstrained binary quadratic objective:

```text
Q(x) = sum(i,j, cost[i,j] * x[i,j])
       + A * sum(i, (sum(j, x[i,j]) - 1)^2)
       + capacity penalties
       + deadline penalties
```

The exactly-one term is a standard equality penalty. Capacity is an upper
bound, not an equality: an incorrect equality penalty could force a
destination to be full and change the original problem. The implementation
must therefore document and test the chosen upper-bound encoding.

Deadline penalties can be added to assignments whose precomputed delay exceeds
the task deadline. A decoded QAOA bit string is always reevaluated with the
original MEC model. Infeasible samples are reported, not silently discarded
from the feasibility statistics.

Qiskit Optimization will represent the binary quadratic program and convert it
to a QUBO, which is then mapped to an Ising operator for QAOA. Tests will check
that QUBO energy and the original objective agree on feasible assignments,
apart from any documented constant offset.

## QAOA plan

The planned QAOA implementation uses:

- Qiskit Optimization;
- `qiskit-algorithms`;
- Qiskit Aer;
- an Aer simulator backend;
- a classical optimizer such as COBYLA;
- QAOA depths `p = 1`, `p = 2`, and `p = 3`;
- 4,096 shots for final demonstrations and fewer shots during development.

Conceptually:

- one qubit represents one binary QUBO variable;
- the cost Hamiltonian encodes the QUBO;
- the mixer explores binary assignments;
- depth `p` controls the number of alternating cost and mixer layers;
- measurement shots produce sampled bit strings;
- samples are decoded into task assignments and evaluated by the original
  objective.

If CVaR is used, the exact supported API and alpha/configuration will be
recorded. The project will not claim to use CVaR unless it is actually enabled
in the code. QAOA simulator runtime will be reported separately from the
runtime of real quantum hardware, which is not used here.

## Classical and RL baselines

### Brute force

Enumerates every `3^n` assignment, evaluates delay, energy, deadlines, and
capacities, and returns the lowest-cost feasible result. This is the exact
reference for small instances.

### Greedy

Processes tasks in order, chooses the lowest-cost currently feasible
destination, and updates remaining capacity. It is fast and interpretable but
can make an early local choice that prevents the global optimum.

### Simulated annealing

The planned solver starts from an assignment, changes one task destination at
a time, accepts improvements, occasionally accepts worse solutions according
to temperature, cools the temperature, and returns the best feasible solution
found. It will use the same objective and constraints as every other solver.

### PPO

The planned Gymnasium environment will expose:

- current task index;
- remaining mobile, edge, and cloud capacities;
- relevant current-task data.

The action space is `Discrete(3)`:

```text
0 = mobile
1 = edge
2 = cloud
```

Feasible assignments receive negative normalized cost, while deadline and
capacity violations receive explicit penalties. Completing a feasible
allocation receives a completion reward. Stable-Baselines3 PPO will be trained
on generated instances and evaluated on the same held-out instances used by
the other methods.

Training time must not be mixed with PPO evaluation time.

## Experimental design

The final experiment should:

1. use fixed, recorded random seeds;
2. generate at least 30 instances per selected size;
3. use identical tasks and configuration for every solver;
4. run exact brute force where the instance is small enough;
5. sweep selected penalty weights;
6. compare QAOA depths 1, 2, and 3;
7. report infeasible QAOA samples instead of hiding them;
8. evaluate PPO on unseen instances;
9. save raw results and a human-readable summary.

The optimality gap is:

```text
optimality_gap_percent =
    ((algorithm_cost - optimal_cost) / optimal_cost) * 100
```

Zero optimal costs must be handled safely.

Required output files are planned under `data/results/`:

- `results.csv`;
- `experiment_summary.txt`;
- average objective-cost plot;
- average delay plot;
- energy plot;
- feasibility-rate plot;
- runtime plot;
- QAOA depth plot;
- penalty-weight sensitivity plot;
- optimality-gap plot.

Every figure must be regenerable from one documented command, and the results
table must match the logged experiment configuration.

## Current Phase 1 usage

Install the currently required dependencies:

```powershell
cd "C:\Users\preet\OneDrive\Desktop\quantum_QAOA"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the current demonstration:

```powershell
python main.py --tasks 4 --seed 42
```

Run tests:

```powershell
python -m pytest -q
```

At present, results are printed to the terminal. CSV output, visualizations,
QAOA, simulated annealing, and PPO will be added in later phases.

## Development roadmap

### Phase 1: classical foundation — complete

- project setup;
- seeded task generator;
- MEC destination model;
- cost and constraint evaluation;
- brute-force solver;
- greedy solver;
- initial tests and command-line demo.

### Phase 2: QUBO — next

- build the binary formulation;
- convert with Qiskit Optimization;
- validate penalty behavior against brute force;
- test assignment decoding and QUBO energy.

### Phase 3: simulated annealing

- implement and test the classical stochastic baseline;
- report iterations and runtime.

### Phase 4: QAOA

- integrate Aer and QAOA;
- add depth and shot configuration;
- decode and evaluate samples;
- report feasibility rate and best feasible sample.

### Phase 5: PPO

- implement the Gymnasium API;
- train PPO with manageable timesteps;
- evaluate on held-out instances.

### Phase 6: evaluation and visualization

- run repeated experiments;
- calculate metrics and optimality gaps;
- save CSV, summary, and plots.

### Phase 7: publication preparation

- finalize documentation;
- prepare a 4--6 page report;
- prepare 8--10 presentation slides;
- include negative results, limitations, and reproducibility instructions.

## Research basis and papers

This project is not copied from one paper. It combines four foundational
references: MEC motivation from [R57], QUBO/Ising modeling from [R55] and
[R56], and the optional CVaR variational objective from [R54]. The current
Phase 1 code uses the MEC and QUBO concepts from these references but does not
yet implement the QUBO or QAOA phases.

### Foundational references

- **[R55] A. Lucas (2014), “Ising formulations of many NP problems,”
  Frontiers in Physics.**  
  DOI: <https://doi.org/10.3389/fphy.2014.00005>  
  Used for the general binary-to-Ising/QUBO formulation concept and penalty
  encoding of constraints.

- **[R54] G. Barkoutsos et al. (2020), “Improving Variational Quantum
  Optimization using CVaR,” Quantum.**  
  DOI: <https://doi.org/10.22331/q-2020-04-20-256>  
  Used as the planned reference if CVaR is enabled for QAOA optimization.

- **[R56] F. Glover et al. (2019), “Quantum Bridge Analytics I: a tutorial on
  formulating and using QUBO models,” 4OR.**  
  DOI: <https://doi.org/10.1007/s10288-019-00424-y>  
  Used for practical QUBO modeling and penalty-weight reasoning.

- **[R57] W. Mao et al. (2017), “A Survey on Mobile Edge Computing: The
  Communication Perspective,” IEEE Communications Surveys & Tutorials.**  
  DOI: <https://doi.org/10.1109/comst.2017.2745201>  
  Used for the MEC communication perspective and the motivation for balancing
  local, edge, and cloud execution.

### Recent preprints to review

These are recent arXiv preprints, not peer-reviewed evidence. They are reading
material and related-work context, not claims that this project reproduces
their results:

- **QAROO: AI-Driven Online Task Offloading for Energy-Efficient and
  Sustainable MEC Networks (2026).**  
  <https://arxiv.org/abs/2604.25740>

- **Quantum-Assisted Online Task Offloading and Resource Allocation in
  MEC-Enabled Satellite-Aerial-Terrestrial Integrated Networks (2023).**  
  <https://arxiv.org/abs/2312.15808>

- **Hybrid Reinforcement Learning-based Sustainable Multi-User Computation
  Offloading for Mobile Edge-Quantum Computing (2025).**  
  <https://arxiv.org/abs/2504.08134>

The literature gap for this project is deliberately narrow: a small,
fully-reproducible open implementation with exact solutions for validation,
QAOA on Aer, greedy and simulated-annealing baselines, a PPO baseline, and
honest reporting of infeasibility and simulator overhead.

## Software references

- Qiskit Optimization:
  <https://github.com/qiskit-community/qiskit-optimization>
- qiskit-algorithms:
  <https://github.com/qiskit-community/qiskit-algorithms>
- Qiskit Aer:
  <https://github.com/Qiskit/qiskit-aer>
- Stable-Baselines3:
  <https://github.com/DLR-RM/stable-baselines3>
- Gymnasium:
  <https://github.com/Farama-Foundation/Gymnasium>

Package versions must be checked together before adding the Qiskit and RL
dependencies. Deprecated APIs should not be used, and the selected versions
will be recorded in `requirements.txt`.

## Expected research outputs

### GitHub

Repository target: `mec-offload-qubo`

The completed repository should contain the instance generator, QUBO builder,
all solvers, tests, experiment runner, plots, and instructions to reproduce
the results.

### Paper

Working title:

> **A reproducible QUBO/QAOA study of small task-offloading instances against
> classical and RL solvers**

Potential venues to investigate include IEEE Access, Future Generation
Computer Systems, Journal of Supercomputing, IEEE Internet of Things Journal
(stretch target), and Computer Networks. Venue indexing and ranking must be
checked before submission.

### Definition of done

1. Every figure regenerates from one command.
2. The results table matches the experiment log.
3. At least six relevant papers are cited and the gap is supported with
   evidence.
4. A 4--6 page report and 8--10 slides are ready.
5. Limits, failures, and negative results are explicitly stated.

## Risks and limitations

- Penalty tuning may dominate QUBO and QAOA results; sensitivity must be
  reported.
- QAOA on Aer is classical simulation and can become expensive as the number
  of variables grows.
- An 8-task experiment cannot establish scalability or real-network
  performance.
- The energy and capacity models are simplified.
- PPO results depend on training budget, seeds, reward shaping, and
  generalization to unseen instances.
- Greedy and simulated annealing are not guaranteed to find the global
  optimum.
- QAOA may return infeasible bit strings.
- Simulator runtime is not hardware runtime.
- The study does not claim quantum advantage.

## AI-tool disclosure

AI tools may assist with coding, literature search, and editing. Every
generated or modified line must be reviewed by the student, tested, and
understood before inclusion. The final report should disclose AI assistance,
retain relevant logs where required, and explain the implementation during the
viva.

## Core limitation statement

> This project is a small-scale simulation and proof of concept. QAOA is
> evaluated using a classical quantum circuit simulator, and results do not
> establish quantum advantage or real-world MEC deployment performance.

