"""Objective and constraint calculations shared by Phase 1 solvers."""

from dataclasses import dataclass

import numpy as np

from .mec_environment import Destination
from .task_generator import Task

BITS_PER_MB = 8_000_000.0


@dataclass(frozen=True)
class TaskCost:
    """Cost details for one task on one destination."""

    execution_time_s: float
    transmission_time_s: float
    total_delay_s: float
    computation_energy_j: float
    transmission_energy_j: float
    total_energy_j: float
    objective_cost: float


@dataclass(frozen=True)
class AssignmentEvaluation:
    """Full evaluation of an assignment, including explicit violations."""

    assignment: tuple[int, ...]
    total_cost: float
    total_delay_s: float
    total_energy_j: float
    feasible: bool
    deadline_violations: tuple[int, ...]
    capacity_violations: tuple[int, ...]
    loads_cycles: tuple[int, ...]


def calculate_task_cost(task: Task, destination: Destination) -> TaskCost:
    """Calculate delay, energy, and weighted objective for one assignment."""
    data_bits = task.data_size_mb * BITS_PER_MB
    execution_time = task.required_cpu_cycles / destination.processing_speed_cycles_s
    transmission_time = 0.0 if destination.name == "mobile" else data_bits / destination.bandwidth_bits_s
    total_delay = execution_time + transmission_time + destination.network_latency_s
    computation_energy = (
        destination.computation_energy_coefficient_j_cycle * task.required_cpu_cycles
    )
    transmission_energy = (
        0.0
        if destination.name == "mobile"
        else destination.transmission_energy_coefficient_j_bit * data_bits
    )
    total_energy = computation_energy + transmission_energy
    objective = task.delay_weight * total_delay + task.energy_weight * total_energy
    return TaskCost(
        execution_time,
        transmission_time,
        total_delay,
        computation_energy,
        transmission_energy,
        total_energy,
        objective,
    )


def build_cost_matrix(tasks: list[Task], destinations: tuple[Destination, ...]) -> np.ndarray:
    """Return an ``(tasks, destinations)`` matrix of objective costs."""
    return np.array(
        [[calculate_task_cost(task, destination).objective_cost for destination in destinations] for task in tasks],
        dtype=float,
    )


def evaluate_assignment(
    tasks: list[Task],
    destinations: tuple[Destination, ...],
    assignment: tuple[int, ...] | list[int],
) -> AssignmentEvaluation:
    """Evaluate an assignment and report every violated constraint.

    Assignment values are destination indices. Invalid indices are rejected
    rather than silently converted into an apparently valid result.
    """
    assignment_tuple = tuple(int(value) for value in assignment)
    if len(assignment_tuple) != len(tasks):
        raise ValueError("assignment must contain one destination per task")
    if any(value < 0 or value >= len(destinations) for value in assignment_tuple):
        raise ValueError("assignment contains an invalid destination index")

    costs = [calculate_task_cost(task, destinations[destination]) for task, destination in zip(tasks, assignment_tuple)]
    loads = [0] * len(destinations)
    for task, destination in zip(tasks, assignment_tuple):
        loads[destination] += task.required_cpu_cycles
    deadline_violations = tuple(
        index for index, (task, cost) in enumerate(zip(tasks, costs)) if cost.total_delay_s > task.deadline_s
    )
    capacity_violations = tuple(
        index for index, (load, destination) in enumerate(zip(loads, destinations))
        if load > destination.capacity_cycles
    )
    return AssignmentEvaluation(
        assignment=assignment_tuple,
        total_cost=sum(cost.objective_cost for cost in costs),
        total_delay_s=sum(cost.total_delay_s for cost in costs),
        total_energy_j=sum(cost.total_energy_j for cost in costs),
        feasible=not deadline_violations and not capacity_violations,
        deadline_violations=deadline_violations,
        capacity_violations=capacity_violations,
        loads_cycles=tuple(loads),
    )

