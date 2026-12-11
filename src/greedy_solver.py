"""Greedy baseline for task offloading."""

from .cost_model import AssignmentEvaluation, calculate_task_cost, evaluate_assignment
from .mec_environment import Destination
from .task_generator import Task


def solve_greedy(
    tasks: list[Task], destinations: tuple[Destination, ...]
) -> AssignmentEvaluation:
    """Assign each task to its cheapest currently feasible destination.

    This is intentionally local: unlike brute force, it does not reconsider
    an earlier choice and therefore is not guaranteed to be globally optimal.
    """
    loads = [0] * len(destinations)
    assignment: list[int] = []
    for task in tasks:
        candidates: list[tuple[float, int]] = []
        for destination_index, destination in enumerate(destinations):
            task_cost = calculate_task_cost(task, destination)
            if (
                loads[destination_index] + task.required_cpu_cycles <= destination.capacity_cycles
                and task_cost.total_delay_s <= task.deadline_s
            ):
                candidates.append((task_cost.objective_cost, destination_index))
        if not candidates:
            raise ValueError(f"task {task.task_id} has no feasible destination")
        _, selected_destination = min(candidates)
        assignment.append(selected_destination)
        loads[selected_destination] += task.required_cpu_cycles
    return evaluate_assignment(tasks, destinations, assignment)

