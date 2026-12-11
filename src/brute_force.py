"""Exact enumeration solver for small task sets."""

from itertools import product

from .cost_model import AssignmentEvaluation, evaluate_assignment
from .mec_environment import Destination
from .task_generator import Task


def solve_brute_force(
    tasks: list[Task], destinations: tuple[Destination, ...]
) -> AssignmentEvaluation:
    """Return the lowest-cost feasible assignment among all ``d ** n`` choices."""
    best: AssignmentEvaluation | None = None
    for assignment in product(range(len(destinations)), repeat=len(tasks)):
        result = evaluate_assignment(tasks, destinations, assignment)
        if result.feasible and (best is None or result.total_cost < best.total_cost):
            best = result
    if best is None:
        raise ValueError("no feasible assignment exists")
    return best

