import pytest

from src.brute_force import solve_brute_force
from src.cost_model import calculate_task_cost
from src.greedy_solver import solve_greedy
from src.mec_environment import Destination
from src.task_generator import Task


def test_brute_force_finds_known_optimum():
    tasks = [Task(0, 0.0, 1, 10.0), Task(1, 0.0, 1, 10.0)]
    destinations = (
        Destination("mobile", 1, float("inf"), 0, 2.0, 0, 10),
        Destination("edge", 2, float("inf"), 0, 1.0, 0, 10),
    )

    result = solve_brute_force(tasks, destinations)

    assert result.feasible
    assert result.assignment == (1, 1)


def test_greedy_returns_a_feasible_assignment():
    tasks = [
        Task(0, 1.0, 1_000_000_000, 5.0),
        Task(1, 1.0, 1_000_000_000, 5.0),
    ]
    destinations = (
        Destination("mobile", 1e9, float("inf"), 0, 1e-10, 0, 1_000_000_000),
        Destination("edge", 2e9, 8e7, 0.01, 1e-10, 1e-10, 3_000_000_000),
    )

    result = solve_greedy(tasks, destinations)

    assert result.feasible
    assert len(result.assignment) == len(tasks)


def test_solvers_report_infeasibility():
    tasks = [Task(0, 0.0, 10, 1.0)]
    destinations = (Destination("mobile", 1, float("inf"), 0, 0, 0, 1),)

    with pytest.raises(ValueError, match="no feasible assignment"):
        solve_brute_force(tasks, destinations)
    with pytest.raises(ValueError, match="no feasible destination"):
        solve_greedy(tasks, destinations)

