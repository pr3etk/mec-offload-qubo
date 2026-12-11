import pytest

from src.cost_model import BITS_PER_MB, calculate_task_cost, evaluate_assignment
from src.mec_environment import Destination
from src.task_generator import Task


def test_mobile_has_no_transmission_delay_or_energy():
    task = Task(0, 2.0, 1_000_000_000, 2.0)
    mobile = Destination("mobile", 1e9, float("inf"), 0.0, 1e-10, 0.0, 2e9)

    cost = calculate_task_cost(task, mobile)

    assert cost.execution_time_s == pytest.approx(1.0)
    assert cost.transmission_time_s == 0.0
    assert cost.transmission_energy_j == 0.0


def test_edge_cost_uses_bits_and_network_terms():
    task = Task(0, 2.0, 1_000_000_000, 2.0)
    edge = Destination("edge", 1e9, 8e6, 0.25, 1e-10, 1e-9, 2e9)

    cost = calculate_task_cost(task, edge)

    assert cost.transmission_time_s == pytest.approx(2 * BITS_PER_MB / 8e6)
    assert cost.total_delay_s == pytest.approx(1.0 + 2.0 + 0.25)


def test_assignment_reports_deadline_and_capacity_violations():
    tasks = [Task(0, 1.0, 3, 0.5), Task(1, 1.0, 3, 10.0)]
    destinations = (Destination("mobile", 1, float("inf"), 0, 0, 0, 4),)

    result = evaluate_assignment(tasks, destinations, (0, 0))

    assert not result.feasible
    assert result.deadline_violations == (0,)
    assert result.capacity_violations == (0,)

