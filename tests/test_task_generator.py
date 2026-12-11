from src.task_generator import generate_tasks


def test_generation_is_reproducible_and_has_requested_size():
    first = generate_tasks(4, seed=7)
    second = generate_tasks(4, seed=7)

    assert first == second
    assert len(first) == 4
    assert all(task.required_cpu_cycles > 0 for task in first)

