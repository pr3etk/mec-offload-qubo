"""Run the Phase 1 classical MEC offloading demonstration."""

import argparse

from src.brute_force import solve_brute_force
from src.greedy_solver import solve_greedy
from src.mec_environment import default_destinations
from src.task_generator import generate_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 1 MEC offloading demo.")
    parser.add_argument("--tasks", type=int, default=4, help="Number of generated tasks.")
    parser.add_argument("--seed", type=int, default=42, help="NumPy random seed.")
    args = parser.parse_args()

    tasks = generate_tasks(args.tasks, seed=args.seed)
    destinations = default_destinations()

    print(f"Generated {len(tasks)} tasks with seed {args.seed}.")
    print("Destinations:", ", ".join(destination.name for destination in destinations))
    for task in tasks:
        print(
            f"  task {task.task_id}: {task.data_size_mb:.3f} MB, "
            f"{task.required_cpu_cycles:,} cycles, deadline {task.deadline_s:.3f} s"
        )

    try:
        exact = solve_brute_force(tasks, destinations)
        greedy = solve_greedy(tasks, destinations)
    except ValueError as error:
        raise SystemExit(f"No feasible solution: {error}") from error

    print("\nBrute-force optimum:")
    print(exact)
    print("\nGreedy solution:")
    print(greedy)


if __name__ == "__main__":
    main()
