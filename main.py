# noqa: D100 - CLI entry point

from __future__ import annotations

import argparse
from simulation.crawler import run_simulation
from simulation.evolution import EvolutionConfig, EvolutionRunner
from simulation.fitness import FitnessConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Softcrawler evolutionary optimizer")
    parser.add_argument(
        "--mode",
        choices=("evolve", "demo"),
        default="evolve",
        help="Run the evolutionary loop or show a single random crawler demo.",
    )
    parser.add_argument("--generations", type=int, help="Override number of generations.")
    parser.add_argument("--population", type=int, help="Override population size.")
    parser.add_argument("--processes", type=int, default=0, help="Worker processes for evaluation (0 => auto).")
    parser.add_argument("--no-plot", action="store_true", help="Disable matplotlib progress plot.")
    parser.add_argument("--no-viewer", action="store_true", help="Disable best-agent pygame viewer.")
    parser.add_argument("--seed", type=int, help="Random seed for reproducibility.")
    parser.add_argument("--duration", type=float, help="Override evaluation duration (seconds).")
    parser.add_argument("--dt", type=float, help="Override simulation timestep in seconds.")
    parser.add_argument(
        "--showcase",
        type=float,
        help="Seconds to showcase the best genome each generation.",
    )
    return parser.parse_args()


def build_configs(args: argparse.Namespace) -> tuple[EvolutionConfig, FitnessConfig]:
    evo_cfg = EvolutionConfig()
    fit_cfg = FitnessConfig()

    if args.generations is not None:
        evo_cfg.generations = args.generations
    if args.population is not None:
        evo_cfg.population_size = args.population
    if args.processes is not None:
        evo_cfg.processes = args.processes
    if args.seed is not None:
        evo_cfg.seed = args.seed
    if args.no_plot:
        evo_cfg.enable_plot = False
    if args.no_viewer:
        evo_cfg.enable_viewer = False
    if args.showcase is not None:
        evo_cfg.showcase_duration = args.showcase

    if args.duration is not None:
        fit_cfg.duration = args.duration
    if args.dt is not None:
        fit_cfg.dt = args.dt

    return evo_cfg, fit_cfg


def main() -> None:
    args = parse_args()

    if args.mode == "demo":
        run_simulation()
        return

    evo_cfg, fit_cfg = build_configs(args)
    runner = EvolutionRunner(evo_cfg=evo_cfg, fitness_cfg=fit_cfg)
    runner.run()


if __name__ == "__main__":
    main()
