from __future__ import annotations

import json
from dataclasses import dataclass
from multiprocessing import Pool, cpu_count
from pathlib import Path
from statistics import mean
from typing import Iterable, List, Optional, Tuple

import pygame

from .fitness import FitnessConfig, FitnessResult, evaluate_genome
from .genome import SoftBodyGenome
from .visualize import BestCrawlerViewer, FitnessPlotter, ViewerOverlay


@dataclass
class EvolutionConfig:
    population_size: int = 24
    generations: int = 25
    tournament_size: int = 3
    elite_count: int = 2
    mutation_rate: float = 0.25
    node_count_change_prob: float = 0.08
    radius_sigma: float = 6.0
    angle_sigma: float = 0.3
    friction_sigma: float = 0.2
    amplitude_sigma: float = 0.05
    phase_sigma: float = 0.35
    stiffness_sigma: float = 60.0
    damping_sigma: float = 0.9
    mutation_rate_decay: float = 0.995
    processes: int = 0  # 0 -> cpu_count, 1 -> sequential
    seed: Optional[int] = None
    enable_plot: bool = True
    enable_viewer: bool = True
    showcase_duration: float = 3.5
    output_dir: str = "data/genomes"


@dataclass
class Individual:
    genome: SoftBodyGenome
    result: FitnessResult

    @property
    def fitness(self) -> float:
        return self.result.fitness


def _evaluate_worker(args: Tuple[SoftBodyGenome, FitnessConfig]) -> FitnessResult:
    genome, cfg = args
    return evaluate_genome(genome, cfg)


class EvolutionRunner:
    def __init__(
        self,
        evo_cfg: EvolutionConfig | None = None,
        fitness_cfg: FitnessConfig | None = None,
    ) -> None:
        import random

        self.evo_cfg = evo_cfg or EvolutionConfig()
        self.fitness_cfg = fitness_cfg or FitnessConfig()
        self.rng = random.Random(self.evo_cfg.seed)
        self.plotter: Optional[FitnessPlotter] = None
        if self.evo_cfg.enable_plot:
            try:
                self.plotter = FitnessPlotter()
            except RuntimeError as exc:
                print(f"[evolution] Plotting disabled: {exc}")
                self.plotter = None
        self.viewer: Optional[BestCrawlerViewer] = None
        if self.evo_cfg.enable_viewer:
            try:
                self.viewer = BestCrawlerViewer(
                    self.fitness_cfg,
                    showcase_duration=self.evo_cfg.showcase_duration,
                )
            except pygame.error as exc:  # pragma: no cover - display issues
                print(f"[evolution] Viewer disabled: {exc}")
                self.viewer = None

        self.best_overall: Optional[Individual] = None
        self.history: List[Individual] = []

    def initialise_population(self) -> List[SoftBodyGenome]:
        return [SoftBodyGenome.random(self.rng) for _ in range(self.evo_cfg.population_size)]

    def evaluate_population(self, population: Iterable[SoftBodyGenome]) -> List[Individual]:
        population_list = list(population)
        tasks = [(genome.clone(), self.fitness_cfg) for genome in population_list]

        processes = self.evo_cfg.processes
        if processes == 1 or len(population_list) == 1:
            results = [_evaluate_worker(task) for task in tasks]
        else:
            worker_count = cpu_count() if processes <= 0 else processes
            with Pool(processes=worker_count) as pool:
                results = pool.map(_evaluate_worker, tasks)

        return [
            Individual(genome=genome.clone(), result=result)
            for genome, result in zip(population_list, results)
        ]

    def select_parent(self, evaluated: List[Individual]) -> SoftBodyGenome:
        tournament = self.rng.sample(
            evaluated,
            k=min(self.evo_cfg.tournament_size, len(evaluated)),
        )
        winner = max(tournament, key=lambda ind: ind.fitness)
        return winner.genome.clone()

    def produce_offspring(self, evaluated: List[Individual], mutation_rate: float) -> List[SoftBodyGenome]:
        evo = self.evo_cfg
        next_population: List[SoftBodyGenome] = []

        elites = sorted(evaluated, key=lambda ind: ind.fitness, reverse=True)[: evo.elite_count]
        next_population.extend(ind.genome.clone() for ind in elites)

        while len(next_population) < evo.population_size:
            parent_a = self.select_parent(evaluated)
            parent_b = self.select_parent(evaluated)
            child = SoftBodyGenome.crossover(parent_a, parent_b, self.rng)
            child.mutate(
                rng=self.rng,
                mutation_rate=mutation_rate,
                radius_sigma=evo.radius_sigma,
                angle_sigma=evo.angle_sigma,
                friction_sigma=evo.friction_sigma,
                amplitude_sigma=evo.amplitude_sigma,
                phase_sigma=evo.phase_sigma,
                stiffness_sigma=evo.stiffness_sigma,
                damping_sigma=evo.damping_sigma,
                node_count_change_prob=evo.node_count_change_prob,
            )
            next_population.append(child)

        return next_population[: evo.population_size]

    def save_genome(self, individual: Individual, generation: int) -> None:
        output_dir = Path(self.evo_cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        data = {
            "generation": generation,
            "fitness": individual.fitness,
            "displacement": individual.result.displacement,
            "energy_proxy": individual.result.energy_proxy,
            "genome": {
                "node_count": individual.genome.node_count,
                "radii": individual.genome.radii,
                "angles": individual.genome.angles,
                "frictions": individual.genome.frictions,
                "radial_springs": [
                    vars(gene) for gene in individual.genome.radial_springs
                ],
                "loop_springs": [
                    vars(gene) for gene in individual.genome.loop_springs
                ],
            },
        }
        file_path = output_dir / f"generation_{generation:03d}.json"
        with file_path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    def run(self) -> None:
        evo = self.evo_cfg
        population = self.initialise_population()
        mutation_rate = evo.mutation_rate

        for generation in range(evo.generations):
            if self.viewer and self.viewer.closed:
                print("[evolution] Viewer closed by user, stopping evolution loop.")
                break

            evaluated = self.evaluate_population(population)
            evaluated.sort(key=lambda ind: ind.fitness, reverse=True)

            best = evaluated[0]
            average_fitness = mean(ind.fitness for ind in evaluated)

            print(
                f"[generation {generation:03d}] "
                f"best={best.fitness:.3f} avg={average_fitness:.3f} "
                f"nodes={best.genome.node_count}"
            )

            if self.plotter:
                self.plotter.update(generation, best.fitness, average_fitness)

            if self.viewer:
                overlay = ViewerOverlay(
                    generation=generation,
                    fitness=best.fitness,
                    displacement=best.result.displacement,
                    energy_proxy=best.result.energy_proxy,
                )
                self.viewer.update_best(best.genome, overlay)
                if self.viewer.closed:
                    break

            if self.best_overall is None or best.fitness > self.best_overall.fitness:
                self.best_overall = best
                self.save_genome(best, generation)

            population = self.produce_offspring(evaluated, mutation_rate)
            mutation_rate *= evo.mutation_rate_decay

        if self.viewer:
            self.viewer.close()
        if self.plotter:
            self.plotter.close()
