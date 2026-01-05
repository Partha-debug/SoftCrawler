from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import pymunk

from .actuation import update_spring_actuation
from .config import GRAVITY, SIM_HEIGHT, SIM_WIDTH
from .genome import SoftBodyGenome
from .softbody import create_softbody


@dataclass
class FitnessConfig:
    duration: float = 6.0  # seconds
    dt: float = 1.0 / 180.0
    floor_friction: float = 2.5
    wall_thickness: float = 10.0
    dampening_steps: int = 15  # frames before actuation kicks in


@dataclass
class FitnessResult:
    fitness: float
    displacement: float
    energy_proxy: float
    path: List[Tuple[float, float]]


def build_space(cfg: FitnessConfig) -> Tuple[pymunk.Space, List[pymunk.Segment]]:
    space = pymunk.Space()
    space.gravity = GRAVITY

    floor_y = cfg.wall_thickness
    ceiling_y = SIM_HEIGHT - cfg.wall_thickness
    left_x = cfg.wall_thickness
    right_x = SIM_WIDTH - cfg.wall_thickness

    walls = [
        pymunk.Segment(space.static_body, (0, floor_y), (SIM_WIDTH, floor_y), cfg.wall_thickness),
        pymunk.Segment(
            space.static_body,
            (0, ceiling_y),
            (SIM_WIDTH, ceiling_y),
            cfg.wall_thickness,
        ),
        pymunk.Segment(space.static_body, (left_x, 0), (left_x, SIM_HEIGHT), cfg.wall_thickness),
        pymunk.Segment(
            space.static_body,
            (right_x, 0),
            (right_x, SIM_HEIGHT),
            cfg.wall_thickness,
        ),
    ]

    for wall in walls:
        wall.friction = cfg.floor_friction
        wall.elasticity = 0.2
        space.add(wall)

    return space, walls


def _center_of_mass(bodies: Iterable[pymunk.Body]) -> Tuple[float, float]:
    total_mass = 0.0
    x_sum = 0.0
    y_sum = 0.0
    for body in bodies:
        mass = body.mass or 1.0
        total_mass += mass
        x_sum += body.position.x * mass
        y_sum += body.position.y * mass
    if total_mass == 0:
        return 0.0, 0.0
    return x_sum / total_mass, y_sum / total_mass


def evaluate_genome(
    genome: SoftBodyGenome,
    cfg: FitnessConfig | None = None,
) -> FitnessResult:
    cfg = cfg or FitnessConfig()

    space, _walls = build_space(cfg)
    nodes, springs = create_softbody(space, genome)

    initial_com = _center_of_mass(nodes)
    t = 0.0
    steps = int(cfg.duration / cfg.dt)
    actuation_start = cfg.dampening_steps

    path: List[Tuple[float, float]] = [initial_com]
    energy_proxy = 0.0

    for step in range(steps):
        if step >= actuation_start:
            for spring in springs:
                update_spring_actuation(spring, t)

        space.step(cfg.dt)
        t += cfg.dt

        com = _center_of_mass(nodes)
        path.append(com)

        # crude energy proxy based on extension from base rest length
        extension_sum = 0.0
        for spring in springs:
            current_length = spring.a.position.get_distance(spring.b.position)
            base_length = getattr(spring, "rest_length_base", current_length)
            extension = current_length - base_length
            extension_sum += abs(extension)
        energy_proxy += extension_sum * cfg.dt

    final_com = path[-1]
    displacement = final_com[0] - initial_com[0]
    fitness = displacement

    return FitnessResult(
        fitness=fitness,
        displacement=displacement,
        energy_proxy=energy_proxy,
        path=path,
    )
