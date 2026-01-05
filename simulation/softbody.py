import math
from typing import Optional, Sequence, Tuple

import pymunk

from .actuation import make_actuated_spring
from .config import NODE_RADIUS, SIM_HEIGHT, SIM_WIDTH
from .genome import SoftBodyGenome, SpringGene


def _add_circle_body(
    space: pymunk.Space,
    position: Tuple[float, float],
    radius: float,
    friction: float,
    mass: float = 1.0,
) -> Tuple[pymunk.Body, pymunk.Circle]:
    """Utility to create a circular body and attach it to the space."""
    inertia = pymunk.moment_for_circle(mass, 0.0, radius)
    body = pymunk.Body(mass, inertia)
    body.position = position
    shape = pymunk.Circle(body, radius)
    shape.friction = friction
    space.add(body, shape)
    return body, shape


def create_softbody(
    space: pymunk.Space,
    genome: SoftBodyGenome,
    origin: Optional[Tuple[float, float]] = None,
) -> Tuple[Sequence[pymunk.Body], Sequence[pymunk.DampedSpring]]:
    """Instantiate a soft body defined by ``genome`` into the given space."""
    genome = genome.clone()
    genome.reorder_by_angle()

    if genome.node_count == 0:
        raise ValueError("Genome must contain at least one peripheral node")

    if origin is None:
        origin = (SIM_WIDTH * 0.3, SIM_HEIGHT * 0.5)

    nodes: list[pymunk.Body] = []
    springs: list[pymunk.DampedSpring] = []

    center_body, _ = _add_circle_body(
        space=space,
        position=origin,
        radius=NODE_RADIUS,
        friction=genome.frictions[0],
    )
    nodes.append(center_body)

    peripheral_bodies: list[pymunk.Body] = []
    for radius, angle, friction in zip(
        genome.radii,
        genome.angles,
        genome.frictions[1 : genome.node_count + 1],
    ):
        x = origin[0] + radius * math.cos(angle)
        y = origin[1] + radius * math.sin(angle)
        body, _ = _add_circle_body(
            space=space,
            position=(x, y),
            radius=NODE_RADIUS,
            friction=friction,
        )
        peripheral_bodies.append(body)
        nodes.append(body)

    for idx, (body, radial_gene) in enumerate(
        zip(peripheral_bodies, genome.radial_springs)
    ):
        springs.append(make_actuated_spring(space, center_body, body, radial_gene))

        next_body = peripheral_bodies[(idx + 1) % len(peripheral_bodies)]
        loop_gene: SpringGene = genome.loop_springs[idx]
        springs.append(make_actuated_spring(space, body, next_body, loop_gene))

    return nodes, springs


def generate_random_softbody(
    space: pymunk.Space,
) -> Tuple[Sequence[pymunk.Body], Sequence[pymunk.DampedSpring], SoftBodyGenome]:
    """Convenience helper for backwards compatibility with the old API."""
    genome = SoftBodyGenome.random()
    nodes, springs = create_softbody(space, genome)
    return nodes, springs, genome
