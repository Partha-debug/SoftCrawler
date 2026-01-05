import math
import random
from typing import Optional, TYPE_CHECKING

import pymunk

from .config import AMPLITUDE_RANGE, DAMPING_RANGE, K_RANGE, PHASE_RANGE

if TYPE_CHECKING:  # pragma: no cover - for type hints only
    from .genome import SpringGene


def make_actuated_spring(
    space: pymunk.Space,
    body_a: pymunk.Body,
    body_b: pymunk.Body,
    gene: Optional["SpringGene"] = None,
) -> pymunk.DampedSpring:
    if gene is None:
        k = random.uniform(*K_RANGE)
        d = random.uniform(*DAMPING_RANGE)
        amplitude = random.uniform(*AMPLITUDE_RANGE)
        phase = random.uniform(*PHASE_RANGE)
    else:
        k = gene.stiffness
        d = gene.damping
        amplitude = gene.amplitude
        phase = gene.phase

    spring = pymunk.DampedSpring(body_a, body_b, (0, 0), (0, 0), 0, k, d)
    spring.rest_length_base = body_a.position.get_distance(body_b.position)
    spring.actuation_amplitude = amplitude
    spring.phase = phase
    spring.k = k

    space.add(spring)
    return spring

def update_spring_actuation(spring, t):
    m = 1.0  # Assume fixed mass
    omega = math.sqrt(spring.k / m)
    L = spring.rest_length_base * (1 + spring.actuation_amplitude * math.sin(omega * t + spring.phase))
    spring.rest_length = L
