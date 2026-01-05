from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional

from .config import (
    AMPLITUDE_RANGE,
    DAMPING_RANGE,
    DIST_MAX,
    DIST_MIN,
    FRICTION_RANGE,
    K_RANGE,
    NODE_COUNT_RANGE,
    PHASE_RANGE,
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _wrap_angle(value: float) -> float:
    two_pi = 2.0 * math.pi
    return value % two_pi


@dataclass
class SpringGene:
    amplitude: float
    phase: float
    stiffness: float
    damping: float

    @classmethod
    def random(cls, rng: random.Random) -> "SpringGene":
        return cls(
            amplitude=rng.uniform(*AMPLITUDE_RANGE),
            phase=rng.uniform(*PHASE_RANGE),
            stiffness=rng.uniform(*K_RANGE),
            damping=rng.uniform(*DAMPING_RANGE),
        )

    def clone(self) -> "SpringGene":
        return SpringGene(
            amplitude=self.amplitude,
            phase=self.phase,
            stiffness=self.stiffness,
            damping=self.damping,
        )

    def mutate(
        self,
        rng: random.Random,
        amplitude_sigma: float,
        phase_sigma: float,
        stiffness_sigma: float,
        damping_sigma: float,
        mutation_rate: float,
    ) -> None:
        if rng.random() < mutation_rate:
            self.amplitude = _clamp(
                self.amplitude + rng.gauss(0.0, amplitude_sigma), *AMPLITUDE_RANGE
            )
        if rng.random() < mutation_rate:
            self.phase = _wrap_angle(self.phase + rng.gauss(0.0, phase_sigma))
        if rng.random() < mutation_rate:
            self.stiffness = _clamp(
                self.stiffness + rng.gauss(0.0, stiffness_sigma), *K_RANGE
            )
        if rng.random() < mutation_rate:
            self.damping = _clamp(
                self.damping + rng.gauss(0.0, damping_sigma), *DAMPING_RANGE
            )


@dataclass
class SoftBodyGenome:
    node_count: int
    radii: List[float] = field(default_factory=list)
    angles: List[float] = field(default_factory=list)
    frictions: List[float] = field(default_factory=list)  # center + peripherals
    radial_springs: List[SpringGene] = field(default_factory=list)
    loop_springs: List[SpringGene] = field(default_factory=list)

    @classmethod
    def random(
        cls,
        rng: Optional[random.Random] = None,
        node_count: Optional[int] = None,
    ) -> "SoftBodyGenome":
        rng = rng or random
        if node_count is None:
            node_count = rng.randint(*NODE_COUNT_RANGE)

        base_angles = [2.0 * math.pi * i / node_count for i in range(node_count)]
        angle_offsets = [rng.uniform(-0.3, 0.3) for _ in range(node_count)]
        angles = [_wrap_angle(base + offset) for base, offset in zip(base_angles, angle_offsets)]

        radii = [rng.uniform(DIST_MIN, DIST_MAX) for _ in range(node_count)]
        center_friction = rng.uniform(*FRICTION_RANGE)
        peripheral_frictions = [rng.uniform(*FRICTION_RANGE) for _ in range(node_count)]

        radial_springs = [SpringGene.random(rng) for _ in range(node_count)]
        loop_springs = [SpringGene.random(rng) for _ in range(node_count)]

        return cls(
            node_count=node_count,
            radii=radii,
            angles=angles,
            frictions=[center_friction, *peripheral_frictions],
            radial_springs=radial_springs,
            loop_springs=loop_springs,
        )

    def clone(self) -> "SoftBodyGenome":
        return SoftBodyGenome(
            node_count=self.node_count,
            radii=list(self.radii),
            angles=list(self.angles),
            frictions=list(self.frictions),
            radial_springs=[gene.clone() for gene in self.radial_springs],
            loop_springs=[gene.clone() for gene in self.loop_springs],
        )

    def mutate(
        self,
        rng: random.Random,
        mutation_rate: float,
        radius_sigma: float,
        angle_sigma: float,
        friction_sigma: float,
        amplitude_sigma: float,
        phase_sigma: float,
        stiffness_sigma: float,
        damping_sigma: float,
        node_count_change_prob: float,
    ) -> None:
        if rng.random() < node_count_change_prob:
            self._mutate_node_count(rng)

        for i in range(self.node_count):
            if rng.random() < mutation_rate:
                self.radii[i] = _clamp(
                    self.radii[i] + rng.gauss(0.0, radius_sigma), DIST_MIN, DIST_MAX
                )
            if rng.random() < mutation_rate:
                self.angles[i] = _wrap_angle(self.angles[i] + rng.gauss(0.0, angle_sigma))

        # center friction is index 0
        if rng.random() < mutation_rate:
            self.frictions[0] = _clamp(
                self.frictions[0] + rng.gauss(0.0, friction_sigma), *FRICTION_RANGE
            )

        for idx in range(1, self.node_count + 1):
            if rng.random() < mutation_rate:
                self.frictions[idx] = _clamp(
                    self.frictions[idx] + rng.gauss(0.0, friction_sigma), *FRICTION_RANGE
                )

        for gene in self.radial_springs:
            gene.mutate(
                rng,
                amplitude_sigma=amplitude_sigma,
                phase_sigma=phase_sigma,
                stiffness_sigma=stiffness_sigma,
                damping_sigma=damping_sigma,
                mutation_rate=mutation_rate,
            )
        for gene in self.loop_springs:
            gene.mutate(
                rng,
                amplitude_sigma=amplitude_sigma,
                phase_sigma=phase_sigma,
                stiffness_sigma=stiffness_sigma,
                damping_sigma=damping_sigma,
                mutation_rate=mutation_rate,
            )

    def _mutate_node_count(self, rng: random.Random) -> None:
        target = self.node_count + rng.choice([-1, 1])
        target = _clamp(float(target), NODE_COUNT_RANGE[0], NODE_COUNT_RANGE[1])
        target = int(target)

        if target == self.node_count:
            return

        if target > self.node_count:
            # append new nodes with random parameters
            for _ in range(target - self.node_count):
                self.radii.append(rng.uniform(DIST_MIN, DIST_MAX))
                base_angle = 2.0 * math.pi * len(self.angles) / target
                self.angles.append(_wrap_angle(base_angle + rng.uniform(-0.3, 0.3)))
                self.frictions.append(rng.uniform(*FRICTION_RANGE))
                self.radial_springs.append(SpringGene.random(rng))
                self.loop_springs.append(SpringGene.random(rng))
        else:
            # remove random nodes
            for _ in range(self.node_count - target):
                if self.node_count == 0:
                    break
                idx = rng.randrange(self.node_count)
                self.radii.pop(idx)
                self.angles.pop(idx)
                self.frictions.pop(idx + 1)
                self.radial_springs.pop(idx)
                self.loop_springs.pop(idx)

        self.node_count = target

    @staticmethod
    def crossover(
        parent_a: "SoftBodyGenome",
        parent_b: "SoftBodyGenome",
        rng: random.Random,
    ) -> "SoftBodyGenome":
        # Choose node count from one of the parents
        node_count = rng.choice([parent_a.node_count, parent_b.node_count])

        radii: List[float] = []
        angles: List[float] = []
        frictions: List[float] = []

        for i in range(node_count):
            parent_choice = parent_a if rng.random() < 0.5 else parent_b
            if i < parent_choice.node_count:
                radii.append(parent_choice.radii[i])
                angles.append(parent_choice.angles[i])
                frictions.append(parent_choice.frictions[i + 1])
            else:
                radii.append(rng.uniform(DIST_MIN, DIST_MAX))
                base_angle = 2.0 * math.pi * i / max(1, node_count)
                angles.append(_wrap_angle(base_angle + rng.uniform(-0.3, 0.3)))
                frictions.append(rng.uniform(*FRICTION_RANGE))

        # center friction
        center_friction = (
            parent_a.frictions[0] if rng.random() < 0.5 else parent_b.frictions[0]
        )

        radial_springs = []
        loop_springs = []
        for i in range(node_count):
            source = parent_a if rng.random() < 0.5 else parent_b
            if i < source.node_count:
                radial_springs.append(source.radial_springs[i].clone())
            else:
                other = parent_b if source is parent_a else parent_a
                if i < other.node_count:
                    radial_springs.append(other.radial_springs[i].clone())
                else:
                    radial_springs.append(SpringGene.random(rng))

            source_loop = parent_a if rng.random() < 0.5 else parent_b
            if i < source_loop.node_count:
                loop_springs.append(source_loop.loop_springs[i].clone())
            else:
                other_loop = parent_b if source_loop is parent_a else parent_a
                if i < other_loop.node_count:
                    loop_springs.append(other_loop.loop_springs[i].clone())
                else:
                    loop_springs.append(SpringGene.random(rng))

        child = SoftBodyGenome(
            node_count=node_count,
            radii=radii,
            angles=angles,
            frictions=[center_friction, *frictions],
            radial_springs=radial_springs,
            loop_springs=loop_springs,
        )
        child.reorder_by_angle()
        return child

    def reorder_by_angle(self) -> None:
        """Sort peripheral nodes by their angle to avoid line crossings."""
        order = sorted(range(self.node_count), key=lambda idx: self.angles[idx])
        self.radii = [self.radii[i] for i in order]
        self.angles = [self.angles[i] for i in order]
        peripheral_frictions = [self.frictions[i + 1] for i in order]
        self.frictions = [self.frictions[0], *peripheral_frictions]
        self.radial_springs = [self.radial_springs[i] for i in order]
        self.loop_springs = [self.loop_springs[i] for i in order]
