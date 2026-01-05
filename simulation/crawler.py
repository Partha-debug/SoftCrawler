from __future__ import annotations

import pygame
import pymunk

from .actuation import update_spring_actuation
from .config import GRAVITY, SIM_HEIGHT, SIM_WIDTH
from .fitness import FitnessConfig, build_space
from .genome import SoftBodyGenome
from .softbody import create_softbody, generate_random_softbody


def run_simulation(genome: SoftBodyGenome | None = None, title: str = "Softcrawler Demo") -> None:
    """Interactive viewer for a single crawler genome."""
    pygame.init()
    screen = pygame.display.set_mode((SIM_WIDTH, SIM_HEIGHT))
    pygame.display.set_caption(title)
    clock = pygame.time.Clock()

    fitness_cfg = FitnessConfig()
    space, walls = build_space(fitness_cfg)

    if genome is None:
        nodes, springs, genome = generate_random_softbody(space)
    else:
        nodes, springs = create_softbody(space, genome)

    time_elapsed = 0.0
    dt = fitness_cfg.dt

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        for spring in springs:
            update_spring_actuation(spring, time_elapsed)

        space.step(dt)
        time_elapsed += dt

        screen.fill((255, 255, 255))

        for spring in springs:
            a = int(spring.a.position.x), int(SIM_HEIGHT - spring.a.position.y)
            b = int(spring.b.position.x), int(SIM_HEIGHT - spring.b.position.y)
            pygame.draw.line(screen, (30, 30, 30), a, b, 1)

        for wall in walls:
            a = int(wall.a.x), int(SIM_HEIGHT - wall.a.y)
            b = int(wall.b.x), int(SIM_HEIGHT - wall.b.y)
            pygame.draw.line(screen, (100, 100, 100), a, b, max(1, int(wall.radius)))

        for shape in space.shapes:
            if isinstance(shape, pymunk.Circle):
                pos = int(shape.body.position.x), int(SIM_HEIGHT - shape.body.position.y)
                color = (0, 0, 255) if shape.body is nodes[0] else (255, 0, 0)
                pygame.draw.circle(screen, color, pos, int(shape.radius))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
