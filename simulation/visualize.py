from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import pygame
import pymunk

from .actuation import update_spring_actuation
from .config import SIM_HEIGHT, SIM_WIDTH
from .fitness import FitnessConfig, build_space
from .genome import SoftBodyGenome
from .softbody import create_softbody


class FitnessPlotter:
    def __init__(self) -> None:
        try:
            import matplotlib.pyplot as plt  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("matplotlib is required for live plotting") from exc

        plt.ion()
        self._plt = plt
        self.fig, self.ax = plt.subplots()
        self.ax.set_title("Evolution Progress")
        self.ax.set_xlabel("Generation")
        self.ax.set_ylabel("Fitness (delta x)")
        self.ax.grid(True, alpha=0.3)
        (self.best_line,) = self.ax.plot([], [], label="Best", color="tab:green")
        (self.avg_line,) = self.ax.plot([], [], label="Average", color="tab:blue")
        self.ax.legend()
        self.best_history: list[float] = []
        self.avg_history: list[float] = []
        try:  # pragma: no cover - backend specific
            self.fig.canvas.manager.set_window_title("Fitness vs Generation")
        except Exception:
            pass
        try:  # pragma: no cover - backend specific
            self._plt.show(block=False)
        except TypeError:
            self.fig.show()
        self._plt.pause(0.001)

    def update(self, generation: int, best: float, average: float) -> None:
        self.best_history.append(best)
        self.avg_history.append(average)

        gens = list(range(len(self.best_history)))
        self.best_line.set_data(gens, self.best_history)
        self.avg_line.set_data(gens, self.avg_history)
        self.ax.relim()
        self.ax.autoscale_view()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        self._plt.pause(0.001)

    def close(self) -> None:
        self._plt.ioff()
        self._plt.show(block=False)


@dataclass
class ViewerOverlay:
    generation: int
    fitness: float
    displacement: float
    energy_proxy: float


class BestCrawlerViewer:
    def __init__(
        self,
        cfg: FitnessConfig,
        fps: int = 60,
        window_title: str = "Best Softbody",
        showcase_duration: float = 3.5,
    ) -> None:
        pygame.init()
        self.cfg = cfg
        self.fps = fps
        self.showcase_duration = showcase_duration
        self.screen = pygame.display.set_mode((SIM_WIDTH, SIM_HEIGHT))
        pygame.display.set_caption(window_title)
        self.clock = pygame.time.Clock()
        try:
            self.font = pygame.font.SysFont("Arial", 16)
        except pygame.error:
            self.font = None

        self._queue: "queue.Queue[Tuple[SoftBodyGenome, ViewerOverlay]]" = queue.Queue()
        self._stop_event = threading.Event()
        self._closed_event = threading.Event()

        self._space: Optional[pymunk.Space] = None
        self._walls: Sequence[pymunk.Segment] = ()
        self._nodes: Sequence[pymunk.Body] = ()
        self._springs: Sequence[pymunk.DampedSpring] = ()
        self._overlay: ViewerOverlay = ViewerOverlay(0, 0.0, 0.0, 0.0)
        self._sim_time = 0.0
        self._step_counter = 0
        self._current_genome: Optional[SoftBodyGenome] = None

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def update_best(self, genome: SoftBodyGenome, overlay: ViewerOverlay) -> None:
        if self.closed:
            return
        self._queue.put((genome.clone(), overlay))

    @property
    def closed(self) -> bool:
        return self._closed_event.is_set()

    def _run_loop(self) -> None:
        frame_dt = 1.0 / float(self.fps)
        sub_steps = max(1, int(round(frame_dt / self.cfg.dt)))

        while not self._stop_event.is_set():
            self._process_events()
            self._hydrate_from_queue()

            if self._space is not None:
                for _ in range(sub_steps):
                    if self._step_counter >= self.cfg.dampening_steps:
                        for spring in self._springs:
                            update_spring_actuation(spring, self._sim_time)
                    self._space.step(self.cfg.dt)
                    self._sim_time += self.cfg.dt
                    self._step_counter += 1

                if self._sim_time >= self.showcase_duration and self._current_genome is not None:
                    self._setup_simulation(self._current_genome.clone(), self._overlay)

                self._render()
            else:
                self.screen.fill((245, 245, 245))
                pygame.display.flip()

            self.clock.tick(self.fps)

        pygame.quit()

    def _hydrate_from_queue(self) -> None:
        while True:
            try:
                genome, overlay = self._queue.get_nowait()
            except queue.Empty:
                break
            else:
                self._setup_simulation(genome, overlay)

    def _setup_simulation(self, genome: SoftBodyGenome, overlay: ViewerOverlay) -> None:
        self._current_genome = genome
        self._overlay = overlay
        self._space, self._walls = build_space(self.cfg)
        nodes, springs = create_softbody(self._space, genome)
        self._nodes = list(nodes)
        self._springs = list(springs)
        self._sim_time = 0.0
        self._step_counter = 0

    def _process_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._closed_event.set()
                self._stop_event.set()

    def _render(self) -> None:
        screen = self.screen
        height = SIM_HEIGHT
        screen.fill((245, 245, 245))

        for spring in self._springs:
            ax, ay = spring.a.position
            bx, by = spring.b.position
            pygame.draw.line(
                screen,
                (20, 20, 20),
                (int(ax), int(height - ay)),
                (int(bx), int(height - by)),
                1,
            )

        for wall in self._walls:
            ax, ay = wall.a
            bx, by = wall.b
            pygame.draw.line(
                screen,
                (80, 80, 80),
                (int(ax), int(height - ay)),
                (int(bx), int(height - by)),
                max(1, int(wall.radius)),
            )

        center_body = self._nodes[0] if self._nodes else None
        if self._space is not None:
            for shape in self._space.shapes:
                if isinstance(shape, pymunk.Circle):
                    body = shape.body
                    pos = int(body.position.x), int(height - body.position.y)
                    color = (0, 102, 204) if body is center_body else (220, 50, 50)
                    pygame.draw.circle(screen, color, pos, int(shape.radius))

        if self.font is not None and self._overlay is not None:
            lines = [
                f"Generation: {self._overlay.generation}",
                f"Fitness: {self._overlay.fitness:.3f}",
                f"Displacement: {self._overlay.displacement:.3f}",
                f"Energy proxy: {self._overlay.energy_proxy:.3f}",
            ]
            for idx, text in enumerate(lines):
                surface = self.font.render(text, True, (0, 0, 0))
                screen.blit(surface, (12, 12 + idx * 18))

        pygame.display.flip()

    def close(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
