## Softcrawler Evolution

This project simulates soft-bodied crawlers (spring–mass lattices) and evolves their geometry and actuation parameters to maximise forward displacement.

### Requirements

- Python 3.10 or newer
- Dependencies: `pygame`, `pymunk`, `matplotlib`, `numpy`

Install them with:

```bash
python -m pip install pygame pymunk matplotlib numpy
```

### Running the evolutionary loop

```bash
python main.py --mode evolve --generations 40 --population 32
```

You will see two live windows:

- an animated matplotlib plot tracking best/average fitness per generation;
- a continuously running pygame window that replays the current best crawler (auto-refreshing when a fitter genome emerges).

Genomes and accompanying metrics are persisted under `data/genomes/`.

Useful flags:

- `--no-plot` or `--no-viewer` to disable either visualisation.
- `--processes 4` to evaluate genomes in parallel with four worker processes.
- `--seed 123` for reproducible runs.
- `--duration 8 --dt 0.01` to override simulation horizon and timestep.

### Quick demo without evolution

```bash
python main.py --mode demo
```

This opens a single random crawler in pygame, useful for sanity checks.
