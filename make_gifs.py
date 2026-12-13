"""Record the GIFs of docs/ without opening a window.

Each GIF is game 0 of its agent (seed 0, the first game of benchmark.py), from the
first move to the end of the game, at the game's real speed. Nothing is picked.

    python make_gifs.py
"""

import os
import random

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402
from PIL import Image  # noqa: E402

from benchmark import MAZE_SEED  # noqa: E402
from game import PACMAN_CELLS_PER_SECOND, GameState, draw, screen_size  # noqa: E402
from main import make_agent  # noqa: E402
from map import generate_maze  # noqa: E402

GIFS = (
    ("docs/dqn.gif", "dqn", None),
    ("docs/dqn_multimaze.gif", "dqn-multimaze", MAZE_SEED),
    ("docs/qlearning.gif", "qlearning", None),
    ("docs/rulebased.gif", "rule", None),
)
SEED = 0
MAX_STEPS = 3000
END_HOLD_MS = 2000


def record(agent, maze=None, seed=SEED) -> tuple[list, GameState]:
    random.seed(seed)
    game = GameState(maze=maze, seed=seed)
    surface = pygame.Surface(screen_size(game))
    frames = []

    def snapshot():
        draw(surface, game, len(frames))
        image = Image.frombytes("RGB", surface.get_size(), pygame.image.tobytes(surface, "RGB"))
        frames.append(image.quantize(colors=32, method=Image.Quantize.MEDIANCUT))

    snapshot()
    while not game.game_over and game.steps < MAX_STEPS:
        game.update(agent.get_action(None, game))
        snapshot()
    return frames, game


def save(frames, path) -> None:
    step_ms = round(1000 / PACMAN_CELLS_PER_SECOND)
    durations = [step_ms] * (len(frames) - 1) + [END_HOLD_MS]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True)


def main() -> None:
    pygame.init()
    for path, name, maze_seed in GIFS:
        maze = generate_maze(maze_seed) if maze_seed is not None else None
        frames, game = record(make_agent(name), maze)
        save(frames, path)
        result = "cleared" if game.win else "lost"
        print(f"{path}: {result}, score {game.score}, {game.steps} steps, "
              f"{os.path.getsize(path) / 1e6:.1f} MB")
    pygame.quit()


if __name__ == "__main__":
    main()
