"""Utilities for building and saving custom Pac-Man mazes.

Cell encoding (same as in game.py):
    0 = wall
    1 = dot
    2 = empty corridor (also used for the ghost house and tunnel)
    3 = power pellet

A maze passed to GameState must satisfy:
    - shape (22, 19),
    - the Pac-Man spawn cell (16, 9) walkable,
    - the ghost house: door (9, 9), inside cells (10, 8), (10, 9), (10, 10), and the
      corridor cell (8, 9) above the door, where Blinky starts, all walkable,
    - the tunnel endpoints (10, 0) and (10, 18) walkable.

GameState turns the door into a wall for Pac-Man; only the ghosts go through it.
"""

import numpy as np


def create_example_custom_map():
    """An alternate 22x19 maze. Same skeleton as the default (border, tunnel,
    ghost house, Pac-Man corridor) but with different interior wall patterns.
    """
    return np.array([
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [0, 3, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 3, 0],
        [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0],
        [0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0],
        [0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 0, 0, 1, 0, 1, 0, 0, 0, 0],
        [2, 2, 2, 2, 1, 1, 1, 0, 2, 2, 2, 0, 1, 1, 1, 2, 2, 2, 2],
        [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
        [0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0],
        [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 0],
        [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0],
        [0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=np.int8)


def save_map_to_npy(maze, filepath="custom_map.npy"):
    try:
        np.save(filepath, maze)
        print(f"Map saved to {filepath}")
    except Exception as e:
        print(f"Error saving map: {e}")


def validate_map(maze, *, verbose=True):
    """Quick check that a maze satisfies the spawn / connectivity invariants."""
    if maze.shape != (22, 19):
        raise ValueError(f"expected (22, 19), got {maze.shape}")

    required = {
        "pac-man": (16, 9),
        "blinky": (8, 9),
        "house door": (9, 9),
        "pinky": (10, 9),
        "inky": (10, 8),
        "clyde": (10, 10),
        "tunnel left": (10, 0),
        "tunnel right": (10, 18),
    }
    for name, (r, c) in required.items():
        if maze[r, c] == 0:
            raise ValueError(f"{name} spawn cell ({r},{c}) lands on a wall")

    # BFS from Pac-Man with the tunnel wrap and the door closed; every dot / pellet
    # must be reachable.
    from collections import deque
    h, w = maze.shape
    queue = deque([(16, 9)])
    seen = {(16, 9)}
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr = r + dr
            nc = (c + dc) % w
            if not (0 <= nr < h):
                continue
            if maze[nr, nc] == 0 or (nr, nc) == (9, 9) or (nr, nc) in seen:
                continue
            seen.add((nr, nc))
            queue.append((nr, nc))

    unreachable = [(r, c) for r in range(h) for c in range(w)
                   if maze[r, c] in (1, 3) and (r, c) not in seen]
    if unreachable:
        raise ValueError(f"{len(unreachable)} dot/pellet cells are unreachable: "
                         f"{unreachable[:5]}{'...' if len(unreachable) > 5 else ''}")

    if verbose:
        dots = int(np.sum(maze == 1))
        pellets = int(np.sum(maze == 3))
        print(f"Map OK. {dots} dots, {pellets} power pellets, all reachable.")


if __name__ == "__main__":
    maze = create_example_custom_map()
    validate_map(maze)
    save_map_to_npy(maze, "maps/test1.npy")
