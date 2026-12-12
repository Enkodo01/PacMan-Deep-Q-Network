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

import random
from collections import deque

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


# --- Random mazes --------------------------------------------------------------
#
# A generated maze keeps the middle band of the default maze (rows 7 to 13: the ghost
# house, the tunnel and the side blocks) and draws new top and bottom parts. Those parts
# are corridors between the nodes of a fixed lattice: every node is a corridor
# crossing, and two neighbouring nodes are joined by a straight corridor or separated
# by walls. The left half is drawn and mirrored, as in the arcade mazes.
#
#   1. a random spanning tree over the nodes and the band, so everything is connected;
#   2. a few extra corridors for loops, and random crossings of the middle column;
#   3. one more corridor at every dead end, since a dead end with a ghost behind is a
#      certain death.

BAND_ROWS = range(7, 14)
TOP_ROWS = (1, 4, 6)
BOTTOM_ROWS = (14, 16, 18, 20)
NODE_COLS = (1, 4, 6, 8)
CENTER_COL = 9
BAND_LINKS = ((6, 4), (6, 8), (14, 4), (14, 6))  # nodes facing an opening of the band
PELLET_ANCHORS = ((2, 1), (17, 1))


def _lattice():
    nodes = [(r, c) for rows in (TOP_ROWS, BOTTOM_ROWS) for r in rows for c in NODE_COLS]
    edges = []
    for rows in (TOP_ROWS, BOTTOM_ROWS):
        for r in rows:
            edges += [((r, a), (r, b)) for a, b in zip(NODE_COLS, NODE_COLS[1:])]
        for a, b in zip(rows, rows[1:]):
            edges += [((a, c), (b, c)) for c in NODE_COLS]
    return nodes, edges


def generate_maze(seed: int, extra_edges: float = 0.2, center_crossings: float = 0.4):
    """A random symmetric 22x19 maze that validate_map accepts; the same seed gives
    the same maze."""
    from game import DEFAULT_MAZE, DOT, EMPTY, PACMAN_START, POWER_PELLET, WALL

    rng = random.Random(seed)
    nodes, edges = _lattice()
    incident = {n: [] for n in nodes}
    for e in edges:
        for n in e:
            incident[n].append(e)

    # 1. Spanning tree grown from the band (randomized Prim).
    open_edges = set()
    reached = set(BAND_LINKS)
    frontier = [e for n in BAND_LINKS for e in incident[n]]
    while frontier:
        e = frontier.pop(rng.randrange(len(frontier)))
        a, b = e
        if (a in reached) == (b in reached):
            continue
        new = b if a in reached else a
        open_edges.add(e)
        reached.add(new)
        frontier += [f for f in incident[new] if f not in open_edges]

    # 2. Loops and crossings of the middle column (always on Pac-Man's start row).
    for e in edges:
        if e not in open_edges and rng.random() < extra_edges:
            open_edges.add(e)
    crossings = {r for rows in (TOP_ROWS, BOTTOM_ROWS) for r in rows
                 if rng.random() < center_crossings}
    crossings.add(PACMAN_START[0])

    def degree(n):
        d = sum(e in open_edges for e in incident[n])
        d += n in BAND_LINKS
        d += n[1] == NODE_COLS[-1] and n[0] in crossings
        return d

    # 3. No dead ends.
    while True:
        dead = [n for n in nodes if degree(n) == 1]
        if not dead:
            break
        n = rng.choice(dead)
        closed = [e for e in incident[n] if e not in open_edges]
        if n[1] == NODE_COLS[-1] and n[0] not in crossings:
            closed.append("crossing")
        choice = rng.choice(closed)
        if choice == "crossing":
            crossings.add(n[0])
        else:
            open_edges.add(choice)

    # Paint the left half, then mirror it.
    maze = np.full(DEFAULT_MAZE.shape, WALL, dtype=np.int8)
    h, w = maze.shape
    for (r1, c1), (r2, c2) in open_edges:
        maze[min(r1, r2):max(r1, r2) + 1, min(c1, c2):max(c1, c2) + 1] = DOT
    for r in crossings:
        maze[r, NODE_COLS[-1]:CENTER_COL + 1] = DOT
    maze[:, CENTER_COL + 1:] = maze[:, :CENTER_COL][:, ::-1]
    maze[list(BAND_ROWS)] = DEFAULT_MAZE[list(BAND_ROWS)]

    for anchor in PELLET_ANCHORS:
        cells = [(r, c) for r in range(h) for c in range(CENTER_COL)
                 if maze[r, c] == DOT and r not in BAND_ROWS]
        r, c = min(cells, key=lambda rc: (abs(rc[0] - anchor[0]) + abs(rc[1] - anchor[1]), rc))
        maze[r, c] = maze[r, w - 1 - c] = POWER_PELLET
    maze[PACMAN_START] = DOT if DEFAULT_MAZE[PACMAN_START] == DOT else EMPTY
    return maze


def dead_ends(maze) -> list:
    """Cells Pac-Man can reach that have a single open neighbour."""
    h, w = maze.shape
    start, door = (16, 9), (9, 9)
    seen, queue = {start}, deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n = (r + dr, (c + dc) % w)
            if 0 <= n[0] < h and maze[n] != 0 and n != door and n not in seen:
                seen.add(n)
                queue.append(n)

    def open_neighbours(r, c):
        return sum(0 <= r + dr < h and maze[r + dr, (c + dc) % w] != 0 and (r + dr, (c + dc) % w) != door
                   for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))

    return sorted(cell for cell in seen if open_neighbours(*cell) == 1)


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
