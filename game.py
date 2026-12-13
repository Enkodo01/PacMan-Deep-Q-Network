"""Pac-Man simulation and its pygame front-end.

One call to `GameState.update(action)` is one move of Pac-Man, by one cell. The ghosts
use the level 1 arcade speeds relative to Pac-Man (80 % of full speed): each ghost adds
its relative speed to an accumulator at every step and moves one cell each time the
accumulator reaches 1. Durations given in seconds by the arcade are converted to steps
with Pac-Man's speed, about 7.6 cells per second.

Arcade rules that are kept, with their level 1 values:

- scatter and chase alternate (7 s / 20 s, 7 / 20, 5 / 20, 5, then chase for good),
  and the ghosts reverse when the mode changes and when they become frightened;
- each ghost has its own chase target (Blinky, Pinky, Inky, Clyde) and its own
  scatter corner;
- ghosts leave the house one by one, on dot counters (Pinky at once, Inky after 30
  dots, Clyde after 60; 7, 17 and 32 on a shared counter after a death), or when
  Pac-Man has not eaten for 4 s;
- frightened ghosts last 6 s, pick a random direction at each cell, and are worth
  200, 400, 800 then 1600 points;
- an eaten ghost becomes a pair of eyes that goes back to the house and comes out again;
- the house door is a wall for Pac-Man.

Simplifications: Pac-Man always moves at the same speed (the arcade slows him down while
he eats and speeds him up while the ghosts are frightened), Blinky does not speed up near
the end of the level ("Cruise Elroy"), and the eyes take a shortest path to the house.
"""

import random
from enum import Enum

import numpy as np


class Direction(Enum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


# Cell encoding used in the maze grid.
WALL = 0
DOT = 1
EMPTY = 2
POWER_PELLET = 3

DELTAS = {
    Direction.UP: (-1, 0),
    Direction.RIGHT: (0, 1),
    Direction.DOWN: (1, 0),
    Direction.LEFT: (0, -1),
}
OPPOSITE = {
    Direction.UP: Direction.DOWN,
    Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT,
    Direction.RIGHT: Direction.LEFT,
}
# Arcade tie-break order when several moves are equally good.
PRIORITY = (Direction.UP, Direction.LEFT, Direction.DOWN, Direction.RIGHT)

# --- Timing ------------------------------------------------------------------
# Full arcade speed is 75.76 pixels per second on 8-pixel tiles; Pac-Man runs at 80 %.
PACMAN_CELLS_PER_SECOND = 75.75757 * 0.80 / 8


def seconds_to_steps(seconds: float) -> int:
    return round(seconds * PACMAN_CELLS_PER_SECOND)


GHOST_SPEED = 0.75 / 0.80
FRIGHTENED_SPEED = 0.50 / 0.80
TUNNEL_SPEED = 0.40 / 0.80
EYES_SPEED = 2.0

SCATTER, CHASE = "scatter", "chase"
# (mode, duration in steps); the last chase never ends.
MODE_SCHEDULE = (
    (SCATTER, seconds_to_steps(7)), (CHASE, seconds_to_steps(20)),
    (SCATTER, seconds_to_steps(7)), (CHASE, seconds_to_steps(20)),
    (SCATTER, seconds_to_steps(5)), (CHASE, seconds_to_steps(20)),
    (SCATTER, seconds_to_steps(5)), (CHASE, None),
)
FRIGHTENED_STEPS = seconds_to_steps(6)
RELEASE_TIMEOUT_STEPS = seconds_to_steps(4)

# House release counters, indexed like the ghosts (Blinky starts outside).
PERSONAL_DOT_LIMITS = (0, 0, 30, 60)
SHARED_DOT_LIMITS = (0, 7, 17, 32)

DOT_POINTS = 10
PELLET_POINTS = 50
GHOST_POINTS = (200, 400, 800, 1600)
START_LIVES = 3

# --- Ghost states ------------------------------------------------------------
IN_HOUSE = "house"      # waiting inside the house
LEAVING = "leaving"     # walking out through the door
ACTIVE = "active"       # in the maze: scatter, chase or frightened
EYES = "eyes"           # eaten, going back to the house

GHOST_NAMES = ("Blinky", "Pinky", "Inky", "Clyde")

# --- Layout ------------------------------------------------------------------
PACMAN_START = (16, 9)
GHOST_DOOR = (9, 9)
HOUSE_CENTER = (10, 9)
HOUSE_EXIT = (8, 9)  # the corridor cell just above the door
GHOST_STARTS = (HOUSE_EXIT, HOUSE_CENTER, (10, 8), (10, 10))


DEFAULT_MAZE = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 3, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 3, 0],
    [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 2, 2, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 2, 2, 0],
    [0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    [2, 2, 2, 2, 1, 1, 1, 0, 2, 2, 2, 0, 1, 1, 1, 2, 2, 2, 2],
    [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    [0, 2, 2, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 2, 2, 0],
    [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0],
    [0, 3, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 3, 0],
    [0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0],
    [0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
], dtype=np.int8)


UNREACHABLE = 10_000
_DISTANCE_CACHE = {}  # maze layout bytes -> (cell index grid, distance matrix)


def _as_cell(position) -> tuple[int, int]:
    return int(position[0]), int(position[1])


def _as_direction(action) -> Direction | None:
    if action is None or isinstance(action, Direction):
        return action
    try:
        return Direction(int(action))
    except ValueError:
        return None


class GameState:
    """Headless Pac-Man game, used for play, evaluation and training.

    `maze` holds the cells as Pac-Man sees them: eaten dots become EMPTY and the house
    door is a WALL. Positions are (row, column); the public `*_pos` attributes are numpy
    arrays, the underscored ones are tuples used internally.
    """

    def __init__(self, maze=None, seed=None):
        layout = np.array(DEFAULT_MAZE if maze is None else maze, dtype=np.int8)
        if layout.shape != DEFAULT_MAZE.shape:
            raise ValueError(f"maze must have shape {DEFAULT_MAZE.shape}, got {layout.shape}")
        layout[GHOST_DOOR] = WALL
        self.maze_layout = layout
        self.height, self.width = layout.shape
        self.total_dots = int(np.sum((layout == DOT) | (layout == POWER_PELLET)))
        self._build_tables()
        self.rng = random.Random(seed)
        self.reset()

    # ------------------------------------------------------------------
    # Precomputed tables
    # ------------------------------------------------------------------
    def _build_tables(self):
        h, w = self.height, self.width
        open_cells = {(r, c) for r in range(h) for c in range(w) if self.maze_layout[r, c] != WALL}
        self._open = open_cells

        # Next cell for every (cell, direction), with the horizontal tunnel wrap.
        self._next = {}
        for r in range(h):
            for c in range(w):
                for d, (dr, dc) in DELTAS.items():
                    self._next[(r, c), d] = (r + dr, (c + dc) % w)

        # Tunnel: on a row that wraps, the cells from each edge up to the first cell
        # with an open neighbour above or below.
        self._tunnel = set()
        for r in range(h):
            if (r, 0) not in open_cells or (r, w - 1) not in open_cells:
                continue
            for cols in (range(w), range(w - 1, -1, -1)):
                for c in cols:
                    if (r, c) not in open_cells:
                        break
                    if (r - 1, c) in open_cells or (r + 1, c) in open_cells:
                        break
                    self._tunnel.add((r, c))

        # Shortest distances to the house centre for the eyes (the door is open to them).
        eyes_cells = open_cells | {GHOST_DOOR}
        self._eyes_dist = {HOUSE_CENTER: 0}
        frontier = [HOUSE_CENTER]
        while frontier:
            nxt = []
            for cell in frontier:
                for d in Direction:
                    n = self._next[cell, d]
                    if n in eyes_cells and n not in self._eyes_dist:
                        self._eyes_dist[n] = self._eyes_dist[cell] + 1
                        nxt.append(n)
            frontier = nxt

        self._scatter_corners = ((-2, w - 1), (-2, 0), (h + 1, w - 1), (h + 1, 0))

        key = self.maze_layout.tobytes()
        if key not in _DISTANCE_CACHE:
            _DISTANCE_CACHE[key] = self._all_distances()
        self._cell_index, self._distances = _DISTANCE_CACHE[key]

    def _all_distances(self):
        """Maze distances for Pac-Man between every pair of open cells (breadth-first)."""
        cells = sorted(self._open)
        index = np.full((self.height, self.width), -1, dtype=np.int32)
        for i, cell in enumerate(cells):
            index[cell] = i
        dist = np.full((len(cells), len(cells)), UNREACHABLE, dtype=np.int16)
        for i, start in enumerate(cells):
            dist[i, i] = 0
            frontier, d = [start], 0
            while frontier:
                d += 1
                nxt = []
                for cell in frontier:
                    for direction in Direction:
                        n = self._next[cell, direction]
                        if n in self._open and dist[i, index[n]] == UNREACHABLE:
                            dist[i, index[n]] = d
                            nxt.append(n)
                frontier = nxt
        return index, dist

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        self.maze = self.maze_layout.copy()
        self.remaining_dots = self.total_dots
        self.score = 0
        self.lives = START_LIVES
        self.game_over = False
        self.win = False
        self.steps = 0
        self.steps_since_food = 0
        self._dot_counters = [0, 0, 0, 0]
        self._shared_counter_active = False
        self._place_actors()

    def _place_actors(self):
        """Start of a game or of a new life: everything back to its spawn."""
        self._pac = PACMAN_START
        self._pac_prev = PACMAN_START
        self.pacman_direction = Direction.LEFT
        self._ghost_pos = list(GHOST_STARTS)
        self._ghost_prev = list(GHOST_STARTS)
        self.ghosts_directions = [Direction.LEFT, Direction.UP, Direction.UP, Direction.UP]
        self.ghost_states = [ACTIVE, IN_HOUSE, IN_HOUSE, IN_HOUSE]
        self._frightened = [False] * 4
        self._reverse_pending = [False] * 4
        self._speed_acc = [0.0] * 4
        self.frightened_steps_remaining = 0
        self._ghosts_eaten_in_chain = 0
        self._mode_index = 0
        self._mode_timer = 0
        self._release_timer = 0
        self._shared_counter = 0

    # ------------------------------------------------------------------
    # Public view of the state
    # ------------------------------------------------------------------
    @property
    def pacman_pos(self):
        return np.array(self._pac)

    @property
    def pacman_prev_pos(self):
        return np.array(self._pac_prev)

    @property
    def ghosts_pos(self):
        return [np.array(p) for p in self._ghost_pos]

    @property
    def ghosts_prev_pos(self):
        return [np.array(p) for p in self._ghost_prev]

    @property
    def ghosts_frightened(self):
        return [f and s != EYES for f, s in zip(self._frightened, self.ghost_states)]

    @property
    def ghosts_eyes(self):
        return [s == EYES for s in self.ghost_states]

    def ghost_is_dangerous(self, i: int) -> bool:
        """True for a ghost that kills Pac-Man on contact (not frightened, not eyes)."""
        return self.ghost_states[i] != EYES and not self._frightened[i]

    @property
    def mode(self) -> str:
        return MODE_SCHEDULE[self._mode_index][0]

    @property
    def scatter(self) -> bool:
        return self.mode == SCATTER

    # ------------------------------------------------------------------
    # Movement helpers (Pac-Man's view: walls and the door block)
    # ------------------------------------------------------------------
    def get_new_position(self, position, direction):
        """One cell in `direction`, with the tunnel wrap. Does not check walls."""
        return np.array(self._next[_as_cell(position), direction])

    def is_valid_position(self, position) -> bool:
        return _as_cell(position) in self._open

    def get_valid_directions(self, position):
        cell = _as_cell(position)
        return [d for d in Direction if self._next[cell, d] in self._open]

    def is_tunnel(self, position) -> bool:
        return _as_cell(position) in self._tunnel

    # Tuple versions, for agents that search the maze and need to be fast.
    @property
    def pacman_cell(self) -> tuple[int, int]:
        return self._pac

    @property
    def ghost_cells(self) -> list[tuple[int, int]]:
        return list(self._ghost_pos)

    def next_cell(self, cell, direction) -> tuple[int, int]:
        return self._next[cell, direction]

    def is_open(self, cell) -> bool:
        return cell in self._open

    def distance(self, a, b) -> int:
        """Maze distance for Pac-Man between two open cells (UNREACHABLE otherwise, for
        instance from the house door)."""
        i, j = self._cell_index[a], self._cell_index[b]
        if i < 0 or j < 0:
            return UNREACHABLE
        return int(self._distances[i, j])

    def nearest_food_distance(self, cell=None) -> int:
        """Maze distance from `cell` (default: Pac-Man) to the closest dot or power pellet
        (0 if none is left)."""
        food = self._cell_index[(self.maze == DOT) | (self.maze == POWER_PELLET)]
        if food.size == 0:
            return 0
        return int(self._distances[self._cell_index[cell or self._pac], food].min())

    # ------------------------------------------------------------------
    # One step
    # ------------------------------------------------------------------
    def update(self, action=None):
        """Advance the game by one Pac-Man move.

        `action` is a Direction, its integer value, or None to keep going. Pac-Man turns
        only if the new direction is open; otherwise he keeps his current direction.

        Returns (points, game_over, info), where `points` is the score gained this step
        and `info` lists what happened.
        """
        info = {"dots": 0, "pellets": 0, "ghosts_eaten": 0, "died": False}
        if self.game_over:
            return 0, True, self._finish_info(info)

        score_before = self.score
        self.steps += 1
        self.steps_since_food += 1
        self._pac_prev = self._pac
        self._ghost_prev = list(self._ghost_pos)

        if self.frightened_steps_remaining > 0:
            self.frightened_steps_remaining -= 1
            if self.frightened_steps_remaining == 0:
                self._frightened = [False] * 4

        # 1. Pac-Man moves and eats.
        direction = _as_direction(action)
        if direction is not None and self._next[self._pac, direction] in self._open:
            self.pacman_direction = direction
        nxt = self._next[self._pac, self.pacman_direction]
        if nxt in self._open:
            self._pac = nxt
            self._eat(info)

        if self._check_contacts(info):
            return self._lose_life(score_before, info)
        if self.remaining_dots == 0:
            self.win = True
            self.game_over = True
            return self.score - score_before, True, self._finish_info(info)

        # 2. Timers: scatter/chase (paused while frightened) and house release.
        if self.frightened_steps_remaining == 0:
            self._advance_mode_timer()
        self._update_house()

        # 3. Ghosts move, one cell at a time.
        for i in range(4):
            if self.ghost_states[i] == IN_HOUSE:
                continue
            self._speed_acc[i] += self._ghost_speed(i)
            while self._speed_acc[i] >= 1.0:
                self._speed_acc[i] -= 1.0
                self._move_ghost(i)
                if self._check_contacts(info):
                    return self._lose_life(score_before, info)

        return self.score - score_before, False, self._finish_info(info)

    def _finish_info(self, info):
        info.update(score=self.score, win=self.win, lives=self.lives,
                    remaining_dots=self.remaining_dots)
        return info

    def _lose_life(self, score_before, info):
        info["died"] = True
        self.lives -= 1
        if self.lives <= 0:
            self.game_over = True
        else:
            self._place_actors()
            self._shared_counter_active = True
        return self.score - score_before, self.game_over, self._finish_info(info)

    # ------------------------------------------------------------------
    # Eating and contacts
    # ------------------------------------------------------------------
    def _eat(self, info):
        cell = self.maze[self._pac]
        if cell not in (DOT, POWER_PELLET):
            return
        self.maze[self._pac] = EMPTY
        self.remaining_dots -= 1
        self.steps_since_food = 0
        self._release_timer = 0
        if cell == DOT:
            self.score += DOT_POINTS
            info["dots"] += 1
        else:
            self.score += PELLET_POINTS
            info["pellets"] += 1
            self._frighten()
        self._count_dot_for_house()

    def _frighten(self):
        self.frightened_steps_remaining = FRIGHTENED_STEPS
        self._ghosts_eaten_in_chain = 0
        for i, state in enumerate(self.ghost_states):
            if state == EYES:
                continue
            self._frightened[i] = True
            if state == ACTIVE:
                self._reverse_pending[i] = True

    def _check_contacts(self, info) -> bool:
        """Resolve Pac-Man touching ghosts. Returns True if Pac-Man dies."""
        for i, pos in enumerate(self._ghost_pos):
            if pos != self._pac or self.ghost_states[i] == EYES:
                continue
            if not self._frightened[i]:
                return True
            self.score += GHOST_POINTS[min(self._ghosts_eaten_in_chain, len(GHOST_POINTS) - 1)]
            self._ghosts_eaten_in_chain += 1
            info["ghosts_eaten"] += 1
            self.ghost_states[i] = EYES
            self._frightened[i] = False
            self._reverse_pending[i] = False
        return False

    # ------------------------------------------------------------------
    # Scatter / chase
    # ------------------------------------------------------------------
    def _advance_mode_timer(self):
        duration = MODE_SCHEDULE[self._mode_index][1]
        if duration is None:
            return
        self._mode_timer += 1
        if self._mode_timer >= duration:
            self._mode_index += 1
            self._mode_timer = 0
            for i, state in enumerate(self.ghost_states):
                if state == ACTIVE:
                    self._reverse_pending[i] = True

    # ------------------------------------------------------------------
    # Ghost house
    # ------------------------------------------------------------------
    def _next_in_house(self):
        for i in (1, 2, 3):
            if self.ghost_states[i] == IN_HOUSE:
                return i
        return None

    def _count_dot_for_house(self):
        if self._shared_counter_active:
            self._shared_counter += 1
        else:
            i = self._next_in_house()
            if i is not None:
                self._dot_counters[i] += 1

    def _update_house(self):
        self._release_timer += 1
        i = self._next_in_house()
        if i is None:
            self._shared_counter_active = False
            return
        if self._shared_counter_active:
            ready = self._shared_counter >= SHARED_DOT_LIMITS[i]
            if self._shared_counter >= SHARED_DOT_LIMITS[3]:
                self._shared_counter_active = False
        else:
            ready = self._dot_counters[i] >= PERSONAL_DOT_LIMITS[i]
        if self._release_timer >= RELEASE_TIMEOUT_STEPS:
            ready = True
            self._release_timer = 0
        if ready:
            self.ghost_states[i] = LEAVING

    # ------------------------------------------------------------------
    # Ghost movement
    # ------------------------------------------------------------------
    def _ghost_speed(self, i) -> float:
        if self.ghost_states[i] == EYES:
            return EYES_SPEED
        if self._ghost_pos[i] in self._tunnel:
            return TUNNEL_SPEED
        if self._frightened[i]:
            return FRIGHTENED_SPEED
        return GHOST_SPEED

    def _move_ghost(self, i):
        state = self.ghost_states[i]
        pos = self._ghost_pos[i]
        if state == IN_HOUSE:
            return
        if state == LEAVING:
            if pos[1] != GHOST_DOOR[1]:
                d = Direction.RIGHT if pos[1] < GHOST_DOOR[1] else Direction.LEFT
            else:
                d = Direction.UP
            pos = self._next[pos, d]
            self.ghosts_directions[i] = d
            if pos == HOUSE_EXIT:
                self.ghost_states[i] = ACTIVE
                self.ghosts_directions[i] = Direction.LEFT
                self._reverse_pending[i] = False
            self._ghost_pos[i] = pos
            return
        if state == EYES:
            here = self._eyes_dist[pos]
            for d in PRIORITY:
                n = self._next[pos, d]
                if self._eyes_dist.get(n, here) < here:
                    break
            self.ghosts_directions[i] = d
            self._ghost_pos[i] = n
            if n == HOUSE_CENTER:
                self.ghost_states[i] = LEAVING
                self._speed_acc[i] = 0.0
            return

        d = self._choose_active_direction(i)
        self.ghosts_directions[i] = d
        self._ghost_pos[i] = self._next[pos, d]

    def _choose_active_direction(self, i) -> Direction:
        pos = self._ghost_pos[i]
        current = self.ghosts_directions[i]
        if self._reverse_pending[i]:
            self._reverse_pending[i] = False
            back = OPPOSITE[current]
            if self._next[pos, back] in self._open:
                return back

        options = [d for d in PRIORITY
                   if d != OPPOSITE[current] and self._next[pos, d] in self._open]
        if not options:  # dead end
            return OPPOSITE[current]
        if len(options) == 1:
            return options[0]
        if self._frightened[i]:
            return self.rng.choice(options)

        tr, tc = self._ghost_target(i)
        best, best_dist = options[0], None
        for d in options:  # in PRIORITY order, so ties keep the first
            nr, nc = self._next[pos, d]
            dist = (nr - tr) ** 2 + (nc - tc) ** 2
            if best_dist is None or dist < best_dist:
                best, best_dist = d, dist
        return best

    def _ghost_target(self, i) -> tuple[int, int]:
        if self.mode == SCATTER:
            return self._scatter_corners[i]
        pr, pc = self._pac
        dr, dc = DELTAS[self.pacman_direction]
        if i == 0:  # Blinky: Pac-Man himself.
            return pr, pc
        if i == 1:  # Pinky: four cells ahead of Pac-Man.
            return pr + 4 * dr, pc + 4 * dc
        if i == 2:  # Inky: Blinky's position mirrored through the cell two ahead of Pac-Man.
            mr, mc = pr + 2 * dr, pc + 2 * dc
            br, bc = self._ghost_pos[0]
            return 2 * mr - br, 2 * mc - bc
        # Clyde: chases from more than 8 cells away (straight line), else goes to his corner.
        gr, gc = self._ghost_pos[3]
        if (gr - pr) ** 2 + (gc - pc) ** 2 > 64:
            return pr, pc
        return self._scatter_corners[3]


# ======================================================================
# Drawing and the interactive front-end
# ======================================================================

CELL = 20
HUD_HEIGHT = 40
GHOST_COLORS = ((255, 0, 0), (255, 184, 222), (0, 255, 255), (255, 184, 82))
FRIGHT_BLUE = (33, 33, 222)
FRIGHT_WHITE = (222, 222, 255)
WALL_BLUE = (25, 25, 166)
DOOR_PINK = (255, 184, 222)


def screen_size(state: GameState) -> tuple[int, int]:
    return state.width * CELL, state.height * CELL + HUD_HEIGHT


def draw(surface, state: GameState, frame: int = 0) -> None:
    """Draw the game on a pygame surface. `frame` drives the blinking effects."""
    import pygame

    surface.fill((0, 0, 0))
    half = CELL // 2
    for r in range(state.height):
        for c in range(state.width):
            x, y = c * CELL, r * CELL
            v = state.maze[r, c]
            if (r, c) == GHOST_DOOR:
                pygame.draw.rect(surface, DOOR_PINK, (x, y + half - 2, CELL, 4))
            elif v == WALL:
                pygame.draw.rect(surface, WALL_BLUE, (x, y, CELL, CELL))
            elif v == DOT:
                pygame.draw.circle(surface, (255, 184, 174), (x + half, y + half), 3)
            elif v == POWER_PELLET and (frame // 8) % 2 == 0:
                pygame.draw.circle(surface, (255, 184, 174), (x + half, y + half), 7)

    radius = half - 2
    pr, pc = state._pac
    pygame.draw.circle(surface, (255, 255, 0), (pc * CELL + half, pr * CELL + half), radius)

    flashing = 0 < state.frightened_steps_remaining <= seconds_to_steps(2)
    for i, (gr, gc) in enumerate(state._ghost_pos):
        cx, cy = gc * CELL + half, gr * CELL + half
        if state.ghost_states[i] != EYES:
            if state._frightened[i]:
                color = FRIGHT_WHITE if flashing and (frame // 6) % 2 else FRIGHT_BLUE
            else:
                color = GHOST_COLORS[i]
            pygame.draw.circle(surface, color, (cx, cy), radius)
        for ex in (-4, 4):
            pygame.draw.circle(surface, (255, 255, 255), (cx + ex, cy - 2), 3)
            if state.ghost_states[i] == EYES or not state._frightened[i]:
                dr, dc = DELTAS[state.ghosts_directions[i]]
                pygame.draw.circle(surface, (33, 33, 222), (cx + ex + dc, cy - 2 + dr), 1)

    font = pygame.font.SysFont("Menlo,Consolas,monospace", 18, bold=True)
    y = state.height * CELL + 10
    for k, text in enumerate((f"Score {state.score}", f"Lives {state.lives}",
                              f"Dots {state.remaining_dots}")):
        surface.blit(font.render(text, True, (230, 230, 230)), (10 + k * 125, y))

    if state.game_over:
        big = pygame.font.SysFont("Menlo,Consolas,monospace", 40, bold=True)
        text = "YOU WIN!" if state.win else "GAME OVER"
        color = (255, 255, 0) if state.win else (255, 0, 0)
        overlay = pygame.Surface((surface.get_width(), state.height * CELL), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 170))
        surface.blit(overlay, (0, 0))
        img = big.render(text, True, color)
        surface.blit(img, img.get_rect(center=(surface.get_width() // 2, state.height * CELL // 2)))


class PacmanGame:
    """Window for keyboard play (no agent) or for watching an agent play."""

    FPS = 60

    def __init__(self, use_ai=True, ai_agent=None, maze=None, seed=None):
        import pygame

        pygame.init()
        self.maze = maze
        self.seed = seed
        self.state = GameState(maze=maze, seed=seed)
        self.use_ai = use_ai and ai_agent is not None
        self.ai_agent = ai_agent
        self.screen = pygame.display.set_mode(screen_size(self.state))
        pygame.display.set_caption("Pac-Man")
        self.clock = pygame.time.Clock()
        self.results = []

    def run_evaluation(self, num_episodes=10):
        return self.run(num_episodes)

    def run(self, num_episodes=None):
        """Play until the window closes, or for `num_episodes` games. Returns their results."""
        import pygame

        keys = {pygame.K_UP: Direction.UP, pygame.K_RIGHT: Direction.RIGHT,
                pygame.K_DOWN: Direction.DOWN, pygame.K_LEFT: Direction.LEFT}
        step_time = 1.0 / PACMAN_CELLS_PER_SECOND
        wanted = None
        elapsed = 0.0
        frame = 0
        paused = False
        end_timer = 0.0
        episode = 0
        running = True
        while running:
            dt = self.clock.tick(self.FPS) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_p:
                        paused = not paused
                    elif event.key == pygame.K_r and not self.use_ai:
                        self.state.reset()
                        wanted = None
                    elif event.key in keys:
                        wanted = keys[event.key]
            if paused or not running:
                continue

            if self.state.game_over:
                end_timer += dt
                if end_timer >= 1.5:
                    end_timer = 0.0
                    self.results.append({"win": self.state.win, "score": self.state.score,
                                         "steps": self.state.steps})
                    episode += 1
                    print(f"Game {episode}: {'won' if self.state.win else 'lost'}, "
                          f"score {self.state.score}, {self.state.steps} steps")
                    if num_episodes is not None and episode >= num_episodes:
                        break
                    self.state.reset(None if self.seed is None else self.seed + episode)
                    wanted = None
                    elapsed = 0.0
            else:
                elapsed += dt
                while elapsed >= step_time and not self.state.game_over:
                    elapsed -= step_time
                    action = wanted
                    if self.use_ai:
                        action = self.ai_agent.get_action(None, self.state)
                    self.state.update(action)

            frame += 1
            draw(self.screen, self.state, frame)
            pygame.display.flip()
        pygame.quit()
        return self.results
