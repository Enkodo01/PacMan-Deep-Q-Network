"""The two baselines that use no neural network: a hand-written rule-based agent and
tabular Q-learning. Both act through get_action(None, game) like the other agents."""

import pickle
import random
from collections import defaultdict, deque

import numpy as np

from game import DOT, EYES, HOUSE_EXIT, IN_HOUSE, POWER_PELLET, UNREACHABLE, WALL, Direction

ACTION_SIZE = 4

_BFS_MOVES = [(-1, 0, Direction.UP.value), (0, 1, Direction.RIGHT.value),
              (1, 0, Direction.DOWN.value), (0, -1, Direction.LEFT.value)]


def _bfs_nearest(maze, start, predicate):
    """Closest cell satisfying predicate. Returns (first_step_dir, distance, (r, c)) or (-1, -1, None)."""
    h, w = maze.shape
    queue = deque([(start, -1, 0)])
    seen = {start}
    while queue:
        (r, c), first_dir, dist = queue.popleft()
        if (r, c) != start and predicate(r, c):
            return first_dir, dist, (r, c)
        for dr, dc, di in _BFS_MOVES:
            nr = r + dr
            nc = (c + dc) % w  # tunnel-aware wrap
            if not (0 <= nr < h):
                continue
            if maze[nr, nc] == WALL or (nr, nc) in seen:
                continue
            seen.add((nr, nc))
            queue.append(((nr, nc), di if first_dir == -1 else first_dir, dist + 1))
    return -1, -1, None


# ----------------------------------------------------------------------
# Rule-based baseline
# ----------------------------------------------------------------------

class RuleBasedAgent:
    """Hand-written agent: flee danger, hunt frightened ghosts, otherwise eat the closest pellet."""

    DANGER_RADIUS = 4
    HUNT_RADIUS = 8

    def get_action(self, state_map=None, game_state_obj=None):
        if game_state_obj is None:
            return random.randrange(ACTION_SIZE)

        gs = game_state_obj
        pac = gs.pacman_pos
        valid_dirs = gs.get_valid_directions(pac)
        if not valid_dirs:
            return random.randrange(ACTION_SIZE)

        threat = None  # (distance, position)
        prey = None
        for i, gpos in enumerate(gs.ghosts_pos):
            if gs.ghost_states[i] in (IN_HOUSE, EYES):
                continue  # harmless: shut in the house, or eyes going back to it
            d = abs(int(gpos[0]) - int(pac[0])) + abs(int(gpos[1]) - int(pac[1]))
            if gs.ghosts_frightened[i]:
                if prey is None or d < prey[0]:
                    prey = (d, gpos)
            else:
                if threat is None or d < threat[0]:
                    threat = (d, gpos)

        if threat is not None and threat[0] <= self.DANGER_RADIUS:
            return self._move_away_from(pac, threat[1], valid_dirs, gs).value

        if prey is not None and prey[0] <= self.HUNT_RADIUS:
            return self._move_toward(pac, prey[1], valid_dirs, gs).value

        # Head for the closest power pellet, otherwise the closest dot.
        start = (int(pac[0]), int(pac[1]))
        for target_value in (POWER_PELLET, DOT):
            first_dir, _, _ = _bfs_nearest(gs.maze, start, lambda r, c: gs.maze[r, c] == target_value)
            if first_dir >= 0:
                return first_dir

        return random.choice(valid_dirs).value

    @staticmethod
    def _move_toward(start, target, valid_dirs, gs):
        return min(
            valid_dirs,
            key=lambda d: abs(gs.get_new_position(start, d)[0] - target[0])
            + abs(gs.get_new_position(start, d)[1] - target[1]),
        )

    @staticmethod
    def _move_away_from(start, target, valid_dirs, gs):
        return max(
            valid_dirs,
            key=lambda d: abs(gs.get_new_position(start, d)[0] - target[0])
            + abs(gs.get_new_position(start, d)[1] - target[1]),
        )


# ----------------------------------------------------------------------
# Tabular Q-learning baseline
# ----------------------------------------------------------------------

DANGER_BUCKETS = (1, 3, 6)  # maze distance from a neighbouring cell to the closest dangerous ghost
PREY_RANGE = 6              # a frightened ghost this close to a neighbouring cell counts as prey


def _bucket(distance: int, edges) -> int:
    for k, edge in enumerate(edges):
        if distance <= edge:
            return k
    return len(edges)


class QLearningAgent:
    """Tabular Q-learning over a small hand-made view of the game.

    The full game has far too many states for a table, so the state is, for each of the
    four moves: whether it is open, how close the closest dangerous ghost is to the cell
    it leads to (4 buckets), and whether a frightened ghost is close to that cell; plus
    the move that starts a shortest path to the closest food. All distances are maze
    distances. Only open moves are ever chosen.
    """

    def __init__(self, action_size=ACTION_SIZE, learning_rate=0.1, gamma=0.95):
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = 0.0
        self.q_table = defaultdict(lambda: np.zeros(action_size, dtype=np.float32))

    def state(self, game) -> tuple:
        pac = game.pacman_cell
        dangerous, prey = [], []
        for i, cell in enumerate(game.ghost_cells):
            if game.ghost_states[i] in (IN_HOUSE, EYES):
                continue
            if not game.is_open(cell):
                cell = HOUSE_EXIT  # on the door, on its way out
            (dangerous if game.ghost_is_dangerous(i) else prey).append(cell)

        features, food_move, food_best = [], -1, UNREACHABLE
        for d in Direction:
            n = game.next_cell(pac, d)
            if not game.is_open(n):
                features.append((0, 0, 0))
                continue
            danger = min((game.distance(n, g) for g in dangerous), default=UNREACHABLE)
            near_prey = any(game.distance(n, g) <= PREY_RANGE for g in prey)
            features.append((1, _bucket(danger, DANGER_BUCKETS), int(near_prey)))
            food = game.nearest_food_distance(n)
            if food < food_best:
                food_best, food_move = food, d.value
        return tuple(features) + (food_move,)

    def valid_actions(self, game) -> list:
        pac = game.pacman_cell
        return [d.value for d in Direction if game.is_open(game.next_cell(pac, d))]

    def get_action(self, state_map=None, game_state_obj=None):
        game = game_state_obj
        valid = self.valid_actions(game) or list(range(self.action_size))
        if random.random() < self.epsilon:
            return random.choice(valid)
        q = self.q_table[self.state(game)]
        best = max(q[a] for a in valid)
        return random.choice([a for a in valid if q[a] == best])

    def learn(self, state, action, reward, next_state, next_valid, done):
        """One tabular update; `next_valid` are the open moves from `next_state`."""
        target = reward
        if not done:
            q_next = self.q_table[next_state]
            target += self.gamma * max(q_next[a] for a in next_valid)
        q = self.q_table[state]
        q[action] += self.learning_rate * (target - q[action])

    def save(self, filepath):
        with open(filepath, "wb") as f:
            pickle.dump({"q_table": dict(self.q_table), "learning_rate": self.learning_rate,
                         "gamma": self.gamma}, f)

    def load(self, filepath):
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.q_table = defaultdict(lambda: np.zeros(self.action_size, dtype=np.float32))
        self.q_table.update(data["q_table"])
        self.learning_rate = data.get("learning_rate", self.learning_rate)
        self.gamma = data.get("gamma", self.gamma)
