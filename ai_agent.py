import math
import pickle
import random
from collections import defaultdict, deque, namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from game import DOT, EYES, IN_HOUSE, POWER_PELLET, WALL, Direction

MAZE_HEIGHT = 22
MAZE_WIDTH = 19
NUM_FULL_MAP_CHANNELS = 6
ACTION_SIZE = 4

Experience = namedtuple("Experience", ["state", "action", "reward", "next_state", "done"])


# ----------------------------------------------------------------------
# Prioritized experience replay (Schaul et al., 2016)
# ----------------------------------------------------------------------

class SumTree:
    """Binary segment tree storing priority^alpha at the leaves."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.write_ptr = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left, right = 2 * idx + 1, 2 * idx + 2
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        return self._retrieve(right, s - self.tree[left])

    def total_priority(self):
        return self.tree[0]

    def add(self, priority):
        tree_idx = self.write_ptr + self.capacity - 1
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        self._propagate(tree_idx, change)
        self.write_ptr = (self.write_ptr + 1) % self.capacity
        if self.n_entries < self.capacity:
            self.n_entries += 1
        return tree_idx

    def update(self, tree_idx, priority):
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        self._propagate(tree_idx, change)

    def get_leaf(self, s):
        tree_idx = self._retrieve(0, s)
        data_idx = tree_idx - self.capacity + 1
        return tree_idx, self.tree[tree_idx], data_idx


class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6, beta_start=0.4, beta_frames=100000, epsilon_per=0.01):
        self.sum_tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta_start
        self.beta_increment = (1.0 - beta_start) / beta_frames
        self.epsilon = epsilon_per
        self.max_priority = 1.0
        self.data_buffer = [None] * capacity

    def add(self, experience):
        self.sum_tree.add(self.max_priority ** self.alpha)
        slot = (self.sum_tree.write_ptr - 1) % self.capacity
        self.data_buffer[slot] = experience

    def sample(self, batch_size):
        if self.sum_tree.n_entries < batch_size:
            return [], [], torch.empty(0)
        total = self.sum_tree.total_priority()
        if total == 0:
            return [], [], torch.empty(0)

        segment = total / batch_size
        self.beta = min(1.0, self.beta + self.beta_increment)
        n = self.sum_tree.n_entries
        indices, experiences = [], []
        weights = np.zeros(batch_size, dtype=np.float32)

        for i in range(batch_size):
            s = random.uniform(segment * i, segment * (i + 1))
            tree_idx, priority_alpha, data_idx = self.sum_tree.get_leaf(s)
            indices.append(tree_idx)
            experiences.append(self.data_buffer[data_idx])
            prob = priority_alpha / total
            weights[i] = (n * prob) ** (-self.beta) if prob > 0 else 0.0

        if weights.max() > 0:
            weights /= weights.max()
        return indices, experiences, torch.from_numpy(weights).float()

    def update_priorities(self, tree_indices, td_errors_abs):
        priorities = (td_errors_abs + self.epsilon) ** self.alpha
        for idx, p in zip(tree_indices, priorities):
            self.sum_tree.update(idx, p)
            unscaled = p ** (1.0 / self.alpha) if self.alpha != 0 else 1.0
            self.max_priority = max(self.max_priority, unscaled)

    def __len__(self):
        return self.sum_tree.n_entries


# ----------------------------------------------------------------------
# DQN agent
# ----------------------------------------------------------------------

class QNetwork(nn.Module):
    """Small CNN that consumes a (channels, H, W) maze state."""

    def __init__(self, input_channels=NUM_FULL_MAP_CHANNELS,
                 input_height=MAZE_HEIGHT, input_width=MAZE_WIDTH,
                 action_size=ACTION_SIZE):
        super().__init__()
        self.input_channels = input_channels
        self.input_height = input_height
        self.input_width = input_width

        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=5, stride=1, padding=2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(self._infer_flat_size(), 512)
        self.output_layer = nn.Linear(512, action_size)

    def _features(self, x):
        x = F.relu(self.pool1(self.conv1(x)))
        x = F.relu(self.pool2(self.conv2(x)))
        return x

    def _infer_flat_size(self):
        dummy = torch.zeros(1, self.input_channels, self.input_height, self.input_width)
        return int(np.prod(self._features(dummy).shape[1:]))

    def forward(self, x):
        x = self._features(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.output_layer(x)


class DQNAgent:
    """Double-DQN with prioritized replay and a small CNN backbone."""

    def __init__(self, action_size=ACTION_SIZE):
        self.action_size = action_size

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        print(f"DQNAgent device: {self.device}")

        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9999
        self.learning_rate = 0.00025
        self.batch_size = 32
        self.target_update_freq = 1000
        self.learn_every = 4

        per_alpha = 0.6
        per_beta_start = 0.4
        # Anneal beta over a budget of learning steps, not game frames.
        per_beta_steps = 1_000_000 / self.learn_every

        self.model = QNetwork(action_size=action_size).to(self.device)
        self.target_model = QNetwork(action_size=action_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.update_target_model()
        self.target_model.eval()

        self.memory_size = 50000
        self.memory = PrioritizedReplayBuffer(
            self.memory_size,
            alpha=per_alpha,
            beta_start=per_beta_start,
            beta_frames=per_beta_steps,
        )

        self.game_steps_counter = 0
        self.learn_calls_counter = 0

    def remember(self, state, action, reward, next_state, done):
        self.memory.add(Experience(
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            bool(done),
        ))

    def get_action(self, state_map, game_state_obj=None):
        if random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        state = torch.from_numpy(state_map).float().unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            q_values = self.model(state)
        self.model.train()
        return int(torch.argmax(q_values, dim=1).item())

    def learn(self, state=None, action=None, reward=None, next_state=None, done=None):
        if state is not None:
            self.remember(state, action, reward, next_state, done)

        self.game_steps_counter += 1
        if len(self.memory) < self.batch_size or self.game_steps_counter % self.learn_every != 0:
            return

        self.learn_calls_counter += 1
        indices, experiences, is_weights = self.memory.sample(self.batch_size)
        if not experiences:
            return

        is_weights = is_weights.to(self.device)
        states = torch.from_numpy(np.array([e.state for e in experiences])).float().to(self.device)
        next_states = torch.from_numpy(np.array([e.next_state for e in experiences])).float().to(self.device)
        actions = torch.from_numpy(np.vstack([e.action for e in experiences])).long().to(self.device)
        rewards = torch.from_numpy(np.vstack([e.reward for e in experiences])).float().to(self.device)
        dones = torch.from_numpy(np.vstack([e.done for e in experiences]).astype(np.uint8)).float().to(self.device)

        # Double-DQN target: pick the next action with the online net, score with the target net.
        with torch.no_grad():
            next_actions = self.model(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_model(next_states).gather(1, next_actions)
            target_q = rewards + self.gamma * next_q * (1 - dones)

        current_q = self.model(states).gather(1, actions)
        td_errors = torch.abs(target_q - current_q).detach().cpu().numpy().flatten()
        self.memory.update_priorities(indices, td_errors)

        loss = (is_weights * F.smooth_l1_loss(current_q, target_q, reduction="none")).mean()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        if self.learn_calls_counter % self.target_update_freq == 0:
            self.update_target_model()
        self._decay_epsilon()

    def update_target_model(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def _decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath):
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "target_model_state_dict": self.target_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "game_steps_counter": self.game_steps_counter,
            "learn_calls_counter": self.learn_calls_counter,
            "per_beta": self.memory.beta,
        }, filepath)

    def load(self, filepath):
        try:
            ckpt = torch.load(filepath, map_location=self.device, weights_only=True)
        except FileNotFoundError:
            print(f"DQN model file not found: {filepath}")
            return
        except Exception as e:
            print(f"Failed to load {filepath}: {e}")
            return

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.target_model.load_state_dict(ckpt["target_model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.epsilon = ckpt.get("epsilon", self.epsilon_min)
        self.game_steps_counter = ckpt.get("game_steps_counter", 0)
        self.learn_calls_counter = ckpt.get("learn_calls_counter", 0)
        self.memory.beta = ckpt.get("per_beta", self.memory.beta)

        self.model.to(self.device)
        self.target_model.to(self.device)
        self.model.train()
        self.target_model.eval()
        print(f"DQN loaded from {filepath}. epsilon={self.epsilon:.4f}, beta={self.memory.beta:.4f}")


# ----------------------------------------------------------------------
# BFS shared by the baselines
# ----------------------------------------------------------------------

# (dr, dc, direction-index matching Direction enum values)
_BFS_MOVES = [
    (-1, 0, Direction.UP.value),
    (0, 1, Direction.RIGHT.value),
    (1, 0, Direction.DOWN.value),
    (0, -1, Direction.LEFT.value),
]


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

class QLearningAgent:
    """Tabular Q-learning over a hand-crafted compact state.

    The state space of the full game is way too large for a Q-table, so we bucket
    the rich GameState into a small tuple: per-ghost direction/distance bucket,
    which adjacent cells are walls / food / power, and direction + distance bucket
    to the closest dot and power pellet (via BFS).
    """

    def __init__(self, action_size=ACTION_SIZE):
        self.action_size = action_size
        self.learning_rate = 0.05
        self.gamma = 0.98
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.999
        self.q_table = defaultdict(lambda: np.zeros(action_size, dtype=np.float32))

    @staticmethod
    def _bucket_dist(d):
        if d <= 2:
            return 0
        if d <= 5:
            return 1
        if d <= 10:
            return 2
        return 3

    @staticmethod
    def _relative_dir(dy, dx):
        if dy == 0 and dx == 0:
            return 5  # same cell
        angle = math.atan2(-dy, dx)  # invert Y because rows grow downward
        if -math.pi / 4 <= angle < math.pi / 4:
            return Direction.RIGHT.value
        if math.pi / 4 <= angle < 3 * math.pi / 4:
            return Direction.UP.value
        if -3 * math.pi / 4 <= angle < -math.pi / 4:
            return Direction.DOWN.value
        return Direction.LEFT.value

    def _simplify_state(self, gs):
        if gs is None:
            return None
        pac = gs.pacman_pos

        ghost_features = []
        for i, gpos in enumerate(gs.ghosts_pos):
            dy, dx = int(gpos[0]) - int(pac[0]), int(gpos[1]) - int(pac[1])
            ghost_features.append((
                self._relative_dir(dy, dx),
                self._bucket_dist(abs(dy) + abs(dx)),
                int(gs.ghosts_frightened[i]),
                gs.ghosts_directions[i].value,
            ))

        walls, food, power = [], [], []
        for d in Direction:
            nr, nc = gs.get_new_position(pac, d)
            r, c = int(nr), int(nc)
            if 0 <= r < gs.maze.shape[0] and 0 <= c < gs.maze.shape[1]:
                walls.append(int(gs.maze[r, c] != WALL))
                food.append(int(gs.maze[r, c] == DOT))
                power.append(int(gs.maze[r, c] == POWER_PELLET))
            else:
                walls.append(0)
                food.append(0)
                power.append(0)

        start = (int(pac[0]), int(pac[1]))
        dot_dir, dot_dist = self._bfs_target(gs, start, DOT) if gs.remaining_dots > 0 else (-1, 3)
        pow_dir, pow_dist = self._bfs_target(gs, start, POWER_PELLET) if np.any(gs.maze == POWER_PELLET) else (-1, 3)

        return (
            tuple(sorted(ghost_features)),
            tuple(walls), tuple(food), tuple(power),
            dot_dir, dot_dist,
            pow_dir, pow_dist,
        )

    def _bfs_target(self, gs, start, target_value):
        first_dir, dist, _ = _bfs_nearest(
            gs.maze, start, lambda r, c, t=target_value: gs.maze[r, c] == t
        )
        if first_dir < 0:
            return -1, 3
        return first_dir, self._bucket_dist(dist)

    def get_action(self, state_map=None, game_state_obj=None):
        state = self._simplify_state(game_state_obj)
        if state is None or random.random() <= self.epsilon:
            if game_state_obj is not None:
                valid = [d.value for d in game_state_obj.get_valid_directions(game_state_obj.pacman_pos)]
                if valid:
                    return random.choice(valid)
            return random.randrange(self.action_size)

        q = self.q_table[state]
        best = np.flatnonzero(q == q.max())
        return int(random.choice(best))

    def learn(self, state, action, reward, next_state, done):
        """Tabular Q update. `state` and `next_state` must be simplified tuples."""
        if state is None or next_state is None:
            return
        td_target = reward + self.gamma * float(np.max(self.q_table[next_state])) * (1 - int(done))
        current = self.q_table[state][action]
        self.q_table[state][action] = current + self.learning_rate * (td_target - current)

    def _decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, filepath):
        try:
            with open(filepath, "wb") as f:
                pickle.dump({"q_table": dict(self.q_table), "epsilon": self.epsilon}, f)
        except Exception as e:
            print(f"Failed to save QLearningAgent: {e}")

    def load(self, filepath):
        try:
            with open(filepath, "rb") as f:
                data = pickle.load(f)
        except FileNotFoundError:
            print(f"QL model file not found: {filepath}")
            return
        except Exception as e:
            print(f"Failed to load QL model {filepath}: {e}")
            return
        self.q_table = defaultdict(lambda: np.zeros(self.action_size, dtype=np.float32))
        self.q_table.update(data["q_table"])
        self.epsilon = data.get("epsilon", self.epsilon_min)
        print(f"QL loaded from {filepath}. epsilon={self.epsilon:.4f}, |Q|={len(self.q_table)}")
