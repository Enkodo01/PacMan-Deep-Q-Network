"""Deep Q-network for Pac-Man: state encoding, rewards, network, replay memory, agent.

State: 12 planes of 22 x 19 cells.

    0 walls             3 Pac-Man                 5 dangerous ghosts    7 frightened ghosts
    1 dots              4 cell behind Pac-Man     6 cells behind them   8 cells behind them
    2 power pellets     9 frightened time left (constant plane, in [0, 1])
                       10 scatter mode (plane of ones) or chase mode (plane of zeros)
                       11 steps since Pac-Man last ate, over STEPS_WITHOUT_FOOD (in [0, 1])

"Cell behind" is the cell opposite to the current direction. Ghosts never turn back on
their own, so it tells where they go next. Eyes are left out: they cannot hurt Pac-Man.

Planes 0 to 8 are binary and are stored with np.packbits (471 bytes per state); planes 9
to 11 are stored as three floats.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from game import DOT, EYES, FRIGHTENED_STEPS, OPPOSITE, POWER_PELLET, WALL

HEIGHT, WIDTH = 22, 19
BINARY_PLANES = 9
NUM_SCALARS = 3
NUM_PLANES = BINARY_PLANES + NUM_SCALARS
PACKED_BYTES = (BINARY_PLANES * HEIGHT * WIDTH + 7) // 8
NUM_ACTIONS = 4

# --- Rewards -----------------------------------------------------------------
# The goal is first to clear the level, then to score as much as possible. Most of the
# score comes from frightened ghosts (200, 400, 800, 1600), so the reward follows the
# game's points, scaled down, with a bonus for clearing the level and a penalty for dying.
POINTS_SCALE = 1 / 20     # dot 0.5, power pellet 2.5, ghosts 10, 20, 40, 80
REWARD_WIN = 50.0
REWARD_DEATH = -25.0      # terminal for the TD target; the game goes on with the next life
REWARD_STEP = -0.01
# Starving: going this many steps without eating ends the episode, as a terminal transition
# with the death penalty. Without it, the agent learns to hide in the tunnel, where the
# ghosts are slow: the small per-step costs of hiding add up to less than a likely death.
# Plane 11 shows the time since the last meal, so the agent can see this coming.
STEPS_WITHOUT_FOOD = 300

# Potential-based shaping (Ng, Harada and Russell, 1999): each step also earns
# gamma * phi(s') - phi(s), with phi growing as Pac-Man gets closer to the nearest food
# and phi = 0 after a terminal transition. It does not change which policy is optimal,
# but it tells the agent at every step whether it is heading for food, which the plain
# rewards only do when a dot is eaten. Moving one cell closer earns about 0.1; standing
# still or going round in circles costs up to (1 - gamma) * SHAPING_SCALE per step.
SHAPING_SCALE = 4.0
SHAPING_RANGE = 40        # maze distances are capped here (the longest is 34)


def potential(game, scale: float = SHAPING_SCALE) -> float:
    d = min(game.nearest_food_distance(), SHAPING_RANGE)
    return scale * (1.0 - d / SHAPING_RANGE)


def reward(points: int, info: dict, death: float = REWARD_DEATH) -> float:
    r = REWARD_STEP + POINTS_SCALE * points
    if info["died"]:
        r += death
    if info["win"]:
        r += REWARD_WIN
    return r


# --- Encoding ------------------------------------------------------------------

def encode(game) -> tuple[np.ndarray, np.ndarray]:
    """Return (packed binary planes as uint8[PACKED_BYTES], scalars as float32[NUM_SCALARS])."""
    planes = np.zeros((BINARY_PLANES, HEIGHT, WIDTH), dtype=bool)
    maze = game.maze
    planes[0] = maze == WALL
    planes[1] = maze == DOT
    planes[2] = maze == POWER_PELLET
    pac = game.pacman_cell
    planes[3][pac] = True
    planes[4][game.next_cell(pac, OPPOSITE[game.pacman_direction])] = True
    for i, cell in enumerate(game.ghost_cells):
        if game.ghost_states[i] == EYES:
            continue
        base = 5 if game.ghost_is_dangerous(i) else 7
        planes[base][cell] = True
        planes[base + 1][game.next_cell(cell, OPPOSITE[game.ghosts_directions[i]])] = True
    scalars = np.array([game.frightened_steps_remaining / FRIGHTENED_STEPS,
                        1.0 if game.scatter else 0.0,
                        min(game.steps_since_food, STEPS_WITHOUT_FOOD) / STEPS_WITHOUT_FOOD],
                       dtype=np.float32)
    return np.packbits(planes), scalars


_BIT_MASKS = None


def unpack(packed: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
    """(B, PACKED_BYTES) uint8 and (B, NUM_SCALARS) float, on any device -> (B, NUM_PLANES, 22, 19)."""
    global _BIT_MASKS
    if _BIT_MASKS is None or _BIT_MASKS.device != packed.device:
        _BIT_MASKS = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8,
                                  device=packed.device)
    b = packed.shape[0]
    bits = (packed.unsqueeze(-1) & _BIT_MASKS) != 0
    bits = bits.reshape(b, -1)[:, :BINARY_PLANES * HEIGHT * WIDTH]
    bits = bits.reshape(b, BINARY_PLANES, HEIGHT, WIDTH).float()
    extra = scalars.reshape(b, NUM_SCALARS, 1, 1).expand(b, NUM_SCALARS, HEIGHT, WIDTH)
    return torch.cat([bits, extra], dim=1)


# --- Network --------------------------------------------------------------------

class QNetwork(nn.Module):
    """Stride-1 convolutions (no pooling, so positions stay exact), a 1x1 convolution to
    shrink the channels, one dense layer, and a dueling head."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(NUM_PLANES, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 16, 1), nn.ReLU(),
        )
        self.dense = nn.Linear(16 * HEIGHT * WIDTH, hidden)
        self.value = nn.Linear(hidden, 1)
        self.advantage = nn.Linear(hidden, NUM_ACTIONS)

    def forward(self, x):
        h = F.relu(self.dense(self.convs(x).flatten(1)))
        a = self.advantage(h)
        return self.value(h) + a - a.mean(dim=1, keepdim=True)


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --- Prioritized replay ---------------------------------------------------------

class SumTree:
    """Binary sum tree in one numpy array, updated and searched for a whole batch at once."""

    def __init__(self, capacity: int):
        self.leaves = 1 << max(1, (capacity - 1).bit_length())
        self.depth = self.leaves.bit_length() - 1
        self.tree = np.zeros(2 * self.leaves, dtype=np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def get(self, idx):
        return self.tree[idx + self.leaves]

    def update(self, idx: np.ndarray, values: np.ndarray) -> None:
        pos = np.asarray(idx) + self.leaves
        self.tree[pos] = values
        pos = np.unique(pos // 2)
        while True:
            self.tree[pos] = self.tree[2 * pos] + self.tree[2 * pos + 1]
            if pos[0] == 1:
                break
            pos = np.unique(pos // 2)

    def find(self, u: np.ndarray) -> np.ndarray:
        """Leaf index for each cumulative value u in [0, total)."""
        idx = np.ones(len(u), dtype=np.int64)
        u = u.copy()
        for _ in range(self.depth):
            left = 2 * idx
            left_sum = self.tree[left]
            go_right = u >= left_sum
            u -= left_sum * go_right
            idx = left + go_right
        return idx - self.leaves


class ReplayMemory:
    """n-step transitions (s, a, R, s', discount) with proportional prioritization.

    `discount` is gamma**k for a return over k steps, or 0 when the return ends on a
    terminal transition (a death, starving, or the end of the game).

    Demonstrations (DQfD) are added first and then frozen with `freeze_demos()`: they stay
    at the start of the memory for good, while the agent's own transitions cycle through
    the rest. Demonstrations get `demo_bonus` added to their priority, as in the paper.
    """

    def __init__(self, capacity: int, alpha: float = 0.6, eps: float = 1e-3,
                 demo_bonus: float = 1.0, seed: int = 0):
        self.capacity = capacity
        self.alpha = alpha
        self.eps = eps
        self.demo_bonus = demo_bonus
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros((capacity, PACKED_BYTES), dtype=np.uint8)
        self.state_scalars = np.zeros((capacity, NUM_SCALARS), dtype=np.float32)
        self.next_state = np.zeros((capacity, PACKED_BYTES), dtype=np.uint8)
        self.next_scalars = np.zeros((capacity, NUM_SCALARS), dtype=np.float32)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.ret = np.zeros(capacity, dtype=np.float32)
        self.discount = np.zeros(capacity, dtype=np.float32)
        self.is_demo = np.zeros(capacity, dtype=bool)
        self.tree = SumTree(capacity)
        self.max_priority = 1.0
        self.pos = 0
        self.size = 0
        self.n_demos = 0

    def __len__(self):
        return self.size

    def add(self, s, s_scal, a, ret, s2, s2_scal, discount, demo: bool = False) -> None:
        i = self.pos
        self.state[i], self.state_scalars[i] = s, s_scal
        self.next_state[i], self.next_scalars[i] = s2, s2_scal
        self.action[i], self.ret[i], self.discount[i] = a, ret, discount
        self.is_demo[i] = demo
        self.tree.update(np.array([i]), np.array([self.max_priority ** self.alpha]))
        self.pos = i + 1 if i + 1 < self.capacity else self.n_demos
        self.size = min(self.size + 1, self.capacity)

    def freeze_demos(self) -> None:
        """Keep everything added so far (the demonstrations) out of the circular part."""
        if self.size >= self.capacity:
            raise ValueError("the demonstrations fill the whole memory")
        self.n_demos = self.size

    def sample(self, batch_size: int, beta: float):
        total = self.tree.total
        u = (np.arange(batch_size) + self.rng.random(batch_size)) * (total / batch_size)
        idx = np.clip(self.tree.find(np.minimum(u, np.nextafter(total, 0))), 0, self.size - 1)
        probs = self.tree.get(idx) / total
        weights = (self.size * np.maximum(probs, 1e-12)) ** (-beta)
        weights /= weights.max()
        batch = (self.state[idx], self.state_scalars[idx], self.action[idx], self.ret[idx],
                 self.next_state[idx], self.next_scalars[idx], self.discount[idx],
                 self.is_demo[idx])
        return idx, batch, weights.astype(np.float32)

    def update_priorities(self, idx: np.ndarray, td_abs: np.ndarray) -> None:
        priorities = td_abs + self.eps + self.demo_bonus * self.is_demo[idx]
        self.max_priority = max(self.max_priority, float(priorities.max()))
        self.tree.update(idx, priorities ** self.alpha)


# --- Agent for play, evaluation and the benchmark -------------------------------

class DQNAgent:
    """Greedy player around a trained QNetwork."""

    def __init__(self, path: str | None = None, device: torch.device | None = None):
        self.device = device or default_device()
        self.model = QNetwork().to(self.device)
        self.model.eval()
        self.epsilon = 0.0
        if path:
            self.load(path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
        self.model.eval()

    @torch.no_grad()
    def get_action(self, state_map=None, game=None) -> int:
        packed, scalars = encode(game)
        x = unpack(torch.from_numpy(packed[None]).to(self.device),
                   torch.from_numpy(scalars[None]).to(self.device))
        return int(self.model(x).argmax(dim=1).item())


@torch.no_grad()
def greedy_actions(model, device, packed: np.ndarray, scalars: np.ndarray) -> np.ndarray:
    x = unpack(torch.from_numpy(packed).to(device), torch.from_numpy(scalars).to(device))
    return model(x).argmax(dim=1).cpu().numpy()


def valid_action_values(game) -> list[int]:
    return [d.value for d in game.get_valid_directions(game.pacman_cell)]

