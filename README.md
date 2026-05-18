# Pac-Man RL

A small Pac-Man clone written in Python (Pygame for the rendering) with three
agents to play it: a Double-DQN with a convolutional backbone and prioritized
experience replay, a tabular Q-learning baseline, and a hand-written
rule-based agent for comparison.

The point of the project is the RL side: training the DQN end-to-end from raw
maze states and seeing it learn to clear the level. The game itself is
intentionally faithful to the original (four ghosts with their classic
personalities, side tunnel, frightened mode after a power pellet, etc.) so the
environment isn't trivial.

## Demo

| DQN (CNN, Double-DQN, PER) | Tabular Q-learning | Rule-based baseline |
|----------------------------|---------------------|----------------------|
| ![DQN agent](docs/dqn.gif) | ![Q-Learning agent](docs/qlearning.gif) | ![Rule-based agent](docs/rulebased.gif) |

## Repository layout

- `game.py` — `GameState` (headless simulation) and `PacmanGame` (Pygame front-end).
- `ai_agent.py` — `DQNAgent`, `QLearningAgent`, `RuleBasedAgent`, plus the
  prioritized replay buffer (`SumTree` + `PrioritizedReplayBuffer`) and the CNN
  `QNetwork`.
- `main.py` — CLI entry point: play, train (single-process or multi-process),
  evaluate.
- `map.py` — script that builds an alternative maze layout and saves it as
  `.npy` so you can pass it to `--eval_map`.
- `models/` — trained model checkpoints (only `dqn_agent_best.pth` is shipped).
- `maps/` — extra mazes.

## Requirements

Python 3.9+ and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

The DQN uses MPS on Apple Silicon, CUDA if available, otherwise CPU.

## Usage

```bash
# Play yourself
python main.py --mode play

# Train DQN from scratch
python main.py --mode train_dqn --episodes 2000

# Same, but show the game while training (slower)
python main.py --mode train_dqn --episodes 2000 --render --speed 5

# Multi-process DQN training
python main.py --mode train_dqn_parallel --workers 4 --experiences 1000000

# Fine-tune from a checkpoint
python main.py --mode train_dqn --episodes 500 --model models/dqn_agent_best.pth \
    --ft_lr 1e-4 --ft_epsilon_start 0.1

# Evaluate
python main.py --mode evaluate --agent dqn --model models/dqn_agent_best.pth --episodes 5
python main.py --mode evaluate --agent rule --episodes 5
python main.py --mode evaluate --agent qlearning --model models/qlearning_agent_final.pkl

# Evaluate on a custom map
python map.py                                # writes maps/test1.npy
python main.py --mode evaluate --agent dqn --model models/dqn_agent_best.pth \
    --eval_map maps/test1.npy
```

## Game

- 22 × 19 maze; cells encode `0=wall`, `1=dot`, `2=empty`, `3=power pellet`.
- Pac-Man spawns just below the ghost house. Three ghosts wait inside, Blinky
  stands at the door.
- Horizontal wrap-around on the middle row (the tunnel).
- Frightened mode for ~8 s after a power pellet; ghosts reverse direction when
  it starts, as in the original.

### Ghost personalities

| Ghost  | Target                                                                |
|--------|----------------------------------------------------------------------|
| Blinky | Pac-Man's current tile                                                |
| Pinky  | 4 tiles ahead of Pac-Man's current direction                          |
| Inky   | Vector from Blinky reflected through (Pac-Man + 2 ahead)             |
| Clyde  | Pac-Man's tile when far away (>8 tiles), bottom-left corner otherwise |

Each ghost picks the valid move (excluding reversal) minimising the
straight-line distance to its target, with the classic `UP > LEFT > DOWN > RIGHT`
tie-break.

## Reinforcement learning

**State (DQN):** a `(6, 22, 19)` tensor with one channel each for walls, dots,
power pellets, Pac-Man, frightened ghosts and normal ghosts. The CNN backbone
is two conv layers (32 + 64 filters) with max-pooling, followed by a 512-unit
fully-connected layer and a 4-way head (one Q-value per action).

**State (tabular Q-learning):** a hand-crafted tuple — per-ghost
`(direction-bucket, distance-bucket, frightened, current-direction)`, the
walls/food/power flags of the four adjacent cells, and the BFS direction +
bucketed distance to the closest dot and power pellet.

**Training tricks for DQN:**

- Prioritized experience replay (proportional, Schaul et al. 2016).
- Double-DQN target: action chosen with the online net, scored with the target net.
- Huber loss (`smooth_l1_loss`) weighted by the PER importance-sampling weights.
- Gradient clipping (max norm 1.0) and target-net sync every 1000 learn calls.

**Reward shaping:** `+10` per dot (with a bonus for the last few to discourage
stragglers), `+50` per power pellet, `+200` per frightened ghost eaten, `+1000`
for clearing the level, `-1000` per life lost, `-0.05` per step.

## Possible improvements

- Switch to PPO or another on-policy method.
- Dueling network head.
- Frame-stacking so the agent sees velocities directly.
- Curriculum: train on smaller mazes first.
- Imitation learning from human play to bootstrap exploration.
