# Pac-Man reinforcement learning

A Pac-Man-style game in Python (Pygame for the display) and three agents that play it: a Double DQN with a convolutional network and prioritized experience replay, a tabular Q-learning agent, and a hand-written rule-based agent. The game follows the rules of the arcade original closely (four ghosts with their own chase targets, side tunnel, frightened ghosts after a power pellet) so that the environment is not trivial.

| DQN (CNN, Double DQN, prioritized replay) | Tabular Q-learning | Rule-based |
|---|---|---|
| ![DQN agent](docs/dqn.gif) | ![Q-learning agent](docs/qlearning.gif) | ![Rule-based agent](docs/rulebased.gif) |

## Results

[`benchmark.py`](benchmark.py) plays 50 games per agent without display, with greedy actions (no exploration). The only randomness is in the moves of frightened ghosts, so the games of an agent differ little from one another. Two timings:

- **step**: Pac-Man and the ghosts move once per step, as during training.
- **real time**: the timing of the GIFs and of `python main.py --mode evaluate`, where Pac-Man moves every 0.10 s and the ghosts every 0.12 s.

| Agent | Levels cleared, step | Dots eaten, step | Mean score, step | Levels cleared, real time | Dots eaten, real time | Mean score, real time |
|---|---:|---:|---:|---:|---:|---:|
| DQN | 0/50 | 67% | 2738 | 0/50 | 69% | 2805 |
| Tabular Q-learning | 0/50 | 42% | 1223 | 0/50 | 30% | 743 |
| Rule-based | 0/50 | 61% | 2402 | 0/50 | 72% | 3213 |

Raw outputs: [`results/benchmark_step.md`](results/benchmark_step.md) and [`results/benchmark_realtime.md`](results/benchmark_realtime.md).

- **No agent clears the level** in these 100 games per agent. The DQN GIF above shows a game where it does, so that game is not typical of this checkpoint.
- **The DQN eats the most dots in step mode, but gets stuck.** In 26 of its 50 step games (30 in real time), Pac-Man ends up moving back and forth between 1 and 6 cells, with 45 to 65 dots left, until the 10,000-step limit. It has not learned to go back for the last dots once they are far away. A likely reason is the reward: at -0.05 per step, wandering costs almost nothing compared with the risk of meeting a ghost on the way.
- **Tabular Q-learning is the weakest**: its hand-built state is too coarse to avoid the ghosts, and it loses its three lives in 172 steps on average (373 frames in real time).
- **The rule-based agent** is close to the DQN in step mode and better in real time, where Pac-Man is faster than the ghosts and running away works.

## Game

- 22 × 19 maze; cells are `0` wall, `1` dot, `2` empty, `3` power pellet.
- Pac-Man starts just below the ghost house. Three ghosts wait inside, Blinky stands at the door.
- The middle row wraps around horizontally (the tunnel).
- After a power pellet, ghosts are frightened for about 8 s and reverse direction when it starts.

Each ghost moves to the free cell closest in straight line to its target, never reversing, with ties broken in the order up, left, down, right:

| Ghost | Target |
|---|---|
| Blinky | Pac-Man's cell |
| Pinky | 4 cells ahead of Pac-Man |
| Inky | Blinky's cell reflected through the cell 2 ahead of Pac-Man |
| Clyde | Pac-Man's cell when more than 8 cells away, the bottom-left corner otherwise |

## Agents

**DQN.** The state is a `(6, 22, 19)` tensor with one channel each for walls, dots, power pellets, Pac-Man, frightened ghosts and other ghosts. The network has two convolutional layers (32 and 64 filters) with max pooling, a 512-unit hidden layer and one Q-value per action. Training uses:

- prioritized experience replay (proportional, Schaul et al. 2016);
- Double DQN targets: the online network picks the next action, the target network scores it;
- Huber loss weighted by the importance-sampling weights of the replay;
- gradient clipping at norm 1.0 and a target network synced every 1,000 updates;
- discount 0.99, learning rate 2.5e-4, batches of 32.

**Tabular Q-learning.** The state is a hand-built tuple: for each ghost, its bucketed direction and distance and whether it is frightened; whether the four neighbouring cells are walls, dots or pellets; and the direction and bucketed distance (by breadth-first search) to the closest dot and power pellet.

**Rule-based.** Fixed priorities: move away from a ghost within 4 cells, chase a frightened ghost within 8 cells, otherwise go to the closest power pellet, then to the closest dot (by breadth-first search).

**Rewards.** +10 per dot (with a bonus for the last few, so that the agent does not leave isolated dots behind), +50 per power pellet, +200 per frightened ghost eaten, +1000 for clearing the level, -1000 per life lost, -0.05 per step.

## Usage

```bash
pip install -r requirements.txt    # Python 3.9+; the DQN uses CUDA or Apple MPS when available

python main.py --mode play                                     # play with the arrow keys
python main.py --mode train_dqn --episodes 2000                # train the DQN
python main.py --mode train_dqn --episodes 2000 --render --speed 5
python main.py --mode train_dqn_parallel --workers 4 --experiences 1000000
python main.py --mode train_dqn --episodes 500 --model models/dqn_agent_best.pth \
    --ft_lr 1e-4 --ft_epsilon_start 0.1                        # fine-tune a checkpoint

python main.py --mode evaluate --agent dqn --model models/dqn_agent_best.pth --episodes 5
python main.py --mode evaluate --agent qlearning --model models/qlearning_agent_final.pkl
python main.py --mode evaluate --agent rule --episodes 5
python benchmark.py --games 50 --mode realtime                 # results above, without display

python map.py                                                  # writes another maze to maps/test1.npy
python main.py --mode evaluate --agent dqn --model models/dqn_agent_best.pth --eval_map maps/test1.npy
```

## Files

- `game.py`: `GameState`, the simulation without display, and `PacmanGame`, the Pygame front end.
- `ai_agent.py`: the three agents, the prioritized replay buffer (sum tree) and the Q-network.
- `main.py`: command line to play, train (one process or several) and evaluate.
- `benchmark.py`: games without display and the results table.
- `map.py`: builds another maze and saves it as `.npy`.
- `models/`: the trained DQN (`dqn_agent_best.pth`) and Q-table (`qlearning_agent_final.pkl`).

## Next steps

- A dueling network head, or an on-policy method such as PPO.
- Stacking frames, so that the agent sees the direction in which ghosts move.
- A curriculum on smaller mazes, or imitation of human games to start exploration.

## License

MIT, see [LICENSE](LICENSE).
