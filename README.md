# Pac-Man reinforcement learning

A Pac-Man simulation in Python with the level 1 rules of the arcade game, and five agents that play it: two deep Q-networks (DQN), tabular Q-learning, a hand-written rule-based agent, and a search-based planner used as a reference. The DQN only clears the level once it also learns from games played by the planner (DQfD, deep Q-learning from demonstrations), and it only plays mazes it has never seen once it is trained on many mazes.

| DQN, default maze | DQN trained on 501 mazes, unseen maze | Tabular Q-learning | Rule-based |
|---|---|---|---|
| ![DQN](docs/dqn.gif) | ![DQN on an unseen maze](docs/dqn_multimaze.gif) | ![Q-learning](docs/qlearning.gif) | ![Rule-based](docs/rulebased.gif) |

Each GIF shows the first benchmark game of the agent (game seed 0), in full, at the game's speed. The second one is played on a generated maze (maze seed 1000) that the network never saw. The rule-based agent loses its game, as it loses 48 of its 50 benchmark games.

## Results

A game is one level with 3 lives; it is won when every dot and power pellet is eaten. [`benchmark.py`](benchmark.py) plays every agent without exploration. Game k uses seed k, which fixes the only randomness of the game (the moves of frightened ghosts), so all agents face the same games and the tables can be reproduced exactly.

Default maze, 50 games per agent (`python benchmark.py --games 50`):

| Agent | Games won | Mean score | Dots eaten |
|---|---:|---:|---:|
| DQN (default maze) | 50/50 | 2714 | 100% |
| DQN (501 mazes) | 24/50 | 2555 | 96% |
| Planner (reference) | 50/50 | 2602 | 100% |
| Rule-based | 2/50 | 3525 | 90% |
| Tabular Q-learning | 47/50 | 3087 | 100% |

20 generated mazes that no agent saw in training, 10 games on each (`python benchmark.py --maps 20 --games 10 --max-steps 3000`):

| Agent | Games won | Mean score | Dots eaten |
|---|---:|---:|---:|
| DQN (default maze) | 0/200 | 1355 | 50% |
| DQN (501 mazes) | 155/200 | 2838 | 99% |
| Planner (reference) | 200/200 | 2656 | 100% |
| Rule-based | 24/200 | 3400 | 91% |
| Tabular Q-learning | 134/200 | 2678 | 98% |

Full outputs are in [`results/`](results/).

- The DQN trained on the default maze wins every game there and none on other mazes, where it eats half the dots, then dies or wanders.
- Trained on 501 mazes, the DQN wins 78% of the games on unseen mazes, but only 24 of 50 on the default maze, which does not follow the corridor layout of the generated mazes.
- On the default maze, tabular Q-learning has the best score among the agents that win at least 90% of their games. Its state is built by hand from maze distances and does not depend on the layout, so it also plays unseen mazes without training on them.
- No learned agent wins as often as the planner, which knows the rules and searches the maze at every move.
- The rule-based agent scores the most because it chases frightened ghosts, but it often dies doing so.

## Game

[`game.py`](game.py) simulates one level. One step is one move of Pac-Man by one cell (he stays in place if a wall blocks the move). Kept from the arcade game, with their level 1 values:

- the ghosts' speeds relative to Pac-Man, and their slowdown in the tunnel and when frightened;
- scatter and chase modes in turn (7 s / 20 s, 7 / 20, 5 / 20, 5, then chase for good);
- each ghost's own chase target: Blinky aims at Pac-Man, Pinky 4 cells ahead of him, Inky at a point set by Pac-Man and Blinky, Clyde at Pac-Man when far away and at his corner when close;
- the order in which ghosts leave the house, on dot counters and a timer;
- frightened ghosts for 6 s after a power pellet, worth 200, 400, 800 then 1600 points; dots are worth 10 and power pellets 50.

Left out: the changes of Pac-Man's speed (slower while eating, faster while ghosts are frightened) and Blinky's speed-up near the end of the level. The 22 × 19 maze is not the arcade maze. [`map.py`](map.py) generates other mazes from a seed: it keeps the ghost house and the tunnel, and draws new symmetric corridors without dead ends.

## Agents

- **DQN** ([`dqn.py`](dqn.py), [`train_dqn.py`](train_dqn.py)): the state is 12 planes of the maze (walls, food, Pac-Man, dangerous and frightened ghosts with their directions, frightened time, ghost mode, and time since the last meal); a convolutional network with a dueling head, trained with Double DQN, 3-step returns and prioritized replay. The reward is the game's points divided by 20, +50 for winning, -25 for losing a life, and potential-based shaping toward the closest food. Going 300 moves without eating ends the episode with the death penalty.
- **DQfD** (Hester et al., 2018), `train_dqn.py --demo-games N`: the planner plays N games, which stay in the replay memory for good. The network first trains on them alone, then on its own games as well, with an extra loss that keeps the planner's move ahead of the others on the demonstrations.
- **Tabular Q-learning** ([`ai_agent.py`](ai_agent.py), [`train_qlearning.py`](train_qlearning.py)): the state is, for each of the four moves, whether it is open, how far (in maze distance) the cell it leads to is from the closest dangerous ghost, and whether a frightened ghost is close to it, plus the first move toward the closest food. Same rewards as the DQN, without shaping.
- **Rule-based** ([`ai_agent.py`](ai_agent.py)): move away from a ghost within 4 cells, chase a frightened ghost within 8 cells (both counted without walls), otherwise go to the closest power pellet, then to the closest dot.
- **Planner** ([`planner.py`](planner.py)): avoids the cells that a dangerous ghost can reach in 2 moves and follows a shortest path to the closest food. It learns nothing.

## How the DQN got there

Every training run is logged in [`results/`](results/). During training, the agent plays 30 evaluation games every 100,000 moves (50 games on 10 validation mazes for the multi-maze run); these games stop after 300 moves without eating.

| Run | Change | Best evaluation | Problem |
|---|---|---|---|
| [1](results/train_run1.csv) | rewards without shaping or the 300-move rule | 0 wins, 87% of the dots | goes round in circles, or dies |
| [2](results/train_run2.csv) | + shaping | 0 wins, 90% of the dots | hides in the tunnel, where ghosts are slow |
| [3](results/train_run3.csv) | + the 300-move rule | 0 wins, 90% of the dots | dies or stalls with about 19 dots left |
| [4](results/train_run4.csv) | run 3 with a discount of 0.997 | 0 wins, 67% of the dots | slower; stopped early |
| [DQfD 1](results/train_dqfd1.csv) | run 3 with 300 planner games | 30/30 wins | score stays near the planner's |
| [DQfD 2](results/train_dqfd2.csv) | DQfD 1 (at 400,000 moves) with the extra loss fading out | 28/30 wins | 0 wins once the extra loss is gone |
| [501 mazes](results/train_multimaze.csv) | DQfD on 501 mazes, 600 planner games | 40/50 wins | stays between 46% and 80% |

Without demonstrations the DQN never wins: it never reaches the end of a level, so it cannot learn what that is worth. Trained on the demonstrations alone, before playing any game of its own, the network already wins 25 of 30 evaluation games, so the state holds enough information and the missing part was exploration. The demonstrations also keep the policy stable: once their extra loss is gone, the network falls back to the behaviour of runs 1 to 3. Neither DQN learned to chase frightened ghosts, since the planner never does it.

The best logged evaluation is not a reliable way to pick a model, because 30 games are too few to separate close candidates. [`select_checkpoint.py`](select_checkpoint.py) compares candidates on 100 other games, and the benchmark is only used to report results. It picked the last checkpoint of DQfD 1 (100/100) over the best logged one (86/100), the last checkpoint of the multi-maze run (76/100 against 64/100), and the Q-table saved after 5,000 of its 10,000 training games (90/100 against 88/100 for the final table).

## Usage

```bash
pip install -r requirements.txt     # Python 3.10+; the DQN uses CUDA or Apple MPS when available
pytest

python main.py                      # play with the arrow keys (P pauses, R restarts)
python main.py --agent dqn --games 3
python main.py --agent dqn-multimaze --maze-seed 1000
python main.py --agent qlearning --map maps/test1.npy

python benchmark.py --games 50
python benchmark.py --maps 20 --games 10 --max-steps 3000
python make_gifs.py
```

Training the shipped models (run 3 and DQfD 1 were stopped at 2.9 million moves):

```bash
python train_qlearning.py --out runs/qlearning
python train_dqn.py --steps 5000000 --out runs/dqn                      # run 3
python train_dqn.py --demo-games 300 --pretrain-updates 20000 --steps 3000000 \
    --eps-start 0.1 --eps-end 0.01 --eps-steps 500000 --weight-decay 1e-5 --out runs/dqfd
python train_dqn.py --train-maps 500 --val-maps 10 --eval-games 50 --demo-games 600 \
    --pretrain-updates 30000 --steps 3000000 --eps-start 0.1 --eps-end 0.01 \
    --eps-steps 500000 --weight-decay 1e-5 --out runs/multimaze
python select_checkpoint.py runs/dqfd/best.pt runs/dqfd/last.pt
```

Q-learning trains in about 4 minutes on a CPU. The DQN runs need a GPU: 3 million moves take under an hour on a mid-range card.

## Files

- `game.py`: the simulation and the Pygame window. `main.py`: play or watch an agent.
- `map.py`: maze checks and the maze generator; `maps/test1.npy` is a hand-made alternative maze.
- `dqn.py`, `train_dqn.py`: the DQN and its training, with or without demonstrations.
- `ai_agent.py`, `train_qlearning.py`: rule-based agent and tabular Q-learning. `planner.py`: the reference planner.
- `benchmark.py`, `select_checkpoint.py`, `make_gifs.py`: results tables, model choice, GIFs.
- `models/`, `results/`, `docs/`, `tests/`: trained models, tables and logs, GIFs, tests.

## License

MIT, see [LICENSE](LICENSE).
