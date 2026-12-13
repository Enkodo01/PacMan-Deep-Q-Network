# Pac-Man reinforcement learning

A Pac-Man simulation in Python with the level 1 rules of the arcade game, and five agents that play it: two deep Q-networks, tabular Q-learning, a hand-written rule-based agent, and a search-based planner used as a reference. The DQN only clears the level once it learns from games of the planner (DQfD), and it only plays unseen mazes once it is trained on many mazes.

| DQN, default maze | DQN trained on 501 mazes, unseen maze | Tabular Q-learning | Rule-based |
|---|---|---|---|
| ![DQN](docs/dqn.gif) | ![DQN on an unseen maze](docs/dqn_multimaze.gif) | ![Q-learning](docs/qlearning.gif) | ![Rule-based](docs/rulebased.gif) |

Each GIF is game 0 of the benchmark for that agent, from start to end, at the game's speed ([`make_gifs.py`](make_gifs.py)). The second one is test maze 1000, which the network never saw. The rule-based agent loses that game, as it loses 48 of its 50 games on the default maze.

## Results

[`benchmark.py`](benchmark.py) plays every agent greedily (no exploration). Game k uses seed k, which fixes the only randomness of the game, the moves of frightened ghosts, so all agents face the same games and the tables can be reproduced exactly.

**Default maze**, 50 games per agent (`python benchmark.py --games 50`):

| Agent | Levels cleared | Mean score | Dots eaten | Mean moves |
|---|---:|---:|---:|---:|
| DQN (default maze) | 50/50 | 2714 | 100% | 281 |
| DQN (501 mazes) | 24/50 | 2555 | 96% | 341 |
| Planner (reference) | 50/50 | 2602 | 100% | 279 |
| Rule-based | 2/50 | 3525 | 90% | 413 |
| Tabular Q-learning | 47/50 | 3087 | 100% | 410 |

**20 generated mazes that no agent saw in training**, 10 games on each (`python benchmark.py --maps 20 --games 10 --max-steps 3000`):

| Agent | Levels cleared | Mean score | Dots eaten | Mean moves |
|---|---:|---:|---:|---:|
| DQN (default maze) | 0/200 | 1355 | 50% | 321 (4 stopped at the step limit) |
| DQN (501 mazes) | 155/200 | 2838 | 99% | 324 |
| Planner (reference) | 200/200 | 2656 | 100% | 284 |
| Rule-based | 24/200 | 3400 | 91% | 447 |
| Tabular Q-learning | 134/200 | 2678 | 98% | 416 |

Raw outputs: [`results/benchmark_default_maze.md`](results/benchmark_default_maze.md), [`results/benchmark_generated_mazes.md`](results/benchmark_generated_mazes.md).

- **The DQN trained on the default maze clears every game there, and none elsewhere.** It learned that maze, not the game: on new mazes it eats half the dots, then dies or wanders.
- **Trained on 501 mazes, the DQN clears 78% of the games on unseen mazes**, but only 24 of 50 on the default maze, which is one maze out of 501 in its training set and does not follow the corridor lattice of the generated ones.
- **Tabular Q-learning has the best score among the agents that clear the level**, and it plays unseen mazes without any training on them. Its state is built by hand from maze distances (below) and does not depend on the layout, while the DQN has to find what matters in a picture of the maze.
- **No learned agent beats the planner at clearing the level.** The planner knows the rules and searches the maze at every move; it is there to show what a sound policy reaches.
- **The rule-based agent scores the most** because it chases frightened ghosts, but it dies on the way.

## Game

[`game.py`](game.py) simulates one level. One step is one move of Pac-Man by one cell, about 7.6 cells per second in the arcade game at level 1. The ghosts keep their arcade speeds relative to Pac-Man, who moves at 80 % of full speed: 75 % in normal mode, 50 % when frightened, 40 % in the tunnel. Each ghost adds its relative speed to an accumulator at every step and moves one cell each time it reaches 1.

Kept from the arcade game, with their level 1 values:

- scatter and chase alternate (7 s / 20 s, 7 / 20, 5 / 20, 5, then chase for good), and the ghosts reverse when the mode changes and when they become frightened;
- each ghost has its own chase target and scatter corner:

  | Ghost | Chase target |
  |---|---|
  | Blinky | Pac-Man's cell |
  | Pinky | 4 cells ahead of Pac-Man |
  | Inky | Blinky's cell reflected through the cell 2 ahead of Pac-Man |
  | Clyde | Pac-Man's cell when more than 8 cells away (straight line), his scatter corner otherwise |

- ghosts leave the house one by one on dot counters (Pinky at once, Inky after 30 dots, Clyde after 60; 7, 17 and 32 on a shared counter after a death), or when Pac-Man has not eaten for 4 s;
- frightened ghosts last 6 s, pick a random direction at each cell, and are worth 200, 400, 800 then 1600 points;
- an eaten ghost becomes a pair of eyes that goes back to the house and comes out again;
- dots are worth 10 points, power pellets 50, and Pac-Man has 3 lives.

Simplifications: Pac-Man always moves at the same speed (the arcade game slows him down while he eats), Blinky does not speed up near the end of the level ("Cruise Elroy"), and the eyes take a shortest path to the house. The maze is a 22 × 19 grid of its own, not the arcade maze.

[`map.py`](map.py) generates other mazes: it keeps the middle band of the default maze (ghost house and tunnel) and draws the top and bottom parts on a lattice of corridors, as a random spanning tree plus a few loops, with no dead ends, mirrored left to right. A maze seed gives the same maze every time.

## Agents

**DQN** ([`dqn.py`](dqn.py), [`train_dqn.py`](train_dqn.py)).

- State: 12 planes of 22 × 19 cells: walls, dots, power pellets, Pac-Man and the cell behind him, dangerous ghosts and the cells behind them, frightened ghosts and the cells behind them (a ghost never turns back on its own, so this gives its direction), frightened time left, scatter or chase mode, and moves since Pac-Man last ate.
- Network: three 3 × 3 convolutions (32, 64, 64 filters, stride 1, no pooling), a 1 × 1 convolution to 16 channels, a 256-unit layer and a dueling head.
- Learning: Double DQN with 3-step returns, prioritized replay (400,000 transitions, α 0.6, β from 0.4 to 1), Huber loss, Adam at 1e-4, batches of 128, target network synced every 2,000 updates. Sixteen games run side by side and their moves are chosen in one batch.
- Rewards: the game's points divided by 20, +50 for clearing the level, -25 for losing a life (terminal for the TD target), -0.01 per move, and potential-based shaping toward the closest food (Ng, Harada and Russell, 1999), which does not change the optimal policy. Going 300 moves without eating ends the episode with the death penalty.

**DQfD** (Hester et al., 2018), `train_dqn.py --demo-games N`: the planner plays N games, recorded with the same rewards and kept in the replay memory for good with a priority bonus. The network is first trained on them alone, then on its own games as well, and a large-margin loss on the demonstrations keeps the value of the planner's move 0.8 above the others.

**Tabular Q-learning** ([`ai_agent.py`](ai_agent.py), [`train_qlearning.py`](train_qlearning.py)). The state is, for each of the four moves: whether it is open, the maze distance from the cell it leads to to the closest dangerous ghost (4 buckets), and whether a frightened ghost is within 6 cells of it; plus the move that starts a shortest path to the closest food. About 2,300 states are visited in training. Same rewards as the DQN, without shaping; learning rate 0.02, discount 0.95, ε from 0.1 to 0.01 over 10,000 games.

**Rule-based** ([`ai_agent.py`](ai_agent.py)). Fixed priorities: move away from a ghost within 4 cells, chase a frightened ghost within 8 cells, otherwise go to the closest power pellet, then to the closest dot.

**Planner** ([`planner.py`](planner.py)). Marks as unsafe the cells that a dangerous ghost can reach in 2 moves, then follows a shortest path to the closest food through safe cells (breadth-first search). It learns nothing.

## How the DQN got there

The training logs of every run are in [`results/`](results/). Evaluations play 30 greedy games (50 on 10 validation mazes for the multi-maze run) every 100,000 moves.

| Run | Change | Moves | Best evaluation | What went wrong |
|---|---|---:|---|---|
| [1](results/train_run1.csv) | rewards above, without shaping or starving | 3.1 M | 0 wins, 87% of the dots | Pac-Man goes round in circles far from the last dots, or dies near the end of the frightened time |
| [2](results/train_run2.csv) | + shaping toward the closest food | 3.0 M | 0 wins, 90% | 29 of 30 games end with Pac-Man hiding in the tunnel, where ghosts are slow: a long wait costs less than a likely death |
| [3](results/train_run3.csv) | + starving ends the episode, + plane of moves since the last meal | 2.9 M | 0 wins, 90% | no more hiding, but it dies or stalls with about 19 dots left |
| [4](results/train_run4.csv) | discount 0.997 instead of 0.99 | 1.4 M | 0 wins, 67% | learns more slowly than run 3; stopped |
| [DQfD 1](results/train_dqfd1.csv) | 300 planner games, pretraining, margin loss | 2.9 M | 30/30 wins | score stays at the planner's level (2,600 to 2,850) |
| [DQfD 2](results/train_dqfd2.csv) | starts from DQfD 1, margin loss fades to 0 over 1 M moves | 1.6 M | 28/30 wins | collapses to 0 wins once the margin loss is gone |
| [501 mazes](results/train_multimaze.csv) | DQfD on the default maze and 500 generated ones, 600 planner games | 3.0 M | 40/50 wins on validation mazes | win rate stalls between 46 and 80% after 600,000 moves |

Runs 1 and 2 used earlier versions of `train_dqn.py`; the current code runs run 3 with its default settings.

- **Without demonstrations the DQN never clears the level.** It never sees the end of a level, so it cannot learn what it is worth. Each fix removed one failure (wandering, hiding) and the next one showed up.
- **Imitation first.** Trained on the demonstrations alone, before any game of its own, the network already clears 25 of 30 evaluation games (first row of the DQfD 1 log). The state holds enough information; what was missing was exploration. DQfD then keeps learning from rewards.
- **The demonstrations hold the policy together.** Once the margin loss is turned off (DQfD 2), the network falls back to the behaviour of runs 1 to 3. Neither DQN learned to chase frightened ghosts, which is where most of the extra score is: the planner never does it, so the demonstrations never show it.
- **Model choice.** The checkpoint with the best logged evaluation was not the best one: with 30 games, a few points of win rate or score are noise. Candidates are compared on 100 other games ([`select_checkpoint.py`](select_checkpoint.py)) before the benchmark, which is only used to report results. This picked the last checkpoint of DQfD 1 (100/100) and of the multi-maze run (76/100), and the best logged Q-table (90/100).

## Usage

```bash
pip install -r requirements.txt     # Python 3.10+; the DQN uses CUDA or Apple MPS when available
pytest                              # tests of the game, the agents and the training code

python main.py                      # play with the arrow keys (P pauses, R restarts)
python main.py --agent dqn --games 3
python main.py --agent dqn-multimaze --maze-seed 1000
python main.py --agent qlearning --map maps/test1.npy

python benchmark.py --games 50                               # first table
python benchmark.py --maps 20 --games 10 --max-steps 3000    # second table
python make_gifs.py
```

Training (each DQN run takes 40 to 55 minutes on one RTX 4000 Ada or RTX A4500, at 1,100 to 1,200 moves per second, limited by the Python game):

```bash
python train_qlearning.py --out runs/qlearning                # 3 minutes on a laptop CPU

python train_dqn.py --steps 5000000 --out runs/dqn            # run 3, stopped at 2.9 M moves

python train_dqn.py --demo-games 300 --pretrain-updates 20000 --steps 3000000 \
    --eps-start 0.1 --eps-end 0.01 --eps-steps 500000 --weight-decay 1e-5 --out runs/dqfd
                                                              # DQfD 1, stopped at 2.9 M moves

python train_dqn.py --train-maps 500 --val-maps 10 --eval-games 50 --demo-games 600 \
    --pretrain-updates 30000 --steps 3000000 --eps-start 0.1 --eps-end 0.01 \
    --eps-steps 500000 --weight-decay 1e-5 --out runs/multimaze

python select_checkpoint.py runs/dqfd/best.pt runs/dqfd/last.pt
python select_checkpoint.py --mazes 20 runs/multimaze/best.pt runs/multimaze/last.pt
```

The DQN runs of this page used about 4.8 hours of rented GPU time, about 1.35 USD.

## Files

- `game.py`: the simulation (`GameState`) and the Pygame window (`PacmanGame`).
- `map.py`: maze checks, the maze generator, and a hand-made alternative maze (`maps/test1.npy`).
- `dqn.py`, `train_dqn.py`: state encoding, rewards, network, prioritized replay, DQN and DQfD training.
- `ai_agent.py`, `train_qlearning.py`: rule-based agent and tabular Q-learning.
- `planner.py`: the search-based reference agent.
- `benchmark.py`, `select_checkpoint.py`, `make_gifs.py`: measurement, model choice, GIFs.
- `models/`: `dqn.pt` (default maze), `dqn_multimaze.pt` (501 mazes), `qlearning.pkl`.
- `results/`: benchmark tables and training logs.

## License

MIT, see [LICENSE](LICENSE).
