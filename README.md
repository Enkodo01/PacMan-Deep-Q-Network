# Pac-Man reinforcement learning

A Pac-Man simulation in Python with the level 1 rules of the arcade game, and agents that learn to play it. A deep Q-network (DQN) clears the level in every game on the default maze once it also learns from games played by a search-based planner (DQfD, deep Q-learning from demonstrations). Trained on 501 mazes (the default one and 500 generated ones), it wins 78% of its games on mazes it has never seen.

| DQN, default maze | DQN trained on 501 mazes, unseen maze | Tabular Q-learning | Rule-based |
|---|---|---|---|
| ![DQN](docs/dqn.gif) | ![DQN on an unseen maze](docs/dqn_multimaze.gif) | ![Q-learning](docs/qlearning.gif) | ![Rule-based](docs/rulebased.gif) |

Each GIF is the first benchmark game of the agent (game seed 0), in full, at the game's speed. The second one is played on a generated maze (maze seed 1000) that the network never saw.

## Results

A game is one level with 3 lives, won when every dot and power pellet is eaten. [`benchmark.py`](benchmark.py) plays every agent without exploration, on seeded games that are the same for all agents: 50 games on the default maze, and 10 games on each of 20 generated mazes that no agent saw in training.

| Agent | Won, default maze | Won, unseen mazes | Dots eaten, unseen mazes |
|---|---:|---:|---:|
| DQN trained on the default maze | 50/50 | 0/200 | 50% |
| DQN trained on 501 mazes | 24/50 | 155/200 | 99% |
| Tabular Q-learning | 47/50 | 134/200 | 98% |
| Rule-based | 2/50 | 24/200 | 91% |
| Planner (reference) | 50/50 | 200/200 | 100% |

Scores and game lengths are in [`results/`](results/).

- Trained on the default maze only, the DQN wins every game there and none elsewhere. Trained on 501 mazes, it wins 78% of the games on unseen mazes, but only 24 of 50 on the default maze, although that maze is one of its 501 training mazes.
- Tabular Q-learning, trained on the default maze only, wins 134 of 200 games on unseen mazes, because its state is built by hand from maze distances and does not depend on the layout.
- No learned agent wins as often as the planner, which knows the rules and searches the maze at every move.

## How the DQN got there

Every training run is logged in [`results/`](results/). The agent plays 30 evaluation games every 100,000 moves (50 games on 10 validation mazes for the multi-maze run); unlike the benchmark, these games stop after 300 moves without eating.

| Run | Change | Best evaluation | Problem |
|---|---|---|---|
| [1](results/train_run1.csv) | rewards without shaping or the 300-move rule | 0 wins, 87% of the dots | goes round in circles, or dies |
| [2](results/train_run2.csv) | + shaping | 0 wins, 90% of the dots | hides in the tunnel, where ghosts are slow |
| [3](results/train_run3.csv) | + the 300-move rule | 0 wins, 90% of the dots | dies or stalls with about 19 dots left |
| [4](results/train_run4.csv) | run 3 with a discount of 0.997 | 0 wins, 67% of the dots | slower; stopped early |
| [DQfD 1](results/train_dqfd1.csv) | run 3 with 300 planner games | 30/30 wins | score stays near the planner's |
| [DQfD 2](results/train_dqfd2.csv) | DQfD 1 (at 400,000 moves) with the extra loss fading out | 28/30 wins | 0 wins once the extra loss is gone |
| [501 mazes](results/train_multimaze.csv) | DQfD on 501 mazes, 600 planner games | 40/50 wins | win rate stays between 46% and 80% after 500,000 moves |

Without demonstrations the DQN never wins: it never reaches the end of a level, so it cannot learn what that is worth. Trained on the planner's games alone, before playing any game of its own, the network already wins 25 of 30 evaluation games, so the state holds enough information and what was missing was exploration. The demonstrations also keep the policy stable: once their extra loss is gone, the network falls back to the behaviour of runs 1 to 3. Neither DQN learned to chase frightened ghosts, since the planner never does.

The two DQNs of the results table are the last checkpoints of DQfD 1 and of the 501-maze run, and the Q-table is the one saved after 5,000 of its 10,000 training games. Each was chosen with [`select_checkpoint.py`](select_checkpoint.py) on 100 games separate from the benchmark, because 30 evaluation games are too few to separate close candidates.

## Game

[`game.py`](game.py) simulates one level; one step is one move of Pac-Man by one cell. It keeps the level 1 arcade values for the ghosts' speeds and their slowdowns in the tunnel and when frightened, the scatter and chase modes, each ghost's own chase target, the order in which ghosts leave the house, and the 6 s of fright after a power pellet. Dots are worth 10 points, power pellets 50, and frightened ghosts 200, 400, 800 then 1600. It leaves out Pac-Man's speed changes and Blinky's speed-up near the end of the level, and the 22 × 19 maze is not the arcade maze. [`map.py`](map.py) generates other symmetric mazes from a seed, with the same ghost house and tunnel.

## Agents

- **DQN** ([`dqn.py`](dqn.py), [`train_dqn.py`](train_dqn.py)): 12 input planes (walls, food, Pac-Man, dangerous and frightened ghosts with their directions, timers and ghost mode), a convolutional network with a dueling head, Double DQN, 3-step returns and prioritized replay. The reward is the game's points divided by 20, -0.01 per move, +50 for winning, -25 per life lost, plus shaping toward the closest food; 300 moves without eating end the episode.
- **DQfD** (Hester et al., 2018), `train_dqn.py --demo-games N`: N games played by the planner stay in the replay memory. The network trains on them alone first, then on its own games as well, with an extra loss that keeps the planner's move ahead of the others.
- **Tabular Q-learning** ([`ai_agent.py`](ai_agent.py), [`train_qlearning.py`](train_qlearning.py)): for each move, whether it is open, how far the cell it leads to is from the closest dangerous ghost (in maze distance), and whether a frightened ghost is close, plus the first move toward the closest food. Same rewards as the DQN, without shaping.
- **Rule-based** ([`ai_agent.py`](ai_agent.py)): flee a ghost within 4 cells, chase a frightened ghost within 8 (both counted without walls), otherwise go to the closest power pellet, then to the closest dot.
- **Planner** ([`planner.py`](planner.py)): avoids the cells a dangerous ghost can reach in 2 moves and follows a shortest path to the closest food. It learns nothing.

## Usage

```bash
pip install -r requirements.txt     # Python 3.10+; the DQN uses CUDA or Apple MPS when available
pytest

python main.py                      # play with the arrow keys (P pauses, R restarts)
python main.py --agent dqn --games 3                   # also dqn-multimaze, qlearning, rule, planner
python main.py --agent dqn-multimaze --maze-seed 1000
python main.py --agent qlearning --map maps/test1.npy      # a hand-made alternative maze
python benchmark.py --games 50
python benchmark.py --maps 20 --games 10 --max-steps 3000
python make_gifs.py
```

Training the shipped models (Q-learning takes about 4 minutes on a CPU, each DQN run under an hour on a mid-range GPU; DQfD 1 was stopped at 2.9 million moves):

```bash
python train_qlearning.py --out runs/qlearning
python train_dqn.py --demo-games 300 --pretrain-updates 20000 --steps 3000000 \
    --eps-start 0.1 --eps-end 0.01 --eps-steps 500000 --weight-decay 1e-5 --out runs/dqfd
python train_dqn.py --train-maps 500 --val-maps 10 --eval-games 50 --demo-games 600 \
    --pretrain-updates 30000 --steps 3000000 --eps-start 0.1 --eps-end 0.01 \
    --eps-steps 500000 --weight-decay 1e-5 --out runs/multimaze
python select_checkpoint.py runs/dqfd/best.pt runs/dqfd/last.pt
python select_checkpoint.py --mazes 20 runs/multimaze/best.pt runs/multimaze/last.pt
python select_checkpoint.py runs/qlearning/q_best.pkl runs/qlearning/q_last.pkl
```

## License

MIT, see [LICENSE](LICENSE).
