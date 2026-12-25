20 generated mazes, 10 games on each, at most 3000 steps per game

| Agent | Levels cleared | Mean score | Dots eaten | Mean steps |
|---|---:|---:|---:|---:|
| DQN (default maze) | 0/200 | 1355 | 50% | 321 (4 stopped at the step limit) |
| DQN (501 mazes) | 155/200 | 2838 | 99% | 324 |
| Planner (reference, radius 2) | 200/200 | 2656 | 100% | 284 |
| Rule-based | 24/200 | 3400 | 91% | 447 |
| Tabular Q-learning | 134/200 | 2678 | 98% | 416 |

Wins per maze (maze seeds 1000 to 1019, 10 games each), for the comparison of the README:

- DQN (501 mazes): 10, 9, 1, 9, 8, 9, 10, 8, 8, 8, 9, 5, 6, 3, 10, 9, 8, 10, 10, 5
- Tabular Q-learning: 9, 6, 7, 9, 8, 6, 3, 9, 7, 6, 8, 7, 5, 1, 9, 7, 8, 7, 6, 6
