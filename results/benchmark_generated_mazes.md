20 generated mazes, 10 games on each, at most 3000 steps per game

| Agent | Levels cleared | Mean score | Dots eaten | Mean steps |
|---|---:|---:|---:|---:|
| DQN (default maze) | 0/200 | 1355 | 50% | 321 (4 stopped at the step limit) |
| DQN (501 mazes) | 155/200 | 2838 | 99% | 324 |
| Planner (reference, radius 2) | 200/200 | 2656 | 100% | 284 |
| Rule-based | 24/200 | 3400 | 91% | 447 |
| Tabular Q-learning | 134/200 | 2678 | 98% | 416 |
