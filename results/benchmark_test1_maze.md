maps/test1.npy, 50 games per agent, at most 3000 steps each

| Agent | Levels cleared | Mean score | Dots eaten | Mean steps |
|---|---:|---:|---:|---:|
| DQN (default maze) | 0/50 | 453 | 17% | 285 |
| DQN (501 mazes) | 0/50 | 466 | 20% | 286 |
| Planner (reference, radius 2) | 50/50 | 2970 | 100% | 347 |
| Rule-based | 0/50 | 3542 | 81% | 420 |
| Tabular Q-learning | 13/50 | 2720 | 92% | 438 |
