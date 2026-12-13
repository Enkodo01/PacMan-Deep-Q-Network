"""Pick one of several saved models on games that neither training nor the benchmark uses.

The evaluations logged during training use 30 or 50 games, too few to tell apart models
that differ by a few points of win rate, and the benchmark games are the test set. This
plays 100 other games (seeds 30000 and up on the default maze, or seeds 40000 and up on
20 selection mazes with maze seeds 3000 to 3019) and applies the training rule: highest
win rate, and once 80 % of the games are won, highest score.

    python select_checkpoint.py runs/dqfd/best.pt runs/dqfd/last.pt
    python select_checkpoint.py --mazes 20 runs/multimaze/best.pt runs/multimaze/last.pt
    python select_checkpoint.py runs/qlearning/q_best.pkl runs/qlearning/q_last.pkl
"""

import argparse

import numpy as np

from ai_agent import QLearningAgent
from benchmark import play
from dqn import DQNAgent
from map import generate_maze
from train_dqn import checkpoint_key

SELECTION_MAZE_SEED = 3000


def load(path: str):
    if path.endswith(".pkl"):
        agent = QLearningAgent()
        agent.load(path)
        return agent
    return DQNAgent(path)


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="+")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--mazes", type=int, default=0,
                    help="play on this many selection mazes instead of the default maze")
    args = ap.parse_args(argv)

    if args.mazes:
        mazes = [generate_maze(SELECTION_MAZE_SEED + m) for m in range(args.mazes)]
        first_seed, max_steps = 40_000, 3000
    else:
        mazes, first_seed, max_steps = [None], 30_000, 10_000

    keys = {}
    print("| Model | Levels cleared | Mean score |\n|---|---:|---:|")
    for path in args.models:
        agent = load(path)
        games = [play(agent, first_seed + k, max_steps, mazes[k % len(mazes)])
                 for k in range(args.games)]
        ev = {"win_rate": float(np.mean([g["win"] for g in games])),
              "score": float(np.mean([g["score"] for g in games]))}
        keys[path] = checkpoint_key(ev)
        print(f"| {path} | {sum(g['win'] for g in games)}/{args.games} | {ev['score']:.0f} |")
    chosen = max(keys, key=keys.get)
    print(f"\nchosen: {chosen}")
    return chosen


if __name__ == "__main__":
    main()
