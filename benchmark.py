"""Play many games without display and report how well each agent does.

Every agent acts greedily (epsilon = 0). Game number k uses seed k, which fixes the only
randomness of the game (the moves of frightened ghosts), so all agents face the same
games and a run can be repeated exactly.

With --maps N, the agents play instead on N random mazes from map.generate_maze (maze
seeds 1000, 1001, ...), --games games on each. Neither DQN saw them in training: one was
trained on the default maze only, the other on it and 500 generated mazes (maze seeds 0
to 499, see train_dqn.py --train-maps).

With --map FILE, they play on that maze file instead, such as the hand-made maps/test1.npy.

    python benchmark.py --games 50
    python benchmark.py --maps 20 --games 10 --max-steps 3000
    python benchmark.py --map maps/test1.npy --games 50 --max-steps 3000
"""

import argparse
import contextlib
import io
import os
import random

import numpy as np

from ai_agent import QLearningAgent, RuleBasedAgent
from dqn import DQNAgent
from game import GameState
from map import generate_maze
from planner import PlannerAgent

MAZE_SEED = 1000

AGENTS = {
    "DQN (default maze)": (DQNAgent, "models/dqn.pt"),
    "DQN (501 mazes)": (DQNAgent, "models/dqn_multimaze.pt"),
    "Planner (reference, radius 2)": (PlannerAgent, None),
    "Rule-based": (RuleBasedAgent, None),
    "Tabular Q-learning": (QLearningAgent, "models/qlearning.pkl"),
}


def load(name: str):
    cls, path = AGENTS[name]
    agent = cls()
    if path:
        with contextlib.redirect_stdout(io.StringIO()):
            agent.load(path)
    if hasattr(agent, "epsilon"):
        agent.epsilon = 0.0
    return agent


def play(agent, seed: int, max_steps: int, maze=None) -> dict:
    random.seed(seed)  # for agents that break ties at random
    env = GameState(maze=maze, seed=seed)
    done = False
    while not done and env.steps < max_steps:
        _, done, _ = env.update(agent.get_action(None, env))
    return {
        "win": env.win,
        "score": env.score,
        "dots": 1 - env.remaining_dots / env.total_dots,
        "steps": env.steps,
        "timeout": not done,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=10000,
                    help="steps (Pac-Man moves) before a game is stopped")
    ap.add_argument("--maps", type=int, default=0,
                    help="play on this many generated mazes instead of the default one")
    ap.add_argument("--map", default=None,
                    help="play on this maze file (.npy) instead of the default one")
    args = ap.parse_args()

    if args.map:
        mazes = [np.load(args.map)]
        print(f"{args.map}, {args.games} games per agent, at most {args.max_steps} steps each\n")
    elif args.maps:
        mazes = [generate_maze(MAZE_SEED + m) for m in range(args.maps)]
        print(f"{args.maps} generated mazes, {args.games} games on each, "
              f"at most {args.max_steps} steps per game\n")
    else:
        mazes = [None]
        print(f"{args.games} games per agent, at most {args.max_steps} steps each\n")
    total = args.games * len(mazes)
    print("| Agent | Levels cleared | Mean score | Dots eaten | Mean steps |")
    print("|---|---:|---:|---:|---:|")
    for name in AGENTS:
        path = AGENTS[name][1]
        if path and not os.path.exists(path):
            print(f"| {name} | (no model at {path}) | | | |")
            continue
        agent = load(name)
        games = [play(agent, seed, args.max_steps, maze)
                 for maze in mazes for seed in range(args.games)]
        wins = sum(g["win"] for g in games)
        timeouts = sum(g["timeout"] for g in games)
        print(
            f"| {name} | {wins}/{total} | {np.mean([g['score'] for g in games]):.0f} "
            f"| {100 * np.mean([g['dots'] for g in games]):.0f}% "
            f"| {np.mean([g['steps'] for g in games]):.0f}"
            + (f" ({timeouts} stopped at the step limit)" if timeouts else "") + " |"
        )


if __name__ == "__main__":
    main()
