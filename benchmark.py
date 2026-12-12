"""Play many games without display and report how well each agent does.

Every agent acts greedily (epsilon = 0). Game number k uses seed k, which fixes the only
randomness of the game (the moves of frightened ghosts), so all agents face the same
games and a run can be repeated exactly.

    python benchmark.py --games 50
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
from planner import PlannerAgent

AGENTS = {
    "DQN": (DQNAgent, "models/dqn.pt"),
    "Planner (reference, radius 2)": (PlannerAgent, None),
    "Rule-based": (RuleBasedAgent, None),
    "Tabular Q-learning": (QLearningAgent, "models/qlearning_agent_final.pkl"),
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


def play(agent, seed: int, max_steps: int) -> dict:
    random.seed(seed)  # for agents that break ties at random
    env = GameState(seed=seed)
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
    args = ap.parse_args()

    print(f"{args.games} games per agent, at most {args.max_steps} steps each\n")
    print("| Agent | Levels cleared | Mean score | Dots eaten | Mean steps |")
    print("|---|---:|---:|---:|---:|")
    for name in AGENTS:
        path = AGENTS[name][1]
        if path and not os.path.exists(path):
            print(f"| {name} | (no model at {path}) | | | |")
            continue
        agent = load(name)
        games = [play(agent, seed, args.max_steps) for seed in range(args.games)]
        wins = sum(g["win"] for g in games)
        timeouts = sum(g["timeout"] for g in games)
        print(
            f"| {name} | {wins}/{args.games} | {np.mean([g['score'] for g in games]):.0f} "
            f"| {100 * np.mean([g['dots'] for g in games]):.0f}% "
            f"| {np.mean([g['steps'] for g in games]):.0f} |"
            + (f" ({timeouts} games stopped at the step limit)" if timeouts else "")
        )


if __name__ == "__main__":
    main()
