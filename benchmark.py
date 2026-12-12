"""Play many games without rendering and report how well each agent does.

Two modes, with each agent acting greedily (epsilon = 0):

- step: Pac-Man and the ghosts move once per step, as during training
  (`GameState(training_mode=True)`).
- realtime: the timing of `python main.py --mode evaluate` and of the GIFs, where Pac-Man
  moves every 0.10 s and the ghosts every 0.12 s, simulated with a clock that advances by
  1/30 s per frame (the game runs at 30 frames per second).

The only randomness is in the moves of frightened ghosts, seeded per game.

    python benchmark.py --games 100 --mode realtime
"""

import argparse
import contextlib
import io
import random

import numpy as np
import torch

import game
from ai_agent import DQNAgent, QLearningAgent, RuleBasedAgent
from game import GameState

FPS = 30


class FakeClock:
    """Stands in for the time module of game.py, so that real-time games run fast."""

    def __init__(self):
        self.now = 0.0

    def time(self) -> float:
        return self.now

AGENTS = {
    "DQN": (DQNAgent, "models/dqn_agent_best.pth"),
    "Tabular Q-learning": (QLearningAgent, "models/qlearning_agent_final.pkl"),
    "Rule-based": (RuleBasedAgent, None),
}


def load(name: str):
    cls, path = AGENTS[name]
    agent = cls()
    if path:
        with contextlib.redirect_stdout(io.StringIO()):
            agent.load(path)
    if hasattr(agent, "epsilon"):
        agent.epsilon = 0.0
    if hasattr(agent, "model") and hasattr(agent.model, "eval"):
        agent.model.eval()
    return agent


def play(agent, seed: int, max_steps: int, realtime: bool) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    clock = FakeClock()
    game.time = clock if realtime else __import__("time")
    env = GameState(training_mode=not realtime)
    state = env.reset()
    steps, done, info = 0, False, {}
    while not done and steps < max_steps:
        action = agent.get_action(state, env)
        clock.now += 1 / FPS
        state, _, done, info = env.update(action)
        steps += 1
    return {
        "win": bool(info.get("win", False)),
        "score": env.score,
        "dots": 1 - env.remaining_dots / env.total_dots,
        "steps": steps,
        "timeout": not done,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--mode", choices=["step", "realtime"], default="step")
    ap.add_argument("--max-steps", type=int, default=10000,
                    help="steps (step mode) or frames (realtime mode) before a game is stopped")
    args = ap.parse_args()

    unit = "frames" if args.mode == "realtime" else "steps"
    print(f"{args.mode} mode, {args.games} games per agent, at most {args.max_steps} {unit} each\n")
    print(f"| Agent | Levels cleared | Mean score | Dots eaten | Mean {unit} |")
    print("|---|---:|---:|---:|---:|")
    for name in AGENTS:
        agent = load(name)
        games = [play(agent, seed, args.max_steps, args.mode == "realtime") for seed in range(args.games)]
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
