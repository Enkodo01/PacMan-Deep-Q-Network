"""Play Pac-Man with the arrow keys, or watch an agent play, in a window.

    python main.py                                    # play: arrow keys, P to pause, R to restart
    python main.py --agent dqn --games 3              # watch the DQN trained on the default maze
    python main.py --agent dqn-multimaze --maze-seed 1000
    python main.py --agent planner --map maps/test1.npy

Training has its own scripts (train_dqn.py, train_qlearning.py) and benchmark.py
measures the agents without a window.
"""

import argparse
import contextlib
import io

import numpy as np

from ai_agent import QLearningAgent, RuleBasedAgent
from dqn import DQNAgent
from game import PacmanGame
from map import generate_maze, validate_map
from planner import PlannerAgent

AGENTS = {
    "dqn": (DQNAgent, "models/dqn.pt"),
    "dqn-multimaze": (DQNAgent, "models/dqn_multimaze.pt"),
    "planner": (PlannerAgent, None),
    "rule": (RuleBasedAgent, None),
    "qlearning": (QLearningAgent, "models/qlearning.pkl"),
}


def make_agent(name: str, model: str | None = None):
    cls, default_path = AGENTS[name]
    path = model or default_path
    if cls is DQNAgent:
        return DQNAgent(path)
    agent = cls()
    if path:
        with contextlib.redirect_stdout(io.StringIO()):
            agent.load(path)
    return agent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent", choices=sorted(AGENTS), default=None,
                    help="agent to watch (default: play yourself)")
    ap.add_argument("--model", type=str, default=None, help="model file for the agent")
    ap.add_argument("--games", type=int, default=None, help="stop after this many games")
    ap.add_argument("--seed", type=int, default=0, help="seed of the first game")
    maze = ap.add_mutually_exclusive_group()
    maze.add_argument("--map", type=str, default=None, help="maze saved as .npy (see map.py)")
    maze.add_argument("--maze-seed", type=int, default=None, help="generated maze (map.generate_maze)")
    args = ap.parse_args()

    layout = None
    if args.map:
        layout = np.load(args.map)
        validate_map(layout, verbose=False)
    elif args.maze_seed is not None:
        layout = generate_maze(args.maze_seed)

    agent = make_agent(args.agent, args.model) if args.agent else None
    results = PacmanGame(use_ai=agent is not None, ai_agent=agent, maze=layout,
                         seed=args.seed).run(args.games)
    if results:
        wins = sum(r["win"] for r in results)
        print(f"{wins}/{len(results)} levels cleared, mean score "
              f"{np.mean([r['score'] for r in results]):.0f}")


if __name__ == "__main__":
    main()
