"""Train the tabular Q-learning baseline on the default maze.

Same rewards as the DQN (dqn.reward: game points / 20, +50 for clearing the level,
-25 for a death, -0.01 per move), and starving for STEPS_WITHOUT_FOOD moves ends the
game like a death. Exploration falls linearly from --eps-start to --eps-end. Every
--eval-every games, the greedy policy plays the DQN's 30 evaluation games; q_best.pkl
keeps the table with the best win rate (and, at 80 % or more, the best score), and every
evaluation is appended to log.csv.

    python train_qlearning.py --out runs/qlearning
"""

import argparse
import csv
import os
import random
import time

import numpy as np

from ai_agent import QLearningAgent
from dqn import REWARD_DEATH, STEPS_WITHOUT_FOOD, reward
from game import GameState
from train_dqn import EVAL_SEED, MAX_GAME_STEPS, TRAIN_SEED, checkpoint_key

FIELDS = ["games", "steps", "epsilon", "states", "train_win_rate", "eval_win_rate",
          "eval_score", "eval_dots", "minutes"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--eps-start", type=float, default=0.1)
    ap.add_argument("--eps-end", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-games", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="runs/qlearning")
    return ap.parse_args(argv)


def evaluate(agent, games: int) -> dict:
    epsilon, agent.epsilon = agent.epsilon, 0.0
    results = []
    for k in range(games):
        random.seed(EVAL_SEED + k)
        env = GameState(seed=EVAL_SEED + k)
        while not (env.game_over or env.steps_since_food >= STEPS_WITHOUT_FOOD
                   or env.steps >= MAX_GAME_STEPS):
            env.update(agent.get_action(None, env))
        results.append(env)
    agent.epsilon = epsilon
    return {"win_rate": float(np.mean([e.win for e in results])),
            "score": float(np.mean([e.score for e in results])),
            "dots": float(np.mean([1 - e.remaining_dots / e.total_dots for e in results]))}


def play_and_learn(agent, env) -> None:
    """One training game; the table is updated after every move."""
    state, valid = agent.state(env), agent.valid_actions(env)
    while True:
        action = agent.get_action(None, env)
        points, done, info = env.update(action)
        starved = not done and env.steps_since_food >= STEPS_WITHOUT_FOOD
        r = reward(points, info)
        if starved and not info["died"]:
            r += REWARD_DEATH
        terminal = info["died"] or done or starved
        next_state, next_valid = agent.state(env), agent.valid_actions(env)
        agent.learn(state, action, r, next_state, next_valid, terminal)
        if done or starved or env.steps >= MAX_GAME_STEPS:
            return
        state, valid = next_state, next_valid


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    agent = QLearningAgent(learning_rate=args.lr, gamma=args.gamma)
    log_path = os.path.join(args.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(FIELDS)
    start, steps, wins, best_key = time.time(), 0, [], None

    for game in range(1, args.games + 1):
        agent.epsilon = args.eps_start + (args.eps_end - args.eps_start) * (game - 1) / max(1, args.games - 1)
        env = GameState(seed=TRAIN_SEED + args.seed * 10_000_000 + game)
        play_and_learn(agent, env)
        steps += env.steps
        wins.append(env.win)

        if game % args.eval_every == 0 or game == args.games:
            ev = evaluate(agent, args.eval_games)
            row = {"games": game, "steps": steps, "epsilon": round(agent.epsilon, 4),
                   "states": len(agent.q_table),
                   "train_win_rate": round(float(np.mean(wins[-args.eval_every:])), 3),
                   "eval_win_rate": round(ev["win_rate"], 3), "eval_score": round(ev["score"], 1),
                   "eval_dots": round(ev["dots"], 3),
                   "minutes": round((time.time() - start) / 60, 1)}
            with open(log_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
            print(f"{game:>6} games | eps {agent.epsilon:.3f} | {len(agent.q_table)} states | "
                  f"train win {row['train_win_rate']} | eval win {ev['win_rate']:.2f} "
                  f"score {ev['score']:.0f} dots {ev['dots']:.2f} | {row['minutes']} min",
                  flush=True)
            agent.save(os.path.join(args.out, "q_last.pkl"))
            key = checkpoint_key(ev)
            if best_key is None or key > best_key:
                best_key = key
                agent.save(os.path.join(args.out, "q_best.pkl"))
    print(f"done: best table {best_key}")


if __name__ == "__main__":
    main()
