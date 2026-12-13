"""Train the DQN on the default maze.

Double DQN with 3-step returns, a dueling network, prioritized replay, and potential-based
shaping toward the nearest food. Sixteen games run side by side in this process and their
actions are chosen in one batch. At regular intervals the greedy policy plays a fixed set
of games; every evaluation is appended to log.csv, and best.pt keeps the checkpoint with
the best win rate, or, once 80 % of the games are won, the best score.

With --demo-games N, the run follows DQfD (Hester et al., 2018): N games of the search
planner are recorded as demonstrations, with the same rewards as the agent's games, and
kept in the replay memory for good. The network is first trained on them alone, then
learns from its own games as usual. On demonstrations, a large-margin loss pushes the
value of the planner's action above the others by `--margin`. With --train-maps N, every game,
demonstrations included, is played on a maze drawn from the default one and N mazes
from map.generate_maze (maze seeds 0 to N-1), and with --val-maps M the evaluations
play on M other generated mazes (maze seeds 2000, 2001, ...). The benchmark tests on
maze seeds 1000 and up, which training never sees. A second run can start from
a checkpoint with --init and let that loss fade with --margin-decay-steps, so the agent
can drift away from the planner where it pays, for instance to chase frightened ghosts.

    python train_dqn.py --steps 5000000 --out runs/dqn
    python train_dqn.py --demo-games 300 --pretrain-updates 20000 --eps-start 0.1 \\
        --eps-end 0.01 --eps-steps 500000 --weight-decay 1e-5 --out runs/dqfd
    python train_dqn.py --init runs/dqfd/best.pt --demo-games 300 --pretrain-updates 0 \
        --margin-decay-steps 1000000 --eps-start 0.05 --eps-end 0.01 --eps-steps 500000 \
        --weight-decay 1e-5 --out runs/dqfd_finetune
"""

import argparse
import csv
import json
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from dqn import (NUM_ACTIONS, REWARD_DEATH, SHAPING_SCALE, STEPS_WITHOUT_FOOD, QNetwork,
                 ReplayMemory, default_device, encode, greedy_actions, potential, reward,
                 unpack, valid_action_values)
from game import GameState
from map import generate_maze
from planner import PlannerAgent

EVAL_SEED = 10_000        # evaluation games use seeds 10000, 10001, ...
DEMO_SEED = 20_000        # demonstration games use seeds 20000, 20001, ...
TRAIN_SEED = 1_000_000    # training games use seeds from here on
VAL_MAZE_SEED = 2000      # validation mazes; training mazes use maze seeds 0 to N-1
MAX_GAME_STEPS = 5000
WIN_TARGET = 0.8          # best.pt: highest score among evaluations winning this often

LOG_FIELDS = ["env_steps", "updates", "epsilon", "beta", "games", "train_win_rate",
              "train_dots", "loss", "q_mean", "eval_win_rate", "eval_score", "eval_dots",
              "eval_steps", "steps_per_sec", "minutes"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=5_000_000, help="environment steps in total")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--buffer", type=int, default=400_000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--updates-per-step", type=int, default=1,
                    help="gradient updates per batch of --envs environment steps")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--n-step", type=int, default=3)
    ap.add_argument("--learn-start", type=int, default=20_000)
    ap.add_argument("--target-every", type=int, default=2000, help="updates between target syncs")
    ap.add_argument("--eps-start", type=float, default=1.0)
    ap.add_argument("--eps-end", type=float, default=0.05)
    ap.add_argument("--eps-steps", type=int, default=1_000_000)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--beta-start", type=float, default=0.4)
    ap.add_argument("--death-penalty", type=float, default=REWARD_DEATH)
    ap.add_argument("--shaping", type=float, default=SHAPING_SCALE,
                    help="scale of the shaping potential (0 turns shaping off)")
    ap.add_argument("--demo-games", type=int, default=0,
                    help="planner games recorded as demonstrations (0: plain DQN)")
    ap.add_argument("--pretrain-updates", type=int, default=20_000)
    ap.add_argument("--margin", type=float, default=0.8)
    ap.add_argument("--margin-weight", type=float, default=1.0)
    ap.add_argument("--margin-decay-steps", type=int, default=0,
                    help="environment steps over which the margin weight falls to 0 "
                         "(0: constant)")
    ap.add_argument("--init", type=str, default=None,
                    help="checkpoint to start from instead of a new network")
    ap.add_argument("--demo-bonus", type=float, default=1.0,
                    help="priority bonus of demonstrations")
    ap.add_argument("--train-maps", type=int, default=0,
                    help="generated mazes added to the default one for training")
    ap.add_argument("--val-maps", type=int, default=0,
                    help="evaluate on this many generated mazes instead of the default one")
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--eval-games", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default="runs/dqn")
    return ap.parse_args(argv)


def training_mazes(n: int) -> list:
    """The default maze (None) and n generated ones."""
    return [None] + [generate_maze(seed) for seed in range(n)]


def validation_mazes(n: int) -> list:
    return [generate_maze(VAL_MAZE_SEED + m) for m in range(n)] if n else [None]


def evaluate(model, device, games: int, max_steps: int = MAX_GAME_STEPS,
             mazes=(None,)) -> dict:
    """Greedy play of `games` fixed games, all advanced together; game k is played on
    mazes[k % len(mazes)]."""
    envs = [GameState(maze=mazes[k % len(mazes)], seed=EVAL_SEED + k) for k in range(games)]
    running = list(range(games))
    while running:
        encoded = [encode(envs[i]) for i in running]
        actions = greedy_actions(model, device, np.stack([e[0] for e in encoded]),
                                 np.stack([e[1] for e in encoded]))
        still = []
        for i, a in zip(running, actions):
            env = envs[i]
            env.update(int(a))
            if not (env.game_over or env.steps_since_food >= STEPS_WITHOUT_FOOD
                    or env.steps >= max_steps):
                still.append(i)
        running = still
    return {
        "win_rate": float(np.mean([e.win for e in envs])),
        "score": float(np.mean([e.score for e in envs])),
        "dots": float(np.mean([1 - e.remaining_dots / e.total_dots for e in envs])),
        "steps": float(np.mean([e.steps for e in envs])),
    }


def checkpoint_key(ev: dict) -> tuple:
    """Order evaluations: first reach WIN_TARGET, then score as much as possible."""
    if ev["win_rate"] >= WIN_TARGET:
        return (1, ev["score"])
    return (0, ev["win_rate"], ev["score"])


class NStepWriter:
    """Turns one game's stream of transitions into n-step transitions for the memory."""

    def __init__(self, memory: ReplayMemory, n: int, gamma: float, demo: bool = False):
        self.memory, self.n, self.gamma, self.demo = memory, n, gamma, demo
        self.pending = []  # (packed, scalars, action, reward)

    def _write(self, j, next_packed, next_scalars, bootstrap: bool):
        ret = 0.0
        for k, (_, _, _, r) in enumerate(self.pending[j:]):
            ret += self.gamma ** k * r
        steps = len(self.pending) - j
        discount = self.gamma ** steps if bootstrap else 0.0
        s, s_scal, a, _ = self.pending[j]
        self.memory.add(s, s_scal, a, ret, next_packed, next_scalars, discount, demo=self.demo)

    def push(self, transition, next_packed, next_scalars, terminal: bool, cut: bool):
        self.pending.append(transition)
        if terminal or cut:
            for j in range(len(self.pending)):
                self._write(j, next_packed, next_scalars, bootstrap=not terminal)
            self.pending.clear()
        elif len(self.pending) == self.n:
            self._write(0, next_packed, next_scalars, bootstrap=True)
            self.pending.pop(0)


def play_step(env, action, current, phi, writer, args):
    """Play one move and hand its transition to `writer`.

    Returns (encoding of the new state, its potential, whether the episode is over).
    Starving (STEPS_WITHOUT_FOOD steps without eating) ends the episode like a death.
    """
    points, done, info = env.update(action)
    starved = not done and env.steps_since_food >= STEPS_WITHOUT_FOOD
    terminal = info["died"] or done or starved
    cut = not terminal and env.steps >= MAX_GAME_STEPS
    nxt = encode(env)
    phi_next = 0.0 if terminal else potential(env, args.shaping)
    r = reward(points, info, args.death_penalty) + args.gamma * phi_next - phi
    if starved and not info["died"]:
        r += args.death_penalty
    writer.push((current[0], current[1], action, r), nxt[0], nxt[1], terminal, cut)
    # After a death the game goes on from the respawn position.
    return nxt, potential(env, args.shaping), done or starved or cut


def collect_demos(memory: ReplayMemory, args, mazes=(None,)) -> int:
    """Record planner games as demonstrations and freeze them; game k is played on
    mazes[k % len(mazes)]. Returns the games won."""
    planner = PlannerAgent()
    wins = 0
    for k in range(args.demo_games):
        env = GameState(maze=mazes[k % len(mazes)], seed=DEMO_SEED + k)
        writer = NStepWriter(memory, args.n_step, args.gamma, demo=True)
        current, phi, over = encode(env), potential(env, args.shaping), False
        while not over:
            action = planner.get_action(None, env)
            current, phi, over = play_step(env, action, current, phi, writer, args)
        wins += env.win
    memory.freeze_demos()
    return wins


def margin_weight(args, env_steps: int) -> float:
    """Weight of the large-margin loss, constant or falling linearly to 0."""
    if args.margin_decay_steps <= 0:
        return args.margin_weight
    return args.margin_weight * max(0.0, 1.0 - env_steps / args.margin_decay_steps)


def learn_step(model, target, optimizer, memory, args, beta, device, weight=None):
    """One gradient update. Returns (loss, mean Q of the sampled actions).

    `weight` is the weight of the large-margin loss (default: --margin-weight)."""
    weight = args.margin_weight if weight is None else weight
    idx, batch, weights = memory.sample(args.batch, beta)
    s, s_scal, a, ret, s2, s2_scal, disc, demo = (torch.from_numpy(x).to(device) for x in batch)
    b = len(idx)
    x = unpack(torch.cat([s, s2]), torch.cat([s_scal, s2_scal]))
    q_all = model(x)
    q_s = q_all[:b]
    q = q_s.gather(1, a[:, None]).squeeze(1)
    with torch.no_grad():
        best_next = q_all[b:].argmax(dim=1, keepdim=True)
        q_next = target(x[b:]).gather(1, best_next).squeeze(1)
        y = ret + disc * q_next
    w = torch.from_numpy(weights).to(device)
    loss = (w * F.smooth_l1_loss(q, y, reduction="none")).mean()
    if weight > 0 and bool(demo.any()):
        margins = args.margin * (1.0 - F.one_hot(a, NUM_ACTIONS).float())
        large_margin = (q_s + margins).max(dim=1).values - q
        demo_f = demo.float()
        loss = loss + weight * (large_margin * demo_f).sum() / demo_f.sum()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    memory.update_priorities(idx, (y - q).detach().abs().cpu().numpy())
    return loss.item(), q.detach().mean().item()


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device) if args.device else default_device()
    print(f"device: {device}", flush=True)

    model = QNetwork().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
    target = QNetwork().to(device)
    target.load_state_dict(model.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1.5e-4,
                                 weight_decay=args.weight_decay)
    memory = ReplayMemory(args.buffer, alpha=args.alpha, demo_bonus=args.demo_bonus,
                          seed=args.seed)

    train_mazes = training_mazes(args.train_maps)
    val_mazes = validation_mazes(args.val_maps)
    if args.train_maps or args.val_maps:
        print(f"mazes: {len(train_mazes)} for training, {len(val_mazes)} for evaluation",
              flush=True)

    log_path = os.path.join(args.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(LOG_FIELDS)
    start = time.time()
    best_key = None
    losses, q_means = deque(maxlen=1000), deque(maxlen=1000)
    recent_games = deque(maxlen=100)  # (win, score, dots)
    env_steps, updates, games_played = 0, 0, 0

    def report(epsilon, beta, speed):
        nonlocal best_key
        model.eval()
        ev = evaluate(model, device, args.eval_games, mazes=val_mazes)
        model.train()
        games = list(recent_games)
        row = {
            "env_steps": env_steps, "updates": updates,
            "epsilon": round(epsilon, 4), "beta": round(beta, 4), "games": games_played,
            "train_win_rate": round(float(np.mean([g[0] for g in games])), 3) if games else "",
            "train_dots": round(float(np.mean([g[2] for g in games])), 3) if games else "",
            "loss": round(float(np.mean(losses)), 5) if losses else "",
            "q_mean": round(float(np.mean(q_means)), 3) if q_means else "",
            "eval_win_rate": round(ev["win_rate"], 3), "eval_score": round(ev["score"], 1),
            "eval_dots": round(ev["dots"], 3), "eval_steps": round(ev["steps"], 1),
            "steps_per_sec": round(speed), "minutes": round((time.time() - start) / 60, 1),
        }
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=LOG_FIELDS).writerow(row)
        print(f"{env_steps:>9} steps | eps {epsilon:.3f} | train win {row['train_win_rate']} "
              f"dots {row['train_dots']} | eval win {ev['win_rate']:.2f} score {ev['score']:.0f} "
              f"dots {ev['dots']:.2f} | {speed:.0f} steps/s | {row['minutes']} min", flush=True)
        meta = {"env_steps": env_steps, "eval": ev, "config": vars(args)}
        torch.save({"model": model.state_dict(), "meta": meta}, os.path.join(args.out, "last.pt"))
        key = checkpoint_key(ev)
        if best_key is None or key > best_key:
            best_key = key
            torch.save({"model": model.state_dict(), "meta": meta},
                       os.path.join(args.out, "best.pt"))

    if args.demo_games:
        wins = collect_demos(memory, args, train_mazes)
        print(f"demonstrations: {memory.n_demos} transitions from {args.demo_games} planner "
              f"games ({wins} won), {(time.time() - start) / 60:.1f} min", flush=True)
        for _ in range(args.pretrain_updates):
            loss, q_mean = learn_step(model, target, optimizer, memory, args,
                                      args.beta_start, device)
            updates += 1
            losses.append(loss)
            q_means.append(q_mean)
            if updates % args.target_every == 0:
                target.load_state_dict(model.state_dict())
    if args.demo_games or args.init:
        report(args.eps_start, args.beta_start, 0.0)

    next_seed = TRAIN_SEED + args.seed * 10_000_000

    def new_game():
        nonlocal next_seed
        maze = train_mazes[rng.integers(len(train_mazes))] if args.train_maps else None
        next_seed += 1
        return GameState(maze=maze, seed=next_seed - 1)

    envs = [new_game() for _ in range(args.envs)]
    writers = [NStepWriter(memory, args.n_step, args.gamma) for _ in envs]
    current = [encode(e) for e in envs]
    phis = [potential(e, args.shaping) for e in envs]
    next_eval = args.eval_every
    window_start, window_steps = time.time(), 0

    while env_steps < args.steps:
        progress = min(1.0, env_steps / args.eps_steps)
        epsilon = args.eps_start + (args.eps_end - args.eps_start) * progress
        beta = min(1.0, args.beta_start + (1.0 - args.beta_start) * env_steps / args.steps)

        greedy = greedy_actions(model, device, np.stack([c[0] for c in current]),
                                np.stack([c[1] for c in current]))
        explore = rng.random(args.envs) < epsilon
        for i in range(args.envs):
            env = envs[i]
            if explore[i]:
                valid = valid_action_values(env) or list(range(NUM_ACTIONS))
                action = int(valid[rng.integers(len(valid))])
            else:
                action = int(greedy[i])
            current[i], phis[i], over = play_step(env, action, current[i], phis[i],
                                                  writers[i], args)
            if over:
                recent_games.append((env.win, env.score, 1 - env.remaining_dots / env.total_dots))
                games_played += 1
                envs[i] = env = new_game()
                current[i], phis[i] = encode(env), potential(env, args.shaping)
        env_steps += args.envs
        window_steps += args.envs

        if len(memory) >= args.learn_start:
            for _ in range(args.updates_per_step):
                loss, q_mean = learn_step(model, target, optimizer, memory, args, beta, device,
                                          margin_weight(args, env_steps))
                updates += 1
                losses.append(loss)
                q_means.append(q_mean)
                if updates % args.target_every == 0:
                    target.load_state_dict(model.state_dict())

        if env_steps >= next_eval or env_steps >= args.steps:
            next_eval += args.eval_every
            report(epsilon, beta, window_steps / (time.time() - window_start))
            window_start, window_steps = time.time(), 0

    print(f"done: best checkpoint {best_key}")


if __name__ == "__main__":
    main()
