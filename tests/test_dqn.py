import numpy as np
import pytest
import torch

import dqn
from dqn import NUM_PLANES, QNetwork, ReplayMemory, SumTree, encode, reward, unpack
from game import EYES, FRIGHTENED_STEPS, GHOST_STARTS, PACMAN_START, Direction, GameState
import train_dqn
from train_dqn import NStepWriter, collect_demos, learn_step, margin_weight, parse_args


def decoded(game):
    packed, scalars = encode(game)
    return unpack(torch.from_numpy(packed[None]), torch.from_numpy(scalars[None]))[0].numpy()


def test_encoding_planes():
    g = GameState(seed=0)
    x = decoded(g)
    assert x.shape == (NUM_PLANES, 22, 19)
    assert (x[0] == (g.maze == 0)).all()
    assert x[1].sum() == 179 and x[2].sum() == 4
    assert x[3][PACMAN_START] == 1 and x[3].sum() == 1
    assert x[4][16, 10] == 1                      # Pac-Man faces left: behind is the right
    assert x[5].sum() == 4 and x[7].sum() == 0    # all four ghosts dangerous
    assert x[5][GHOST_STARTS[0]] == 1 and x[6][8, 10] == 1   # Blinky faces left
    assert (x[9] == 0).all() and (x[10] == 1).all()          # not frightened, scatter
    assert (x[11] == 0).all()                                # has not been hungry yet
    g.maze[(g.maze == 1) | (g.maze == 3)] = 2                # nothing left to eat
    for _ in range(30):
        g.update(None)
    assert g.steps_since_food == 30
    x = decoded(g)
    assert np.allclose(x[11], g.steps_since_food / dqn.STEPS_WITHOUT_FOOD)


def test_encoding_frightened_and_eyes():
    g = GameState(seed=0)
    g._frighten()
    g.ghost_states[1] = EYES
    x = decoded(g)
    assert x[5].sum() == 0
    assert x[7].sum() == 3        # the eyes are left out
    assert np.allclose(x[9], g.frightened_steps_remaining / FRIGHTENED_STEPS)


def test_rewards():
    base = {"died": False, "win": False}
    assert reward(0, base) == pytest.approx(-0.01)
    assert reward(10, base) == pytest.approx(0.49)            # dot
    assert reward(200 + 400, base) == pytest.approx(29.99)    # two ghosts in a row
    assert reward(0, {**base, "died": True}) == pytest.approx(-25.01)
    assert reward(10, {**base, "win": True}) == pytest.approx(50.49)


def test_nearest_food_distance_and_potential():
    g = GameState(seed=0)
    assert g.nearest_food_distance() == 0          # Pac-Man starts on a dot
    g.maze[16, 9] = 2
    assert g.nearest_food_distance() == 1
    near = dqn.potential(g)
    g.maze[16, 8] = g.maze[16, 10] = g.maze[15, 9] = 2
    assert g.nearest_food_distance() == 2
    assert dqn.potential(g) == pytest.approx(near - dqn.SHAPING_SCALE / dqn.SHAPING_RANGE)
    g.maze[(g.maze == 1) | (g.maze == 3)] = 2
    assert g.nearest_food_distance() == 0


def test_shaping_reaches_the_tunnel():
    g = GameState(seed=0)
    g.maze[(g.maze == 1) | (g.maze == 3)] = 2
    g.maze[10, 17] = 1
    g._pac = (10, 1)
    assert g.nearest_food_distance() == 3          # through the tunnel, not across the maze


def test_checkpoint_order():
    from train_dqn import checkpoint_key
    evs = [{"win_rate": 0.5, "score": 9000}, {"win_rate": 0.7, "score": 2000},
           {"win_rate": 0.8, "score": 2500}, {"win_rate": 0.9, "score": 2400}]
    assert max(evs, key=checkpoint_key) == evs[2]
    assert max(evs[:2], key=checkpoint_key) == evs[1]


def test_network_shape():
    q = QNetwork()(torch.zeros(5, NUM_PLANES, 22, 19))
    assert q.shape == (5, 4)


def test_sum_tree_samples_in_proportion():
    tree = SumTree(5)
    tree.update(np.arange(5), np.array([1.0, 0.0, 2.0, 3.0, 4.0]))
    assert tree.total == 10.0
    u = np.random.default_rng(0).random(100_000) * tree.total
    counts = np.bincount(tree.find(u), minlength=5) / len(u)
    assert np.allclose(counts, [0.1, 0.0, 0.2, 0.3, 0.4], atol=0.01)


def test_sum_tree_update_with_repeated_indices():
    tree = SumTree(8)
    tree.update(np.array([3, 3, 5]), np.array([1.0, 2.0, 4.0]))
    assert tree.total == 6.0


def make_writer(n=3, gamma=0.5):
    memory = ReplayMemory(16)
    return memory, NStepWriter(memory, n=n, gamma=gamma)


def push(writer, rewards, terminal_at=None, cut_at=None):
    s = np.zeros(dqn.PACKED_BYTES, np.uint8)
    sc = np.zeros(dqn.NUM_SCALARS, np.float32)
    for t, r in enumerate(rewards):
        writer.push((s, sc, t, r), s, sc, terminal=t == terminal_at, cut=t == cut_at)


def test_n_step_returns():
    memory, writer = make_writer()
    push(writer, [1, 2, 4, 8])
    assert len(memory) == 2
    assert memory.ret[0] == 1 + 0.5 * 2 + 0.25 * 4 and memory.discount[0] == 0.125
    assert memory.ret[1] == 2 + 0.5 * 4 + 0.25 * 8


def test_n_step_stops_at_terminal():
    memory, writer = make_writer()
    push(writer, [1, 2, -10], terminal_at=2)
    assert list(memory.action[:3]) == [0, 1, 2]
    assert list(memory.ret[:3]) == [1 + 1 - 2.5, 2 - 5, -10]
    assert list(memory.discount[:3]) == [0, 0, 0]


def test_n_step_cut_bootstraps():
    memory, writer = make_writer()
    push(writer, [1, 2], cut_at=1)
    assert list(memory.ret[:2]) == [2, 2]
    assert list(memory.discount[:2]) == [0.25, 0.5]


def test_replay_sampling_and_priorities():
    memory = ReplayMemory(100, seed=0)
    s = np.zeros(dqn.PACKED_BYTES, np.uint8)
    for i in range(50):
        memory.add(s, np.zeros(dqn.NUM_SCALARS, np.float32), i % 4, float(i), s, np.zeros(dqn.NUM_SCALARS, np.float32), 0.9)
    idx, batch, w = memory.sample(32, beta=0.4)
    assert idx.max() < 50 and w.max() == 1.0
    memory.update_priorities(np.arange(50), np.where(np.arange(50) == 7, 100.0, 0.0))
    idx, _, _ = memory.sample(32, beta=0.4)
    assert (idx == 7).mean() > 0.9


def fill(memory, count, demo=False, action=0):
    s = np.zeros(dqn.PACKED_BYTES, np.uint8)
    sc = np.zeros(dqn.NUM_SCALARS, np.float32)
    for _ in range(count):
        memory.add(s, sc, action, 1.0, s, sc, 0.0, demo=demo)


def test_demonstrations_are_never_overwritten():
    memory = ReplayMemory(10, seed=0)
    fill(memory, 4, demo=True, action=3)
    memory.freeze_demos()
    fill(memory, 25, action=1)
    assert len(memory) == 10 and memory.n_demos == 4
    assert memory.is_demo[:4].all() and not memory.is_demo[4:].any()
    assert list(memory.action[:4]) == [3] * 4 and list(memory.action[4:]) == [1] * 6


def test_demonstrations_cannot_fill_the_memory():
    memory = ReplayMemory(4, seed=0)
    fill(memory, 4, demo=True)
    with pytest.raises(ValueError):
        memory.freeze_demos()


def test_demo_priority_bonus():
    memory = ReplayMemory(10, alpha=1.0, eps=0.0, demo_bonus=2.0, seed=0)
    fill(memory, 2, demo=True)
    memory.freeze_demos()
    fill(memory, 2)
    memory.update_priorities(np.arange(4), np.ones(4))
    assert list(memory.tree.get(np.arange(4))) == [3.0, 3.0, 1.0, 1.0]
    _, batch, _ = memory.sample(4, beta=0.4)
    assert batch[-1].dtype == bool


def test_large_margin_loss_raises_the_demonstrated_action():
    torch.manual_seed(0)
    args = parse_args(["--batch", "16", "--lr", "1e-3", "--margin-weight", "1.0"])
    model = QNetwork()
    target = QNetwork()
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    memory = ReplayMemory(100, seed=0)
    g = GameState(seed=0)
    packed, scalars = encode(g)
    for _ in range(32):
        memory.add(packed, scalars, 2, 0.0, packed, scalars, 0.0, demo=True)
    memory.freeze_demos()
    for _ in range(60):
        learn_step(model, target, optimizer, memory, args, 0.4, torch.device("cpu"))
    with torch.no_grad():
        q = model(unpack(torch.from_numpy(packed[None]), torch.from_numpy(scalars[None])))[0]
    others = torch.cat([q[:2], q[3:]])
    assert q[2] >= others.max() + 0.5 * args.margin


def test_margin_weight_decay():
    constant = parse_args(["--margin-weight", "2.0"])
    assert margin_weight(constant, 10**9) == 2.0
    fading = parse_args(["--margin-weight", "2.0", "--margin-decay-steps", "1000"])
    assert margin_weight(fading, 0) == 2.0
    assert margin_weight(fading, 250) == 1.5
    assert margin_weight(fading, 1000) == margin_weight(fading, 5000) == 0.0


def test_training_starts_from_a_checkpoint(tmp_path):
    torch.manual_seed(1)
    start = QNetwork()
    path = tmp_path / "start.pt"
    torch.save({"model": start.state_dict()}, path)
    out = tmp_path / "run"
    train_dqn.main(["--init", str(path), "--steps", "0", "--eval-games", "1",
                    "--device", "cpu", "--out", str(out)])
    saved = torch.load(out / "last.pt", map_location="cpu", weights_only=False)["model"]
    assert all(torch.equal(saved[k], v) for k, v in start.state_dict().items())


def test_collect_demos_records_won_planner_games():
    args = parse_args(["--demo-games", "2"])
    memory = ReplayMemory(50_000, seed=0)
    wins = collect_demos(memory, args)
    assert wins == 2
    assert memory.n_demos == len(memory) > 500 and memory.is_demo[: memory.n_demos].all()
    # each won game ends with a terminal transition carrying the win bonus
    assert (memory.discount[: memory.n_demos] == 0).sum() >= 2
    assert memory.ret[: memory.n_demos].max() > dqn.REWARD_WIN * 0.9


def test_agent_plays():
    agent = dqn.DQNAgent(device=torch.device("cpu"))
    g = GameState(seed=0)
    assert agent.get_action(None, g) in [d.value for d in Direction]


def test_maze_pools_are_disjoint():
    train = train_dqn.training_mazes(5)
    val = train_dqn.validation_mazes(3)
    assert train[0] is None and len(train) == 6 and len(val) == 3
    keys = {m.tobytes() for m in train[1:]}
    assert not keys & {m.tobytes() for m in val}
    assert train_dqn.validation_mazes(0) == [None]


def test_multi_maze_run(tmp_path):
    out = tmp_path / "run"
    train_dqn.main(["--train-maps", "3", "--val-maps", "2", "--demo-games", "4",
                    "--pretrain-updates", "5", "--steps", "64", "--envs", "4",
                    "--eval-every", "64", "--eval-games", "2", "--batch", "8",
                    "--buffer", "5000", "--device", "cpu", "--out", str(out)])
    rows = (out / "log.csv").read_text().strip().splitlines()
    assert len(rows) == 3  # header, after pretraining, after 64 steps
