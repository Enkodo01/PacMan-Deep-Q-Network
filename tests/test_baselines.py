import random

import pytest

import main
import train_qlearning
from ai_agent import QLearningAgent
from game import GHOST_DOOR, PACMAN_START, UNREACHABLE, Direction, GameState


def test_distance_and_food_distance_from_a_cell():
    g = GameState(seed=0)
    assert g.distance(PACMAN_START, PACMAN_START) == 0
    assert g.distance(PACMAN_START, (16, 8)) == 1
    assert g.distance(PACMAN_START, GHOST_DOOR) == UNREACHABLE
    assert g.nearest_food_distance((16, 8)) == 0  # a dot on that cell


def test_qlearning_state_marks_walls_and_food():
    agent = QLearningAgent()
    g = GameState(seed=0)
    state = agent.state(g)
    assert len(state) == 5
    for d in Direction:
        is_open = g.is_open(g.next_cell(PACMAN_START, d))
        assert state[d.value][0] == int(is_open)
    assert state[4] in agent.valid_actions(g)


def test_qlearning_only_chooses_open_moves():
    random.seed(0)
    agent = QLearningAgent()
    agent.epsilon = 0.5
    g = GameState(seed=0)
    for _ in range(50):
        assert agent.get_action(None, g) in agent.valid_actions(g)
        g.update(agent.get_action(None, g))


def test_qlearning_update():
    agent = QLearningAgent(learning_rate=0.5, gamma=0.9)
    agent.q_table["s2"][1] = 10.0
    agent.learn("s1", 0, 1.0, "s2", [1, 2], done=False)
    assert agent.q_table["s1"][0] == pytest.approx(0.5 * (1 + 0.9 * 10))
    agent.learn("s1", 0, 1.0, "s2", [1, 2], done=True)
    assert agent.q_table["s1"][0] == pytest.approx(5.0 + 0.5 * (1 - 5.0))


def test_qlearning_training_run_and_reload(tmp_path):
    out = tmp_path / "q"
    train_qlearning.main(["--games", "4", "--eval-every", "2", "--eval-games", "1",
                          "--out", str(out)])
    assert len((out / "log.csv").read_text().strip().splitlines()) == 3
    agent = QLearningAgent()
    agent.load(out / "q_best.pkl")
    assert len(agent.q_table) > 0


def test_main_builds_every_agent():
    for name in main.AGENTS:
        agent = main.make_agent(name)
        assert agent.get_action(None, GameState(seed=0)) in range(4)


def test_select_checkpoint_picks_the_better_model(tmp_path):
    import select_checkpoint
    empty = QLearningAgent()
    empty.q_table["unused"][0] = 0.0
    empty.save(tmp_path / "empty.pkl")
    chosen = select_checkpoint.main(["--games", "2", "models/qlearning.pkl", str(tmp_path / "empty.pkl")])
    assert chosen == "models/qlearning.pkl"
