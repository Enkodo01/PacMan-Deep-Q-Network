import random
from collections import deque

import pytest

import game as G
from game import ACTIVE, EYES, IN_HOUSE, LEAVING, Direction, GameState


def released_game(seed=0):
    """A fresh game after one step, with Pinky already let out."""
    g = GameState(seed=seed)
    g.update(None)
    return g


def count_moves(g, ghost, steps):
    """Number of cell moves `ghost` makes in `steps` steps, with the ghosts held in place."""
    moves = [0, 0, 0, 0]

    def fake_move(i):
        moves[i] += 1

    g._move_ghost = fake_move
    g._check_contacts = lambda info: False
    for _ in range(steps):
        g.update(None)
    return moves[ghost]


# --- Layout -------------------------------------------------------------------

def test_door_is_a_wall_for_pacman():
    g = GameState()
    assert g.maze[G.GHOST_DOOR] == G.WALL
    assert Direction.DOWN not in g.get_valid_directions(G.HOUSE_EXIT)


def test_every_dot_is_reachable_by_pacman():
    g = GameState()
    seen = {G.PACMAN_START}
    queue = deque(seen)
    while queue:
        cell = queue.popleft()
        for d in Direction:
            n = g.next_cell(cell, d)
            if g.is_open(n) and n not in seen:
                seen.add(n)
                queue.append(n)
    food = {(r, c) for r in range(g.height) for c in range(g.width)
            if g.maze[r, c] in (G.DOT, G.POWER_PELLET)}
    assert len(food) == g.total_dots == 183
    assert food <= seen
    assert not seen & {G.HOUSE_CENTER, (10, 8), (10, 10)}


def test_tunnel_cells():
    g = GameState()
    assert sorted(g._tunnel) == [(10, c) for c in (0, 1, 2, 3, 15, 16, 17, 18)]
    assert g.next_cell((10, 0), Direction.LEFT) == (10, 18)


# --- Speeds -------------------------------------------------------------------

def test_timing_constants():
    assert [d for _, d in G.MODE_SCHEDULE] == [53, 152, 53, 152, 38, 152, 38, None]
    assert G.FRIGHTENED_STEPS == 45
    assert G.RELEASE_TIMEOUT_STEPS == 30


@pytest.mark.parametrize("setup, expected", [
    ("normal", 150),      # 0.75 / 0.80 = 15/16
    ("frightened", 100),  # 0.50 / 0.80 = 5/8
    ("tunnel", 80),       # 0.40 / 0.80 = 1/2
    ("eyes", 320),        # 2 cells per step
])
def test_ghost_speed(setup, expected):
    g = GameState()
    if setup == "frightened":
        g._frightened[0] = True
        g.frightened_steps_remaining = 10 ** 6
    elif setup == "tunnel":
        g._ghost_pos[0] = (10, 1)
    elif setup == "eyes":
        g.ghost_states[0] = EYES
    assert count_moves(g, 0, 160) == expected


def test_ghosts_in_the_house_do_not_move():
    g = GameState()
    g._update_house = lambda: None
    assert count_moves(g, 3, 50) == 0


# --- Scatter / chase ---------------------------------------------------------

def test_mode_schedule_and_reversals():
    g = GameState()
    changes = []
    for step in range(1, 1000):
        before = g._mode_index
        g._reverse_pending = [False] * 4
        g._advance_mode_timer()
        if g._mode_index != before:
            changes.append((step, g.mode))
            assert g._reverse_pending == [True, False, False, False]  # only Blinky is out
    assert changes == [(53, "chase"), (205, "scatter"), (258, "chase"), (410, "scatter"),
                       (448, "chase"), (600, "scatter"), (638, "chase")]


def test_mode_timer_pauses_while_frightened():
    g = GameState()
    g._check_contacts = lambda info: False
    g._frighten()
    for _ in range(10):
        g.update(None)
    assert g._mode_timer == 0
    g.frightened_steps_remaining = 1  # runs out at the start of the next step
    g.update(None)
    assert not any(g.ghosts_frightened)
    g.update(None)
    assert g._mode_timer == 2


def test_reversal_sends_the_ghost_back():
    g = GameState()
    g._ghost_pos[0] = (4, 9)
    g.ghosts_directions[0] = Direction.RIGHT
    g._reverse_pending[0] = True
    assert g._choose_active_direction(0) == Direction.LEFT
    assert not g._reverse_pending[0]


def test_ghosts_never_turn_back_on_their_own():
    g = GameState()
    g._ghost_pos[0] = (4, 9)   # junction: left, right and down are open
    g.ghosts_directions[0] = Direction.RIGHT
    g._pac = (4, 4)            # Blinky's target is behind him
    g._mode_index = 1          # chase
    assert g._choose_active_direction(0) != Direction.LEFT


# --- Targets --------------------------------------------------------------------

def test_chase_targets():
    g = GameState()
    g._mode_index = 1
    g._pac = (14, 10)
    g.pacman_direction = Direction.LEFT
    g._ghost_pos[0] = (4, 6)
    assert g._ghost_target(0) == (14, 10)
    assert g._ghost_target(1) == (14, 6)
    # Mirror of Blinky (4, 6) through (14, 8).
    assert g._ghost_target(2) == (24, 10)


def test_clyde_uses_straight_line_distance():
    g = GameState()
    g._mode_index = 1
    g._pac = (14, 10)
    g._ghost_pos[3] = (20, 15)  # Manhattan 11, straight line sqrt(61) < 8
    assert g._ghost_target(3) == g._scatter_corners[3]
    g._ghost_pos[3] = (20, 17)  # straight line sqrt(85) > 8
    assert g._ghost_target(3) == (14, 10)


def test_scatter_corners():
    g = GameState()
    assert g.mode == "scatter"
    h, w = g.height, g.width
    assert [g._ghost_target(i) for i in range(4)] == [(-2, w - 1), (-2, 0), (h + 1, w - 1), (h + 1, 0)]


# --- Ghost house --------------------------------------------------------------

def test_pinky_leaves_at_once():
    g = released_game()
    assert g.ghost_states[1:] == [LEAVING, IN_HOUSE, IN_HOUSE]


def test_dot_counters_release_inky_then_clyde():
    g = released_game()
    for limit, ghost in ((30, 2), (60, 3)):
        for _ in range(limit - 1):
            g._count_dot_for_house()
            g._release_timer = 0
            g._update_house()
        assert g.ghost_states[ghost] == IN_HOUSE
        g._count_dot_for_house()
        g._update_house()
        assert g.ghost_states[ghost] == LEAVING


def test_release_after_four_seconds_without_food():
    g = released_game()
    g._release_timer = 0
    for _ in range(29):
        g._update_house()
    assert g.ghost_states[2] == IN_HOUSE
    g._update_house()
    assert g.ghost_states[2] == LEAVING


def test_shared_counter_after_a_death():
    g = released_game()
    g._place_actors()
    g._shared_counter_active = True
    released_at = {}
    for dot in range(1, 40):
        g._count_dot_for_house()
        g._release_timer = 0
        g._update_house()
        for i in (1, 2, 3):
            if g.ghost_states[i] == LEAVING and i not in released_at:
                released_at[i] = dot
    assert released_at == {1: 7, 2: 17, 3: 32}
    assert not g._shared_counter_active


@pytest.mark.parametrize("ghost, path", [
    (1, [(9, 9), (8, 9)]),
    (2, [(10, 9), (9, 9), (8, 9)]),
    (3, [(10, 9), (9, 9), (8, 9)]),
])
def test_way_out_of_the_house(ghost, path):
    g = GameState()
    g.ghost_states[ghost] = LEAVING
    cells = []
    for _ in path:
        g._move_ghost(ghost)
        cells.append(g._ghost_pos[ghost])
    assert cells == path
    assert g.ghost_states[ghost] == ACTIVE
    assert g.ghosts_directions[ghost] == Direction.LEFT


# --- Frightened ghosts and eyes ---------------------------------------------

def test_power_pellet_frightens_and_reverses():
    g = GameState()
    g._pac = (16, 2)
    g.pacman_direction = Direction.LEFT
    _, _, info = g.update(None)   # eats the pellet at (16, 1)
    assert info["pellets"] == 1
    assert g.ghosts_frightened == [True] * 4
    assert g.frightened_steps_remaining == G.FRIGHTENED_STEPS
    for _ in range(G.FRIGHTENED_STEPS - 1):
        g.update(Direction.RIGHT)
    assert any(g.ghosts_frightened) or g.game_over
    g.update(Direction.RIGHT)
    assert not any(g.ghosts_frightened)


def test_ghost_points_double_and_reset():
    g = GameState()
    g._frighten()
    for i in range(4):
        g.ghost_states[i] = ACTIVE
        g._ghost_pos[i] = g._pac
    info = {"ghosts_eaten": 0}
    assert g._check_contacts(info) is False
    assert g.score == 200 + 400 + 800 + 1600
    assert info["ghosts_eaten"] == 4
    assert g.ghost_states == [EYES] * 4
    g._frighten()
    assert g._ghosts_eaten_in_chain == 0
    assert not any(g.ghosts_frightened)  # eyes are not frightened again


def test_eaten_ghost_goes_home_and_comes_back():
    g = GameState()
    g._frighten()
    g._ghost_pos[0] = (16, 8)   # on Pac-Man's way
    points, _, info = g.update(None)
    assert info["ghosts_eaten"] == 1 and points == 210
    assert g.ghost_states[0] == EYES
    seen = [EYES]
    for _ in range(60):
        g.update(None)
        if g.ghost_states[0] != seen[-1]:
            seen.append(g.ghost_states[0])
        if g.ghost_states[0] == ACTIVE:
            break
    assert seen == [EYES, LEAVING, ACTIVE]
    assert g._ghost_pos[0] == G.HOUSE_EXIT
    assert not g._frightened[0]


def test_dangerous_ghost_kills_and_resets():
    g = GameState()
    g._update_house = lambda: None
    g._ghost_pos[0] = (16, 8)
    for _ in range(4):
        g.maze[16, 8 - _] = G.EMPTY
    _, done, info = g.update(None)
    assert info["died"] and not done
    assert g.lives == G.START_LIVES - 1
    assert g._pac == G.PACMAN_START and g._ghost_pos == list(G.GHOST_STARTS)
    assert g._shared_counter_active


def test_game_over_after_last_life():
    g = GameState()
    g.lives = 1
    g._ghost_pos[0] = (16, 8)
    _, done, info = g.update(None)
    assert info["died"] and done and g.game_over and not g.win


def test_win_when_last_dot_is_eaten():
    g = GameState()
    g.maze[g.maze == G.DOT] = G.EMPTY
    g.maze[g.maze == G.POWER_PELLET] = G.EMPTY
    g.maze[16, 8] = G.DOT
    g.remaining_dots = 1
    _, done, info = g.update(None)
    assert done and g.win and info["win"]


# --- Whole games ------------------------------------------------------------------

def random_game(seed, steps=3000):
    g = GameState(seed=seed)
    rng = random.Random(seed)
    trace = []
    while not g.game_over and g.steps < steps:
        g.update(rng.choice(g.get_valid_directions(g.pacman_cell)))
        trace.append((g.pacman_cell, tuple(g.ghost_cells), tuple(g.ghost_states)))
    return g, trace


def test_ghosts_stay_on_their_cells():
    house = {G.HOUSE_CENTER, (10, 8), (10, 10), G.GHOST_DOOR}
    for seed in range(20):
        _, trace = random_game(seed)
        for _, cells, states in trace:
            for cell, state in zip(cells, states):
                if state == ACTIVE:
                    assert cell not in house and GameState().is_open(cell)
                else:
                    assert cell in house or state == EYES or cell == G.HOUSE_EXIT


def test_same_seed_same_game():
    _, a = random_game(3)
    _, b = random_game(3)
    assert a == b


def test_frightened_moves_depend_on_the_seed():
    def run(seed):
        g = GameState(seed=seed)
        g._check_contacts = lambda info: False
        g._frighten()
        g.frightened_steps_remaining = 10 ** 6
        for _ in range(100):
            g.update(None)
        return g.ghost_cells

    assert len({tuple(run(s)) for s in range(10)}) > 1


def test_update_after_game_over_does_nothing():
    g = GameState()
    g.game_over = True
    assert g.update(Direction.UP)[:2] == (0, True)


def test_draw_on_a_surface():
    import pygame

    pygame.init()
    g, _ = random_game(0, steps=50)
    surface = pygame.Surface(G.screen_size(g))
    G.draw(surface, g, frame=3)
    assert surface.get_at((0, 0))[:3] == G.WALL_BLUE


def test_generated_mazes_are_valid_symmetric_and_without_dead_ends():
    from map import dead_ends, generate_maze, validate_map
    mazes = [generate_maze(seed) for seed in range(30)]
    for maze in mazes:
        validate_map(maze, verbose=False)
        assert (maze == maze[:, ::-1]).all()
        assert dead_ends(maze) == []
        assert (maze == 3).sum() == 4
    assert len({m.tobytes() for m in mazes}) == 30
    assert (generate_maze(7) == generate_maze(7)).all()


def test_planner_clears_a_generated_maze():
    from map import generate_maze
    from planner import PlannerAgent
    planner = PlannerAgent()
    g = GameState(maze=generate_maze(3), seed=0)
    while not g.game_over and g.steps < 3000:
        g.update(planner.get_action(None, g))
    assert g.win
