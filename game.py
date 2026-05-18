import numpy as np
import pygame
import random
import time
from enum import Enum


class Direction(Enum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


# Cell encoding used in the maze grid.
WALL = 0
DOT = 1
EMPTY = 2
POWER_PELLET = 3

_DELTAS = {
    Direction.UP: np.array([-1, 0]),
    Direction.RIGHT: np.array([0, 1]),
    Direction.DOWN: np.array([1, 0]),
    Direction.LEFT: np.array([0, -1]),
}
_OPPOSITES = {
    Direction.UP: Direction.DOWN,
    Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT,
    Direction.RIGHT: Direction.LEFT,
}
# Classic Pac-Man tie-break order when several moves are equally good.
_DIRECTION_PRIORITY = [Direction.UP, Direction.LEFT, Direction.DOWN, Direction.RIGHT]


DEFAULT_MAZE = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 3, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 3, 0],
    [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 2, 2, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 2, 2, 0],
    [0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    [2, 2, 2, 2, 1, 1, 1, 0, 2, 2, 2, 0, 1, 1, 1, 2, 2, 2, 2],
    [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    [0, 2, 2, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 2, 2, 0],
    [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0],
    [0, 3, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 3, 0],
    [0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0],
    [0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
])

# Inside cells of the central ghost house; ghosts in here head for the door first.
_HOUSE_CELLS = {(10, 8), (10, 9), (10, 10)}
_HOUSE_DOOR = (9, 9)
# Clyde's scatter corner (bottom-left of the playable area).
_CLYDE_CORNER = np.array([20, 1])


class GameState:
    """Headless Pac-Man simulation. Used both for the playable game and for RL training."""

    NUM_CHANNELS = 6  # walls, dots, power pellets, pac-man, frightened ghosts, normal ghosts

    def __init__(self, maze=None, level=1, training_mode=False):
        self.training_mode = training_mode
        self.maze_layout = (maze if maze is not None else DEFAULT_MAZE).copy()
        self.maze = self.maze_layout.copy()

        # Pac-Man starts just below the ghost house, on a corridor row.
        self.pacman_start_pos = np.array([16, 9])
        # Blinky stands at the door; the others wait inside the house.
        self.ghost_start_pos = [
            np.array([9, 9]),     # Blinky  (red)
            np.array([10, 9]),    # Pinky   (pink)
            np.array([10, 8]),    # Inky    (cyan)
            np.array([10, 10]),   # Clyde   (orange)
        ]
        self.ghost_start_directions = [Direction.LEFT] + [Direction.UP] * 3

        self.pacman_pos = self.pacman_start_pos.copy()
        self.pacman_direction = Direction.LEFT
        self.ghosts_pos = [pos.copy() for pos in self.ghost_start_pos]
        self.ghosts_directions = list(self.ghost_start_directions)
        self.ghosts_frightened = [False] * 4
        self.frightened_timer = 0.0
        self.frightened_steps_remaining = 0

        self.score = 0
        self.lives = 3
        self.level = level
        self.total_dots = int(np.sum((self.maze == DOT) | (self.maze == POWER_PELLET)))
        self.remaining_dots = self.total_dots
        self.game_over = False
        self.win = False

        # Timers for the real-time loop. In training_mode everything ticks once per step.
        self.ghost_move_timer = 0.0
        self.pacman_move_timer = 0.0
        self.last_update_time = time.time()

        base_pacman_speed = 0.10
        base_ghost_speed = 0.12
        base_frightened_speed = 0.18
        level_decrease = 0.005
        self.pacman_speed_interval = max(0.03, base_pacman_speed - level * level_decrease)
        self.ghost_speed_interval = max(0.04, base_ghost_speed - level * level_decrease)
        self.frightened_ghost_speed_interval = max(0.06, base_frightened_speed - level * level_decrease)
        self.frightened_duration_sec = max(1.0, 8.0 - max(0, level * 0.5))
        self.frightened_duration_steps = int(self.frightened_duration_sec / base_pacman_speed)

        # Reward shaping for the RL agents.
        self.step_penalty = -0.05
        self.death_penalty = -1000
        self.win_reward = 1000
        self.eat_ghost_reward = 200
        self.eat_dot_reward = 10
        self.eat_power_pellet_reward = 50

    # ------------------------------------------------------------------
    # Movement helpers
    # ------------------------------------------------------------------
    def get_new_position(self, position, direction):
        """One step in `direction`, with horizontal wrap-around for the tunnel."""
        new_pos = position + _DELTAS[direction]
        # On non-tunnel rows the wrapped column is a wall, so is_valid_position
        # will reject the move and we get tunnel behaviour for free on row 10.
        new_pos[1] %= self.maze.shape[1]
        return new_pos

    def is_valid_position(self, position):
        r, c = int(position[0]), int(position[1])
        if not (0 <= r < self.maze.shape[0] and 0 <= c < self.maze.shape[1]):
            return False
        return self.maze[r, c] != WALL

    def get_valid_directions(self, position):
        return [d for d in Direction if self.is_valid_position(self.get_new_position(position, d))]

    # ------------------------------------------------------------------
    # Ghost behaviour (classic Pac-Man personalities)
    # ------------------------------------------------------------------
    def _ghost_target(self, ghost_idx):
        ghost_pos = self.ghosts_pos[ghost_idx]
        # While stuck in the house, head for the door.
        if (int(ghost_pos[0]), int(ghost_pos[1])) in _HOUSE_CELLS:
            return np.array(_HOUSE_DOOR)

        pac = self.pacman_pos
        pac_dir = self.pacman_direction

        if ghost_idx == 0:  # Blinky chases Pac-Man directly.
            return pac.copy()
        if ghost_idx == 1:  # Pinky aims four tiles ahead of Pac-Man.
            return pac + 4 * _DELTAS[pac_dir]
        if ghost_idx == 2:  # Inky targets the point reflected through Blinky.
            pivot = pac + 2 * _DELTAS[pac_dir]
            return pivot + (pivot - self.ghosts_pos[0])
        # Clyde chases when far, runs to his corner when close.
        if np.sum(np.abs(pac - ghost_pos)) > 8:
            return pac.copy()
        return _CLYDE_CORNER.copy()

    def _choose_ghost_direction(self, idx):
        pos = self.ghosts_pos[idx]
        current = self.ghosts_directions[idx]
        valid = self.get_valid_directions(pos)
        if not valid:
            return current

        # Ghosts cannot reverse unless they have no other choice.
        non_reverse = [d for d in valid if d != _OPPOSITES[current]]
        choices = non_reverse or valid

        if self.ghosts_frightened[idx]:
            return random.choice(choices)

        target = self._ghost_target(idx)

        def score(d):
            next_pos = self.get_new_position(pos, d)
            # Straight-line distance to the target, walls ignored.
            sq = float((next_pos[0] - target[0]) ** 2 + (next_pos[1] - target[1]) ** 2)
            return (sq, _DIRECTION_PRIORITY.index(d))

        return min(choices, key=score)

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------
    def update(self, action=None):
        if self.game_over:
            return self.get_state_for_ai(), 0, True, self._get_info()

        dt = 0.0
        if not self.training_mode:
            now = time.time()
            dt = now - self.last_update_time
            self.last_update_time = now

        reward = self.step_penalty
        old_pacman_pos = self.pacman_pos.copy()

        # Tick the frightened timer.
        if any(self.ghosts_frightened):
            if self.training_mode:
                self.frightened_steps_remaining -= 1
                if self.frightened_steps_remaining <= 0:
                    self.ghosts_frightened = [False] * 4
            else:
                self.frightened_timer -= dt
                if self.frightened_timer <= 0:
                    self.ghosts_frightened = [False] * 4

        # --- Pac-Man movement ---
        pacman_should_move = self.training_mode
        if not self.training_mode:
            self.pacman_move_timer += dt
            if self.pacman_move_timer >= self.pacman_speed_interval:
                self.pacman_move_timer %= self.pacman_speed_interval
                pacman_should_move = True

        collided_lethally = False

        if pacman_should_move:
            if action is not None:
                try:
                    new_direction = Direction(action)
                    if self.is_valid_position(self.get_new_position(self.pacman_pos, new_direction)):
                        self.pacman_direction = new_direction
                except ValueError:
                    pass

            next_pos = self.get_new_position(self.pacman_pos, self.pacman_direction)
            if self.is_valid_position(next_pos):
                self.pacman_pos = next_pos
                reward += self._consume_cell()

            # Pac-Man may have stepped onto a ghost. Without this check the two
            # entities can pass through each other on a frame where only Pac-Man
            # moves (their speed timers are independent in real-time mode).
            for i in range(len(self.ghosts_pos)):
                if np.array_equal(self.pacman_pos, self.ghosts_pos[i]):
                    dr, lethal = self._resolve_contact(i)
                    reward += dr
                    if lethal:
                        collided_lethally = True
                        break

        # --- Ghosts movement ---
        ghost_should_move = self.training_mode
        if not self.training_mode:
            interval = (self.frightened_ghost_speed_interval if any(self.ghosts_frightened)
                        else self.ghost_speed_interval)
            self.ghost_move_timer += dt
            if self.ghost_move_timer >= interval:
                self.ghost_move_timer %= interval
                ghost_should_move = True

        if ghost_should_move and not collided_lethally:
            for i in range(len(self.ghosts_pos)):
                old_ghost_pos = self.ghosts_pos[i].copy()
                chosen = self._choose_ghost_direction(i)
                self.ghosts_directions[i] = chosen
                self.ghosts_pos[i] = self.get_new_position(old_ghost_pos, chosen)

                # Collision check: same cell, or Pac-Man and ghost swapped cells.
                same_cell = np.array_equal(self.ghosts_pos[i], self.pacman_pos)
                swapped = (np.array_equal(self.pacman_pos, old_ghost_pos)
                           and np.array_equal(self.ghosts_pos[i], old_pacman_pos))
                if same_cell or swapped:
                    dr, lethal = self._resolve_contact(i)
                    reward += dr
                    if lethal:
                        collided_lethally = True
                        break

        if collided_lethally:
            if self.lives <= 0:
                self.game_over = True
            else:
                self._respawn()

        if self.remaining_dots <= 0:
            if not self.win:
                self.score += self.win_reward
                reward += self.win_reward
            self.win = True
            self.game_over = True

        return self.get_state_for_ai(), reward, self.game_over, self._get_info()

    def _consume_cell(self):
        r, c = int(self.pacman_pos[0]), int(self.pacman_pos[1])
        cell = self.maze[r, c]
        if cell == DOT:
            self.maze[r, c] = EMPTY
            self.score += self.eat_dot_reward
            self.remaining_dots -= 1
            # Boost the reward for the last few dots so the agent doesn't
            # leave stragglers behind once the maze is almost cleared.
            if self.remaining_dots <= 5:
                return 250.0
            if self.remaining_dots <= 10:
                return 75.0
            if self.remaining_dots <= 25:
                return 30.0
            return float(self.eat_dot_reward)
        if cell == POWER_PELLET:
            self.maze[r, c] = EMPTY
            self.score += self.eat_power_pellet_reward
            self.remaining_dots -= 1
            self._enter_frightened_mode()
            return float(self.eat_power_pellet_reward)
        return 0.0

    def _resolve_contact(self, ghost_idx):
        """Apply the score/state effects of Pac-Man touching a ghost. Returns (reward, lethal)."""
        if self.ghosts_frightened[ghost_idx]:
            self.score += self.eat_ghost_reward
            self.ghosts_pos[ghost_idx] = self.ghost_start_pos[ghost_idx].copy()
            self.ghosts_directions[ghost_idx] = self.ghost_start_directions[ghost_idx]
            self.ghosts_frightened[ghost_idx] = False
            return self.eat_ghost_reward, False
        self.lives -= 1
        return self.death_penalty, True

    def _enter_frightened_mode(self):
        # Classic Pac-Man rule: every ghost reverses direction when frightened starts.
        for i in range(len(self.ghosts_directions)):
            self.ghosts_directions[i] = _OPPOSITES[self.ghosts_directions[i]]
        self.ghosts_frightened = [True] * 4
        self.frightened_timer = self.frightened_duration_sec
        self.frightened_steps_remaining = self.frightened_duration_steps

    def _respawn(self):
        self.pacman_pos = self.pacman_start_pos.copy()
        self.pacman_direction = Direction.LEFT
        self.ghosts_pos = [pos.copy() for pos in self.ghost_start_pos]
        self.ghosts_directions = list(self.ghost_start_directions)
        self.ghosts_frightened = [False] * 4
        self.frightened_timer = 0.0
        self.frightened_steps_remaining = 0

    def _get_info(self):
        return {
            "score": self.score,
            "win": self.win,
            "lives": self.lives,
            "remaining_dots": self.remaining_dots,
        }

    # ------------------------------------------------------------------
    # State for the AI agents
    # ------------------------------------------------------------------
    def get_state_for_ai(self):
        """Return the maze state as a (channels, H, W) tensor for the CNN."""
        h, w = self.maze.shape
        state = np.zeros((self.NUM_CHANNELS, h, w), dtype=np.float32)
        state[0] = (self.maze == WALL).astype(np.float32)
        state[1] = (self.maze == DOT).astype(np.float32)
        state[2] = (self.maze == POWER_PELLET).astype(np.float32)
        pr, pc = int(self.pacman_pos[0]), int(self.pacman_pos[1])
        if 0 <= pr < h and 0 <= pc < w:
            state[3, pr, pc] = 1.0
        for i, gp in enumerate(self.ghosts_pos):
            gr, gc = int(gp[0]), int(gp[1])
            if 0 <= gr < h and 0 <= gc < w:
                channel = 4 if self.ghosts_frightened[i] else 5
                state[channel, gr, gc] = 1.0
        return state

    def reset(self):
        self.maze = self.maze_layout.copy()
        self._respawn()
        self.score = 0
        self.lives = 3
        self.total_dots = int(np.sum((self.maze == DOT) | (self.maze == POWER_PELLET)))
        self.remaining_dots = self.total_dots
        self.game_over = False
        self.win = False
        self.ghost_move_timer = 0.0
        self.pacman_move_timer = 0.0
        return self.get_state_for_ai()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def render(self, screen=None):
        if screen is None or self.training_mode:
            return

        BLACK = (0, 0, 0)
        BLUE_WALL = (20, 20, 150)
        WHITE = (255, 255, 255)
        YELLOW = (255, 255, 0)
        RED = (255, 0, 0)
        BLUE_FRIGHT = (100, 100, 255)
        WHITE_TEXT = (230, 230, 230)
        ghost_palette = [(255, 0, 0), (255, 182, 193), (0, 255, 255), (255, 165, 0)]

        cell = 20
        dot_r = 3
        power_r = 6
        entity_r = cell // 2 - 2
        screen.fill(BLACK)
        h, w = self.maze.shape

        for r in range(h):
            for c in range(w):
                x, y = c * cell, r * cell
                v = self.maze[r, c]
                if v == WALL:
                    pygame.draw.rect(screen, BLUE_WALL, (x, y, cell, cell))
                elif v == DOT:
                    pygame.draw.circle(screen, WHITE, (x + cell // 2, y + cell // 2), dot_r)
                elif v == POWER_PELLET:
                    pulse = abs(int(time.time() * 4) % (power_r - 2) - (power_r // 2 - 1))
                    pygame.draw.circle(screen, WHITE, (x + cell // 2, y + cell // 2), power_r - pulse)

        pcx = int(self.pacman_pos[1]) * cell + cell // 2
        pcy = int(self.pacman_pos[0]) * cell + cell // 2
        pygame.draw.circle(screen, YELLOW, (pcx, pcy), entity_r)
        for i, gp in enumerate(self.ghosts_pos):
            gcx = int(gp[1]) * cell + cell // 2
            gcy = int(gp[0]) * cell + cell // 2
            color = BLUE_FRIGHT if self.ghosts_frightened[i] else ghost_palette[i]
            pygame.draw.circle(screen, color, (gcx, gcy), entity_r)

        try:
            font = pygame.font.SysFont("Consolas", 20, bold=True)
        except Exception:
            font = pygame.font.SysFont(None, 24)
        info_y = h * cell + 8
        labels = [
            f"Score: {self.score}",
            f"Lives: {self.lives}",
            f"Dots: {self.remaining_dots}",
            f"Lvl: {self.level}",
        ]
        for i, text in enumerate(labels):
            screen.blit(font.render(text, True, WHITE_TEXT), (10 + i * 120, info_y))

        if self.game_over:
            try:
                big_font = pygame.font.SysFont("Consolas", 48, bold=True)
            except Exception:
                big_font = pygame.font.SysFont(None, 60, bold=True)
            msg = "YOU WIN!" if self.win else "GAME OVER"
            color = YELLOW if self.win else RED
            surf = big_font.render(msg, True, color)
            overlay = pygame.Surface((screen.get_width(), screen.get_height() - 40), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 190))
            screen.blit(overlay, (0, 0))
            screen.blit(surf, surf.get_rect(center=(screen.get_width() // 2,
                                                    (screen.get_height() - 40) // 2)))

        pygame.display.flip()


class PacmanGame:
    """Interactive front-end: keyboard play, AI play, evaluation."""

    def __init__(self, use_ai=True, ai_agent=None, start_level=1, maze=None):
        pygame.init()
        pygame.mixer.quit()
        self.start_level = start_level
        # Keep the maze around so we re-use it when building the next-episode state.
        self.maze = maze
        self.state = GameState(level=self.start_level, training_mode=False, maze=maze)
        self.cell_size = 20
        self.screen_width = self.state.maze.shape[1] * self.cell_size
        self.screen_height = self.state.maze.shape[0] * self.cell_size + 40
        try:
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            pygame.display.set_caption(f"Pacman AI - Level {self.state.level}")
        except pygame.error as e:
            print(f"Pygame display error: {e}. Rendering disabled.")
            self.screen = None
        self.use_ai = use_ai
        self.ai_agent = ai_agent
        self.running = True
        self.clock = pygame.time.Clock()
        self.fps = 30
        self.episode_count = 0
        self.max_episodes_eval = -1

    def run_evaluation(self, num_episodes=10):
        self.max_episodes_eval = num_episodes
        self.episode_count = 0
        self.state.level = self.start_level
        self.state.reset()
        if self.screen:
            pygame.display.set_caption(
                f"Pacman AI - Eval {self.episode_count + 1}/{self.max_episodes_eval}"
            )
        self.run()

    def run(self):
        while self.running:
            action = None
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                    elif event.key == pygame.K_p:
                        self._pause_loop()
                    elif not self.use_ai:
                        if event.key == pygame.K_UP:
                            self.state.pacman_direction = Direction.UP
                        elif event.key == pygame.K_RIGHT:
                            self.state.pacman_direction = Direction.RIGHT
                        elif event.key == pygame.K_DOWN:
                            self.state.pacman_direction = Direction.DOWN
                        elif event.key == pygame.K_LEFT:
                            self.state.pacman_direction = Direction.LEFT
                        elif event.key == pygame.K_r:
                            self.state.level = self.start_level
                            self.state.reset()
                            self.episode_count = 0
            if not self.running:
                break

            if not self.state.game_over:
                if self.use_ai and self.ai_agent is not None:
                    state_map = self.state.get_state_for_ai()
                    action = self.ai_agent.get_action(state_map, self.state)
                self.state.update(action)

            if self.screen:
                self.state.render(self.screen)
                self.clock.tick(self.fps)

            if self.state.game_over:
                if self.screen:
                    pygame.time.delay(1500)
                self.episode_count += 1
                if self.max_episodes_eval != -1 and self.episode_count >= self.max_episodes_eval:
                    self.running = False
                else:
                    next_level = self.state.level + 1 if self.state.win else self.state.level
                    if self.max_episodes_eval != -1:
                        # Evaluation stays at the same level so episodes are comparable.
                        next_level = self.start_level
                    self.state = GameState(level=next_level, training_mode=False, maze=self.maze)
                    if self.screen:
                        suffix = f"Ep {self.episode_count + 1}"
                        if self.max_episodes_eval != -1:
                            suffix += f"/{self.max_episodes_eval}"
                        pygame.display.set_caption(f"Pacman AI - Lvl {self.state.level} - {suffix}")
        pygame.quit()

    def _pause_loop(self):
        print("Paused. Press P to resume.")
        paused = True
        while paused and self.running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self.running = False
                    paused = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        self.running = False
                        paused = False
                    elif ev.key == pygame.K_p:
                        paused = False
                        print("Resumed.")
            if self.screen:
                self.clock.tick(15)
