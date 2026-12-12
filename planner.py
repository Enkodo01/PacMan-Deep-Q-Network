"""Search-based reference agent: it reads the game state directly and learns nothing.

At every step it marks as unsafe the cells that a dangerous ghost could reach within
`radius` moves, then takes the first move of a shortest path (breadth-first search) to
the closest dot or power pellet that avoids those cells. If no such path exists, it moves
to the neighbouring cell farthest from the dangerous ghosts.

It gives an upper reference for the learned agents in `benchmark.py`.
"""

from collections import deque

from game import DOT, EYES, GHOST_DOOR, IN_HOUSE, POWER_PELLET, Direction


class PlannerAgent:
    def __init__(self, radius: int = 2):
        self.radius = radius

    def _unsafe_cells(self, game) -> set:
        unsafe = set()
        for i, start in enumerate(game.ghost_cells):
            if game.ghost_states[i] in (IN_HOUSE, EYES) or not game.ghost_is_dangerous(i):
                continue
            frontier = {start}
            unsafe.add(start)
            for _ in range(self.radius):
                frontier = {n for c in frontier for d in Direction
                            for n in [game.next_cell(c, d)]
                            if game.is_open(n) or n == GHOST_DOOR}
                unsafe |= frontier
        return unsafe

    def get_action(self, state_map=None, game=None) -> int:
        pac = game.pacman_cell
        unsafe = self._unsafe_cells(game) - {pac}

        # Breadth-first search to the closest food, through safe cells only.
        first_move = {pac: None}
        queue = deque([pac])
        while queue:
            cell = queue.popleft()
            if cell != pac and game.maze[cell] in (DOT, POWER_PELLET):
                return first_move[cell].value
            for d in Direction:
                n = game.next_cell(cell, d)
                if game.is_open(n) and n not in first_move and n not in unsafe:
                    first_move[n] = d if cell == pac else first_move[cell]
                    queue.append(n)

        # No safe path: step away from the dangerous ghosts.
        dangerous = [g for i, g in enumerate(game.ghost_cells)
                     if game.ghost_is_dangerous(i) and game.ghost_states[i] != IN_HOUSE]
        best, best_dist = game.pacman_direction, -1
        for d in game.get_valid_directions(pac):
            nr, nc = game.next_cell(pac, d)
            dist = min((abs(nr - gr) + abs(nc - gc) for gr, gc in dangerous), default=0)
            if dist > best_dist:
                best, best_dist = d, dist
        return best.value
