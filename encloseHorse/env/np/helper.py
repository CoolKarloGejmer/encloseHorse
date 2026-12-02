from collections import deque

import numpy as np

from encloseHorse.conf.config import DIMENSION, TILES


class BoardGenerator:
    def __init__(self, wall_chance: float | int = 0.2, seed: int | None = None,
                 max_water_bodies: int = 3, water_expand_chance: float = 0.7, water_decay: float = 0.75):
        self.rand = np.random.default_rng(seed)
        self.obstacle_chance = wall_chance
        self.dim = DIMENSION
        self.max_water_bodies = max_water_bodies
        self.water_expand_chance = water_expand_chance
        self.water_decay = water_decay

    def _deploy_horse(self, board):
        ij = [(i, j) for i in range(-1, 2) for j in range(-1, 2)]

        def arr(x, y, curmax):
            array = []
            for pair in ij:
                row, col = x + pair[0], y + pair[1]
                if 0 <= row < board.shape[0] and 0 <= col < board.shape[1]:
                    array.append(board[row, col])
                else:
                    array.append(-np.inf)
            indx = np.argmax(array)
            curmax = array[indx]
            i, j = ij[indx]
            return x + i, y + j, curmax

        val = self.rand.random()
        half = self.dim // 2
        deployed = False
        stuck = False
        c = 0
        curmax = 0
        x, y, curmax = arr(half, half, curmax)
        while not deployed:
            if board[x, y] > val or stuck or c > 100:
                deployed = True
                if board[x, y] <= 0:
                    x, y = np.unravel_index(np.argmax(board), board.shape)
                board[x, y] = TILES['horse']
            else:
                nx, ny, curmax = arr(x, y, curmax)
                stuck = (nx, ny) == (x, y)
                x, y = nx, ny
                c += 1
        return board

    def _spread_water(self, blocked):
        water = np.zeros(blocked.shape, dtype=bool)
        free = np.argwhere(~blocked)
        n = min(self.rand.integers(0, self.max_water_bodies + 1), len(free))
        if n == 0:
            return water
        queue = deque()
        for r, c in free[self.rand.choice(len(free), n, replace=False)]:
            water[r, c] = True
            queue.append((r, c, 0))
        while queue:
            r, c, d = queue.popleft()
            p = self.water_expand_chance * self.water_decay ** d
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if (0 <= nr < self.dim and 0 <= nc < self.dim
                        and not blocked[nr, nc] and not water[nr, nc]
                        and self.rand.random() < p):
                    water[nr, nc] = True
                    queue.append((nr, nc, d + 1))
        return water

    def _fill_enclosed(self, obstacles, water):
        """Fill empty pockets that can't reach the board edge (4-connectivity) with
        whatever surrounds them: water if most bordering cells are water, else obstacle.
        Modifies `obstacles` and `water` in place."""
        free = ~(obstacles | water)
        seen = np.zeros_like(free)
        enclosed = []          # (cells, n_water_neighbours, n_obstacle_neighbours)
        open_found = False
        for r0, c0 in np.argwhere(free):
            if seen[r0, c0]:
                continue
            seen[r0, c0] = True
            queue = deque([(r0, c0)])
            cells, touches_edge, n_water, n_obst = [], False, 0, 0
            while queue:
                r, c = queue.popleft()
                cells.append((r, c))
                if r in (0, self.dim - 1) or c in (0, self.dim - 1):
                    touches_edge = True
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < self.dim and 0 <= nc < self.dim):
                        continue
                    if free[nr, nc]:
                        if not seen[nr, nc]:
                            seen[nr, nc] = True
                            queue.append((nr, nc))
                    elif water[nr, nc]:
                        n_water += 1
                    else:
                        n_obst += 1
            if touches_edge:
                open_found = True
            else:
                enclosed.append((cells, n_water, n_obst))

        if not open_found and enclosed:
            # never fill the whole board: keep the biggest pocket for the horse
            enclosed.remove(max(enclosed, key=lambda e: len(e[0])))
        for cells, n_water, n_obst in enclosed:
            rows, cols = zip(*cells)
            target = water if n_water > n_obst else obstacles
            target[rows, cols] = True

    def _gen(self):
        obstacles = self.rand.random((self.dim, self.dim)) < self.obstacle_chance
        water = self._spread_water(obstacles)
        self._fill_enclosed(obstacles, water)
        horse_chances = self.rand.uniform(low = 0.1, high = 1, size = (self.dim,self.dim))
        board = np.where(obstacles | water, 0, horse_chances)
        self._deploy_horse(board)
        out = np.where(obstacles, TILES['obstacle'], TILES['empty'])
        out[water] = TILES['water']
        out[board == TILES['horse']] = TILES['horse']
        return out

    def generate(self, k=1):
        b = []
        for i in range(k):
            b.append( self._gen() )
        return np.asarray(b, dtype=np.uint8)