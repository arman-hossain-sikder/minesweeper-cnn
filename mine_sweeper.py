import random
import numpy as np
from scipy.signal import convolve2d
from scipy.ndimage import binary_dilation


class Mine_sweeper:
    def __init__(self, map_size=(9, 9), mines=10):
        self.map_size_r, self.map_size_c = map_size
        self.mines = mines
        self.game_over = True
        self.won = False

    def reset(self):
        self.game_over = False
        self.won = False
        self.board = np.zeros((self.map_size_r, self.map_size_c), dtype=np.int8)
        self.mask = np.zeros((self.map_size_r, self.map_size_c), dtype=bool)
        self.place_mines()
        self.number_grid()
        self.spawn()
        return self.encode_board(), self.game_over

    def step(self, r, c):
        if self.game_over or self.mask[r, c]:
            return self.encode_board(), False, self.game_over, self.won

        if self.board[r, c] == -1:
            self.mask[r, c] = True
            self.game_over = True
            self.won = False
            return self.encode_board(), False, True, False

        self.chain_clear(r, c)

        non_mines = (self.board != -1)
        if np.all(self.mask[non_mines]):
            self.game_over = True
            self.won = True
            return self.encode_board(), True, True, True

        return self.encode_board(), True, False, False

    def get_valid_moves(self):
        frontier = self.get_near_squares()
        if len(frontier) > 0:
            return frontier
        return np.argwhere(~self.mask)

    def encode_board(self):
        """
        Encodes the board into a (12, H, W) float32 tensor:
        - Channel 0: Unrevealed (hidden) cells
        - Channels 1..8: Revealed numbers 1..8 (one-hot)
        - Channel 9: Revealed 0s
        - Channel 10: Valid in-bounds board mask (1.0 inside, 0.0 in padding)
        - Channel 11: Global remaining mine density (unrevealed mines / hidden cells)
        """
        state = np.zeros((12, self.map_size_r, self.map_size_c), dtype=np.float32)
        hidden_mask = ~self.mask
        state[0] = hidden_mask.astype(np.float32)

        for num in range(1, 9):
            state[num] = (self.mask & (self.board == num)).astype(np.float32)

        state[9] = (self.mask & (self.board == 0)).astype(np.float32)
        state[10] = 1.0

        hidden_count = max(int(hidden_mask.sum()), 1)
        unrevealed_mines = int((hidden_mask & (self.board == -1)).sum())
        state[11] = unrevealed_mines / hidden_count
        return state

    def get_near_squares(self):
        revealed_numbers = self.mask & (self.board > 0)
        struct = np.ones((3, 3), dtype=bool)
        dilated_numbers = binary_dilation(revealed_numbers, structure=struct)
        candidates = dilated_numbers & ~self.mask
        return np.argwhere(candidates)


    def place_mines(self):
        mines_placed = 0
        while mines_placed < self.mines:
            r = random.randint(0, self.map_size_r - 1)
            c = random.randint(0, self.map_size_c - 1)
            if self.board[r][c] != -1:
                self.board[r][c] = -1
                mines_placed += 1

    def number_grid(self):
        mine_mask = (self.board == -1).astype(np.int8)
        kernel = np.ones((3, 3), dtype=np.int8)
        neighbor_counts = convolve2d(mine_mask, kernel, mode='same')
        self.board = np.where(self.board == -1, -1, neighbor_counts)

    def spawn(self):
        zero_squares = np.argwhere(self.board == 0)
        if len(zero_squares) > 0:
            spawn_r, spawn_c = random.choice(zero_squares)
            self.chain_clear(int(spawn_r), int(spawn_c))
        else:
            safe_squares = np.argwhere(self.board != -1)
            if len(safe_squares) > 0:
                spawn_r, spawn_c = random.choice(safe_squares)
                self.chain_clear(int(spawn_r), int(spawn_c))

    def chain_clear(self, start_r, start_c):
        queue = [(start_r, start_c)]
        while queue:
            r, c = queue.pop()
            if self.mask[r, c]:
                continue
            self.mask[r, c] = True
            if self.board[r, c] == 0:
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.map_size_r and 0 <= nc < self.map_size_c:
                            if not self.mask[nr, nc]:
                                queue.append((nr, nc))
