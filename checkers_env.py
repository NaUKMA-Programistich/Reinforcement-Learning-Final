"""
Gymnasium середовище для гри в Шашки (8x8).

Кодування дошки:
    0  = порожня клітинка
    1  = фігура агента
    2  = дамка агента
 -1  = фігура суперника
 -2  = дамка суперника

Агент завжди ходить "вгору" (зменшення рядка), суперник — "вниз".
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class CheckersEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, board_size=8, initial_rows=3, max_steps=400, render_mode=None, start_player=1):
        super().__init__()
        if board_size % 2 != 0:
            raise ValueError("board_size має бути парним")
        if initial_rows * 2 >= board_size:
            raise ValueError("initial_rows занадто велике для board_size")

        self.board_size = board_size
        self.initial_rows = initial_rows
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.start_player = 1 if start_player >= 0 else -1
        self.board_area = self.board_size * self.board_size

        # Спостереження: плаский масив board_size x board_size + current_player
        self.observation_space = spaces.Box(
            low=-2,
            high=2,
            shape=(self.board_area + 1,),
            dtype=np.int8,
        )

        # Дія: (from_pos * board_area + to_pos), де pos = row*board_size + col
        self.action_space = spaces.Discrete(self.board_area * self.board_area)

        self.board = None
        self.steps = 0
        self.current_player = self.start_player

    # ------------------------------------------------------------------
    # Ініціалізація

    def _init_board(self):
        board = np.zeros((self.board_size, self.board_size), dtype=np.int8)
        # Суперник — верхні initial_rows рядів
        for row in range(self.initial_rows):
            for col in range(self.board_size):
                if (row + col) % 2 == 1:
                    board[row][col] = -1
        # Агент — нижні initial_rows рядів
        for row in range(self.board_size - self.initial_rows, self.board_size):
            for col in range(self.board_size):
                if (row + col) % 2 == 1:
                    board[row][col] = 1
        return board

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board = self._init_board()
        self.steps = 0
        self.current_player = self.start_player
        if options and "start_player" in options:
            self.current_player = 1 if options["start_player"] >= 0 else -1
        self.move_history = []
        return self._obs(), {}

    # ------------------------------------------------------------------
    # Допоміжні методи

    def _get_valid_moves(self, player):
        """Повертає список валідних ходів (fr, fc, tr, tc) для гравця."""
        normal, captures = [], []

        for row in range(self.board_size):
            for col in range(self.board_size):
                piece = self.board[row][col]
                if piece == 0 or (piece > 0) != (player > 0):
                    continue

                is_king = abs(piece) == 2
                if player == 1:
                    dirs = [(-1, -1), (-1, 1)] + ([(1, -1), (1, 1)] if is_king else [])
                else:
                    dirs = [(1, -1), (1, 1)] + ([(-1, -1), (-1, 1)] if is_king else [])

                for dr, dc in dirs:
                    nr, nc = row + dr, col + dc
                    if not (0 <= nr < self.board_size and 0 <= nc < self.board_size):
                        continue
                    target = self.board[nr][nc]
                    if target == 0:
                        normal.append((row, col, nr, nc))
                    elif (target > 0) != (player > 0):  # ворожа фігура
                        jr, jc = nr + dr, nc + dc
                        if 0 <= jr < self.board_size and 0 <= jc < self.board_size and self.board[jr][jc] == 0:
                            captures.append((row, col, jr, jc))

        # Взяття обов'язкове
        return captures if captures else normal

    def _apply_move(self, move, player):
        fr, fc, tr, tc = move
        piece = self.board[fr][fc]
        self.board[tr][tc] = piece
        self.board[fr][fc] = 0

        captured_pos = None
        captured_piece = None

        # Взяття: прибираємо захоплену фігуру
        if abs(tr - fr) == 2:
            cr, cc = (fr + tr) // 2, (fc + tc) // 2
            captured_piece = int(self.board[cr][cc])
            captured_pos = (cr, cc)
            self.board[cr][cc] = 0

        # Перетворення на дамку
        became_king = False
        if player == 1 and tr == 0:
            self.board[tr][tc] = 2
            became_king = True
        elif player == -1 and tr == self.board_size - 1:
            self.board[tr][tc] = -2
            became_king = True

        return {
            "player": int(player),
            "piece": int(piece),
            "from": (fr, fc),
            "to": (tr, tc),
            "captured_pos": captured_pos,
            "captured_piece": captured_piece,
            "became_king": became_king,
        }

    def _check_game_over(self):
        """Повертає (game_over, winner). winner: 1=агент, -1=суперник, 0=нічия."""
        agent_pieces = int(np.sum(self.board > 0))
        opp_pieces   = int(np.sum(self.board < 0))

        if agent_pieces == 0:
            return True, -1
        if opp_pieces == 0:
            return True, 1

        agent_moves = self._get_valid_moves(1)
        opp_moves   = self._get_valid_moves(-1)

        if not agent_moves and not opp_moves:
            return True, 0
        if not agent_moves:
            return True, -1
        if not opp_moves:
            return True, 1

        return False, 0

    # ------------------------------------------------------------------
    # Кодування дій

    def _action_to_move(self, action):
        from_pos, to_pos = divmod(action, self.board_area)
        return (
            from_pos // self.board_size,
            from_pos % self.board_size,
            to_pos // self.board_size,
            to_pos % self.board_size,
        )

    def _move_to_action(self, move):
        fr, fc, tr, tc = move
        return (fr * self.board_size + fc) * self.board_area + (tr * self.board_size + tc)

    def get_valid_actions(self, player=None):
        """Валідні індекси дій для гравця (за замовчуванням — поточний)."""
        p = self.current_player if player is None else int(np.sign(player) or 1)
        return [self._move_to_action(m) for m in self._get_valid_moves(p)]

    # ------------------------------------------------------------------
    # Основний цикл

    def step(self, action):
        self.steps += 1
        player = self.current_player
        move = self._action_to_move(action)
        valid_moves = self._get_valid_moves(player)

        if move not in valid_moves:
            # Невалідний хід — штраф
            return self._obs(), -0.1, False, False, {"invalid": True, "player": player}

        event = self._apply_move(move, player)
        event["step"] = self.steps
        self.move_history.append(event)

        game_over, winner = self._check_game_over()
        if game_over:
            reward = float(winner * player)
            return self._obs(), reward, True, False, {"winner": winner, "last_events": [event]}

        if self.steps >= self.max_steps:
            return self._obs(), 0.0, True, False, {"winner": 0, "last_events": [event]}

        self.current_player *= -1
        return self._obs(), 0.0, False, False, {"last_events": [event], "next_player": self.current_player}

    def _obs(self):
        return np.concatenate(
            [self.board.flatten().copy(), np.array([self.current_player], dtype=np.int8)]
        )

    # ------------------------------------------------------------------
    # Рендеринг

    def render(self):
        symbols = {0: ".", 1: "o", 2: "O", -1: "x", -2: "X"}
        white_count = int(np.sum(self.board > 0))
        black_count = int(np.sum(self.board < 0))
        lines = [
            f"  {' '.join(str(i) for i in range(self.board_size))}    Білі(o/O): {white_count}  Чорні(x/X): {black_count}"
        ]
        lines.append(f"Поточний гравець: {'білі (+1)' if self.current_player == 1 else 'чорні (-1)'}")
        for row in range(self.board_size):
            row_str = f"{row} " + " ".join(symbols[int(self.board[row][col])] for col in range(self.board_size))
            lines.append(row_str)
        output = "\n".join(lines) + "\n"

        if self.render_mode == "ansi":
            return output
        print(output)
