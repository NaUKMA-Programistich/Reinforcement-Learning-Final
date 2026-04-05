"""
Gymnasium середовище для гри в Шашки (6x6).

Кодування дошки:
  0  = порожня клітинка
  1  = фігура гравця 1
  2  = дамка гравця 1
 -1  = фігура гравця -1
 -2  = дамка гравця -1

Гравець 1 ходить "вгору" (зменшення рядка), гравець -1 — "вниз".
Середовище не містить вбудованого суперника — кожен виклик step()
обробляє один хід поточного гравця (current_player).
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class CheckersEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, max_steps=200, render_mode=None):
        super().__init__()
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Спостереження: плаский масив 6x6 (значення від -2 до 2)
        self.observation_space = spaces.Box(low=-2, high=2, shape=(36,), dtype=np.int8)

        # Дія: (from_pos * 36 + to_pos), де pos = row*6 + col
        self.action_space = spaces.Discrete(36 * 36)

        self.board = None
        self.steps = 0
        self.current_player = 1

    # ------------------------------------------------------------------
    # Ініціалізація

    def _init_board(self):
        board = np.zeros((6, 6), dtype=np.int8)
        # Гравець -1 — рядки 0-1 (зверху)
        for row in range(2):
            for col in range(6):
                if (row + col) % 2 == 1:
                    board[row][col] = -1
        # Гравець 1 — рядки 4-5 (знизу)
        for row in range(4, 6):
            for col in range(6):
                if (row + col) % 2 == 1:
                    board[row][col] = 1
        return board

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board = self._init_board()
        self.steps = 0
        self.current_player = 1
        self.move_history = []
        return self._obs(), {}

    # ------------------------------------------------------------------
    # Допоміжні методи

    def _get_valid_moves(self, player):
        """Повертає список валідних ходів (fr, fc, tr, tc) для гравця."""
        normal, captures = [], []

        for row in range(6):
            for col in range(6):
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
                    if not (0 <= nr < 6 and 0 <= nc < 6):
                        continue
                    target = self.board[nr][nc]
                    if target == 0:
                        normal.append((row, col, nr, nc))
                    elif (target > 0) != (player > 0):  # ворожа фігура
                        jr, jc = nr + dr, nc + dc
                        if 0 <= jr < 6 and 0 <= jc < 6 and self.board[jr][jc] == 0:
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
        elif player == -1 and tr == 5:
            self.board[tr][tc] = -2
            became_king = True

        return {
            "player": player,
            "piece": int(piece),
            "from": (fr, fc),
            "to": (tr, tc),
            "captured_pos": captured_pos,
            "captured_piece": captured_piece,
            "became_king": became_king,
        }

    def _check_game_over(self):
        """Повертає (game_over, winner). winner: 1, -1 або 0 (нічия)."""
        p1_pieces = int(np.sum(self.board > 0))
        p2_pieces = int(np.sum(self.board < 0))

        if p1_pieces == 0:
            return True, -1
        if p2_pieces == 0:
            return True, 1

        p1_moves = self._get_valid_moves(1)
        p2_moves = self._get_valid_moves(-1)

        if not p1_moves and not p2_moves:
            return True, 0
        if not p1_moves:
            return True, -1
        if not p2_moves:
            return True, 1

        return False, 0

    # ------------------------------------------------------------------
    # Кодування дій

    def _action_to_move(self, action):
        from_pos, to_pos = divmod(action, 36)
        return from_pos // 6, from_pos % 6, to_pos // 6, to_pos % 6

    def _move_to_action(self, move):
        fr, fc, tr, tc = move
        return (fr * 6 + fc) * 36 + (tr * 6 + tc)

    def get_valid_actions(self):
        """Валідні індекси дій для поточного гравця (current_player)."""
        return [self._move_to_action(m) for m in self._get_valid_moves(self.current_player)]

    # ------------------------------------------------------------------
    # Основний цикл

    def step(self, action):
        """Один хід поточного гравця. Після ходу current_player перемикається."""
        move = self._action_to_move(action)
        valid_moves = self._get_valid_moves(self.current_player)

        if move not in valid_moves:
            # Невалідний хід — не перемикаємо гравця
            return self._obs(), 0.0, False, False, {"invalid": True}

        self.steps += 1
        event = self._apply_move(move, self.current_player)
        event["step"] = self.steps
        self.move_history.append(event)

        game_over, winner = self._check_game_over()

        # Перемикаємо хід
        self.current_player *= -1

        if game_over:
            return self._obs(), float(winner), True, False, {
                "winner": winner, "last_events": [event],
            }

        if self.steps >= self.max_steps:
            return self._obs(), 0.0, True, False, {
                "winner": 0, "last_events": [event],
            }

        return self._obs(), 0.0, False, False, {"last_events": [event]}

    def _obs(self):
        return self.board.flatten().copy()

    # ------------------------------------------------------------------
    # Перспектива гравця (для self-play)

    @staticmethod
    def flip_obs(obs):
        """Віддзеркалює спостереження: міняє знаки та розвертає рядки."""
        board = obs.reshape(6, 6)
        return (-board[::-1]).flatten().copy()

    @staticmethod
    def flip_action(action):
        """Віддзеркалює дію (вертикально)."""
        from_pos, to_pos = divmod(action, 36)
        fr, fc = divmod(from_pos, 6)
        tr, tc = divmod(to_pos, 6)
        new_from = (5 - fr) * 6 + fc
        new_to = (5 - tr) * 6 + tc
        return new_from * 36 + new_to

    def obs_for_current_player(self):
        """Спостереження з перспективи поточного гравця.

        Гравець 1 бачить дошку як є.
        Гравець -1 бачить дошку перевернуту і зі зміненими знаками,
        щоб "свої" фігури завжди були додатними.
        """
        obs = self._obs()
        if self.current_player == -1:
            return self.flip_obs(obs)
        return obs

    def valid_actions_for_current_player(self):
        """Валідні дії з перспективи поточного гравця."""
        actions = self.get_valid_actions()
        if self.current_player == -1:
            return [self.flip_action(a) for a in actions]
        return actions

    def to_env_action(self, player_action):
        """Конвертує дію з перспективи поточного гравця в координати середовища."""
        if self.current_player == -1:
            return self.flip_action(player_action)
        return player_action

    # ------------------------------------------------------------------
    # Рендеринг

    def render(self):
        symbols = {0: ".", 1: "o", 2: "O", -1: "x", -2: "X"}
        p1_count = int(np.sum(self.board > 0))
        p2_count = int(np.sum(self.board < 0))
        turn = "Гравець 1" if self.current_player == 1 else "Гравець -1"
        lines = [
            f"  0 1 2 3 4 5    P1(o/O): {p1_count}  P2(x/X): {p2_count}  Хід: {turn}"
        ]
        for row in range(6):
            row_str = f"{row} " + " ".join(symbols[int(self.board[row][col])] for col in range(6))
            lines.append(row_str)
        output = "\n".join(lines) + "\n"

        if self.render_mode == "ansi":
            return output
        print(output)
