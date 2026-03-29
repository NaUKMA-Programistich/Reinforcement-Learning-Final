"""
Gymnasium середовище для гри в Шашки (6x6).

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

    def __init__(self, opponent_random_prob=0.3, max_steps=200, render_mode=None):
        super().__init__()
        self.opponent_random_prob = opponent_random_prob  # стохастичний суперник
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Спостереження: плаский масив 6x6 (значення від -2 до 2)
        self.observation_space = spaces.Box(low=-2, high=2, shape=(36,), dtype=np.int8)

        # Дія: (from_pos * 36 + to_pos), де pos = row*6 + col
        self.action_space = spaces.Discrete(36 * 36)

        self.board = None
        self.steps = 0

    # ------------------------------------------------------------------
    # Ініціалізація

    def _init_board(self):
        board = np.zeros((6, 6), dtype=np.int8)
        # Суперник — рядки 0-1 (зверху)
        for row in range(2):
            for col in range(6):
                if (row + col) % 2 == 1:
                    board[row][col] = -1
        # Агент — рядки 4-5 (знизу)
        for row in range(4, 6):
            for col in range(6):
                if (row + col) % 2 == 1:
                    board[row][col] = 1
        return board

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board = self._init_board()
        self.steps = 0
        self.move_history = []
        return self.board.flatten().copy(), {}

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
            "player": "agent" if player == 1 else "opp",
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
        from_pos, to_pos = divmod(action, 36)
        return from_pos // 6, from_pos % 6, to_pos // 6, to_pos % 6

    def _move_to_action(self, move):
        fr, fc, tr, tc = move
        return (fr * 6 + fc) * 36 + (tr * 6 + tc)

    def get_valid_actions(self):
        """Валідні індекси дій для поточного стану (хід агента)."""
        return [self._move_to_action(m) for m in self._get_valid_moves(1)]

    # ------------------------------------------------------------------
    # Основний цикл

    def step(self, action):
        self.steps += 1
        move = self._action_to_move(action)
        valid_moves = self._get_valid_moves(1)

        if move not in valid_moves:
            # Невалідний хід — штраф
            return self.board.flatten().copy(), -0.1, False, False, {"invalid": True}

        agent_event = self._apply_move(move, 1)
        agent_event["step"] = self.steps
        self.move_history.append(agent_event)

        game_over, winner = self._check_game_over()
        if game_over:
            return self._obs(), float(winner), True, False, {"winner": winner, "last_events": [agent_event]}

        # Хід суперника (стохастичний)
        opp_event = None
        opp_moves = self._get_valid_moves(-1)
        if opp_moves:
            if np.random.random() < self.opponent_random_prob:
                opp_move = opp_moves[np.random.randint(len(opp_moves))]
            else:
                # Жадібний: якщо є взяття — бере, інакше перший хід
                captures = [m for m in opp_moves if abs(m[2] - m[0]) == 2]
                opp_move = captures[0] if captures else opp_moves[0]
            opp_event = self._apply_move(opp_move, -1)
            opp_event["step"] = self.steps
            self.move_history.append(opp_event)

        game_over, winner = self._check_game_over()
        last_events = [e for e in [agent_event, opp_event] if e is not None]
        if game_over:
            return self._obs(), float(winner), True, False, {"winner": winner, "last_events": last_events}

        # Невеликий проміжний сигнал на основі матеріалу
        agent_pieces = float(np.sum(self.board > 0))
        opp_pieces   = float(np.sum(self.board < 0))
        reward = 0.01 * (agent_pieces - opp_pieces) / 6.0

        if self.steps >= self.max_steps:
            return self._obs(), 0.0, True, False, {"winner": 0}

        return self._obs(), reward, False, False, {"last_events": last_events}

    def _obs(self):
        return self.board.flatten().copy()

    # ------------------------------------------------------------------
    # Рендеринг

    def render(self):
        symbols = {0: ".", 1: "o", 2: "O", -1: "x", -2: "X"}
        agent_count = int(np.sum(self.board > 0))
        opp_count   = int(np.sum(self.board < 0))
        lines = [
            f"  0 1 2 3 4 5    Агент(o/O): {agent_count}  Суперник(x/X): {opp_count}"
        ]
        for row in range(6):
            row_str = f"{row} " + " ".join(symbols[int(self.board[row][col])] for col in range(6))
            lines.append(row_str)
        output = "\n".join(lines) + "\n"

        if self.render_mode == "ansi":
            return output
        print(output)
