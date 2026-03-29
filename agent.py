"""
Q-learning агент для гри в Шашки.

Використовує словник як Q-таблицю (стан → словник {дія: значення}).
Такий підхід не потребує фіксованого розміру таблиці та
автоматично обробляє великий простір станів.
"""

import pickle
import numpy as np


class QLearningAgent:
    def __init__(
        self,
        alpha=0.1,           # швидкість навчання
        gamma=0.95,          # коефіцієнт дисконтування
        epsilon=1.0,         # початкова ймовірність дослідження
        epsilon_min=0.05,
        epsilon_decay=0.995,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table: dict = {}  # {state_key: {action: q_value}}

    # ------------------------------------------------------------------

    def _key(self, state):
        return tuple(state)

    def _q(self, state):
        """Повертає словник Q-значень для стану (створює порожній якщо немає)."""
        key = self._key(state)
        if key not in self.q_table:
            self.q_table[key] = {}
        return self.q_table[key]

    # ------------------------------------------------------------------

    def choose_action(self, state, valid_actions: list) -> int:
        """Epsilon-жадібна стратегія."""
        if not valid_actions:
            return None

        if np.random.random() < self.epsilon:
            return int(np.random.choice(valid_actions))

        q = self._q(state)
        return max(valid_actions, key=lambda a: q.get(a, 0.0))

    def update(self, state, action, reward, next_state, done, next_valid_actions):
        """Оновлення Q-значення за правилом Q-learning."""
        q = self._q(state)

        if done or not next_valid_actions:
            target = reward
        else:
            next_q = self._q(next_state)
            best_next = max(next_q.get(a, 0.0) for a in next_valid_actions)
            target = reward + self.gamma * best_next

        q[action] = q.get(action, 0.0) + self.alpha * (target - q.get(action, 0.0))

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"q_table": self.q_table, "epsilon": self.epsilon}, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = data["q_table"]
        self.epsilon = data.get("epsilon", self.epsilon_min)
