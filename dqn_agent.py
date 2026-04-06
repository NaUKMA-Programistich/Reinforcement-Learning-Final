"""
DQN агент для гри в Шашки.

Ідея:
- Стан подається як тензор [5, board_size, board_size] (чотири канали фігур + канал ходу)
- Мережа апроксимує Q(s, a) для всіх legal action pairs
- При виборі дії застосовується маска валідних ходів
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


Transition = Tuple[np.ndarray, int, float, np.ndarray, float, np.ndarray]


class BoardQNet(nn.Module):
    def __init__(self, board_size: int, action_size: int):
        super().__init__()
        self.board_size = board_size
        self.features = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * board_size * board_size, 256),
            nn.ReLU(),
            nn.Linear(256, action_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.head(x)


@dataclass
class DQNConfig:
    board_size: int = 8
    gamma: float = 0.99
    lr: float = 3e-4
    batch_size: int = 128
    buffer_size: int = 100_000
    target_update_every: int = 1000
    tau: float = 0.005
    epsilon: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.9995
    reward_clip: float = 1.0


class DQNAgent:
    def __init__(self, config: DQNConfig | None = None, device: str | None = None, board_size: int | None = None):
        self.config = config or DQNConfig()
        self.board_size = board_size or self.config.board_size
        self.board_area = self.board_size * self.board_size
        self.action_size = self.board_area * self.board_area
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.online = BoardQNet(self.board_size, self.action_size).to(self.device)
        self.target = BoardQNet(self.board_size, self.action_size).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = optim.Adam(self.online.parameters(), lr=self.config.lr, eps=1e-5)
        # Huber loss is more robust to large TD errors than MSE.
        self.loss_fn = nn.SmoothL1Loss(beta=1.0)

        self.replay: Deque[Transition] = deque(maxlen=self.config.buffer_size)
        self.train_steps = 0
        self.epsilon = self.config.epsilon

    # ------------------------------------------------------------------
    # Стан -> тензор

    def obs_to_tensor(self, obs: np.ndarray) -> np.ndarray:
        """
        Перетворення спостереження env у тензор [5, board_size, board_size].

        Канали:
          0: білі шашки
          1: білі дамки
          2: чорні шашки
          3: чорні дамки
          4: чия черга (+1 або -1), заповнений весь канал
        """
        board = obs[:-1].reshape(self.board_size, self.board_size)
        player = float(obs[-1])

        c0 = (board == 1).astype(np.float32)
        c1 = (board == 2).astype(np.float32)
        c2 = (board == -1).astype(np.float32)
        c3 = (board == -2).astype(np.float32)
        c4 = np.full((self.board_size, self.board_size), player, dtype=np.float32)

        return np.stack([c0, c1, c2, c3, c4], axis=0)

    @staticmethod
    def actions_to_mask(valid_actions: List[int], action_size: int) -> np.ndarray:
        mask = np.zeros(action_size, dtype=np.bool_)
        if valid_actions:
            mask[np.asarray(valid_actions, dtype=np.int64)] = True
        return mask

    # ------------------------------------------------------------------
    # Вибір дії

    def choose_action(self, state_t: np.ndarray, valid_actions: List[int]) -> int:
        if not valid_actions:
            return -1

        if random.random() < self.epsilon:
            return int(random.choice(valid_actions))

        s = torch.tensor(state_t, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q = self.online(s)[0].detach().cpu().numpy()

        best_idx = int(np.argmax(q[np.asarray(valid_actions, dtype=np.int64)]))
        return int(valid_actions[best_idx])

    # ------------------------------------------------------------------
    # Replay + оптимізація

    def remember(
        self,
        state_t: np.ndarray,
        action: int,
        reward: float,
        next_state_t: np.ndarray,
        done: bool,
        next_valid_actions: List[int],
    ) -> None:
        r = float(np.clip(reward, -self.config.reward_clip, self.config.reward_clip))
        next_mask = self.actions_to_mask(next_valid_actions, self.action_size)
        self.replay.append((state_t, int(action), r, next_state_t, float(done), next_mask))

    def train_step(self) -> float | None:
        if len(self.replay) < self.config.batch_size:
            return None

        batch = random.sample(self.replay, self.config.batch_size)

        states = torch.tensor(np.stack([b[0] for b in batch]), dtype=torch.float32, device=self.device)
        actions = torch.tensor([b[1] for b in batch], dtype=torch.long, device=self.device)
        rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.stack([b[3] for b in batch]), dtype=torch.float32, device=self.device)
        dones = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=self.device)
        next_masks = torch.tensor(np.stack([b[5] for b in batch]), dtype=torch.bool, device=self.device)

        q_values = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: action selection by online net, evaluation by target net.
            next_q_online = self.online(next_states)
            next_q_target = self.target(next_states)

            masked_online = next_q_online.masked_fill(~next_masks, -1e9)
            next_actions = masked_online.argmax(dim=1, keepdim=True)
            next_best = next_q_target.gather(1, next_actions).squeeze(1)
            has_next = next_masks.any(dim=1)
            next_best = torch.where(has_next, next_best, torch.zeros_like(next_best))
            target = rewards + self.config.gamma * (1.0 - dones) * next_best

        loss = self.loss_fn(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=5.0)
        self.optimizer.step()

        self.train_steps += 1
        # Soft target update each step to avoid abrupt target shifts.
        tau = self.config.tau
        for t_param, o_param in zip(self.target.parameters(), self.online.parameters()):
            t_param.data.mul_(1.0 - tau).add_(tau * o_param.data)

        if self.train_steps % self.config.target_update_every == 0:
            self.target.load_state_dict(self.online.state_dict())

        return float(loss.item())

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)

    # ------------------------------------------------------------------
    # Збереження / завантаження

    def save(self, path: str) -> None:
        payload = {
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "config": self.config.__dict__,
            "board_size": self.board_size,
        }
        torch.save(payload, path)

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device)
        saved_board_size = int(payload.get("board_size", self.board_size))
        if saved_board_size != self.board_size:
            raise ValueError(
                f"Несумісний board_size: модель з {saved_board_size}x{saved_board_size}, "
                f"а агент очікує {self.board_size}x{self.board_size}"
            )
        self.online.load_state_dict(payload["online"])
        self.target.load_state_dict(payload.get("target", payload["online"]))
        if "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        self.epsilon = float(payload.get("epsilon", self.config.epsilon_min))
        self.target.eval()
