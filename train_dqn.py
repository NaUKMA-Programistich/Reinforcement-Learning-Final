"""
Навчання DQN-агента для шашок 6x6.

Приклади запуску:
  python train_dqn.py --episodes 20000 --opponent-mode random
  python train_dqn.py --episodes 20000 --opponent-mode selfplay
"""

from __future__ import annotations

import argparse
import numpy as np
import matplotlib.pyplot as plt

from checkers_env import CheckersEnv
from dqn_agent import DQNAgent, DQNConfig


def train_dqn(
    episodes: int = 10000,
    opponent_mode: str = "random",
    gamma: float = 0.99,
    lr: float = 1e-3,
    batch_size: int = 128,
    buffer_size: int = 100_000,
    target_update_every: int = 500,
    epsilon_decay: float = 0.9995,
    save_path: str = "dqn_model.pt",
):
    if opponent_mode not in {"random", "selfplay"}:
        raise ValueError("opponent_mode має бути 'random' або 'selfplay'")

    cfg = DQNConfig(
        gamma=gamma,
        lr=lr,
        batch_size=batch_size,
        buffer_size=buffer_size,
        target_update_every=target_update_every,
        epsilon_decay=epsilon_decay,
    )

    env = CheckersEnv(start_player=1)
    agent = DQNAgent(config=cfg)

    results = []
    win_rates = []
    losses = []
    LOG_EVERY = 100

    print(
        f"DQN навчання: {episodes} епізодів | режим суперника={opponent_mode} | device={agent.device}"
    )
    print("-" * 80)

    for ep in range(episodes):
        obs, _ = env.reset(options={"start_player": 1})
        done = False
        info = {"winner": 0}

        while not done:
            player = int(obs[-1])
            valid_actions = env.get_valid_actions(player)
            if not valid_actions:
                info = {"winner": -player}
                break

            if opponent_mode == "random" and player == -1:
                action = int(np.random.choice(valid_actions))
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                continue

            state_t = agent.obs_to_tensor(obs)
            action = agent.choose_action(state_t, valid_actions)

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            next_valid = env.get_valid_actions(int(next_obs[-1])) if not done else []
            next_state_t = agent.obs_to_tensor(next_obs)

            agent.remember(state_t, action, reward, next_state_t, done, next_valid)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)

            obs = next_obs

        agent.decay_epsilon()

        winner = info.get("winner", 0)
        # Метрика завжди відносно білих (+1), щоб було стабільно для random/selfplay
        result = {1: "win", -1: "loss", 0: "draw"}[winner]
        results.append(result)

        if (ep + 1) % LOG_EVERY == 0:
            last = results[-LOG_EVERY:]
            wins = last.count("win")
            losses_n = last.count("loss")
            draws = last.count("draw")
            avg_loss = float(np.mean(losses[-500:])) if losses else 0.0
            win_rates.append(wins)
            print(
                f"Ep {ep+1:>6}/{episodes} | "
                f"W:{wins:>3} L:{losses_n:>3} D:{draws:>3} | "
                f"eps={agent.epsilon:.3f} | "
                f"replay={len(agent.replay):>6} | "
                f"loss={avg_loss:.4f}"
            )

    agent.save(save_path)
    print(f"\nМодель збережено: {save_path}")

    _plot(win_rates, LOG_EVERY)
    return agent


def _plot(win_rates: list, log_every: int):
    episodes = range(log_every, (len(win_rates) + 1) * log_every, log_every)
    plt.figure(figsize=(10, 4))
    plt.plot(list(episodes), win_rates, marker="o", linewidth=1.5)
    plt.xlabel("Епізод")
    plt.ylabel(f"Перемог білих за {log_every} епізодів")
    plt.title("DQN: Шашки 6×6 — прогрес навчання")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("training_results_dqn.png", dpi=120)
    plt.show()
    print("Графік збережено: training_results_dqn.png")


def _parse_args():
    p = argparse.ArgumentParser(description="Навчання DQN агента для Шашок 6x6")
    p.add_argument("--episodes", type=int, default=10000)
    p.add_argument("--opponent-mode", type=str, default="random", choices=["random", "selfplay"])
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--buffer-size", type=int, default=100000)
    p.add_argument("--target-update-every", type=int, default=500)
    p.add_argument("--epsilon-decay", type=float, default=0.9995)
    p.add_argument("--save", type=str, default="dqn_model.pt")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train_dqn(
        episodes=args.episodes,
        opponent_mode=args.opponent_mode,
        gamma=args.gamma,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        target_update_every=args.target_update_every,
        epsilon_decay=args.epsilon_decay,
        save_path=args.save,
    )
