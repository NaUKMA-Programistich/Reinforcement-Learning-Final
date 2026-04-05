"""
Навчання Q-learning агента для гри в Шашки 6x6 (self-play).

Агент грає сам із собою за обидві сторони. Спостереження
нормалізуються так, що поточний гравець завжди бачить "свої"
фігури як додатні.

Запуск:
    python train.py
    python train.py --episodes 10000
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

from checkers_env import CheckersEnv
from agent import QLearningAgent


def train(
    episodes: int = 5000,
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon_decay: float = 0.995,
    save_path: str = "q_table.pkl",
):
    env = CheckersEnv()
    agent = QLearningAgent(alpha=alpha, gamma=gamma, epsilon_decay=epsilon_decay)

    results = []          # 'win', 'loss', 'draw' (з точки зору гравця 1)
    win_rates = []        # % перемог P1 за кожні 100 епізодів
    LOG_EVERY = 100

    print(f"Навчання (self-play): {episodes} епізодів")
    print("-" * 55)

    for ep in range(episodes):
        env.reset()
        done = False
        info = {}

        # Зберігаємо попередній (obs, action) для кожного гравця
        prev = {1: None, -1: None}

        while not done:
            player = env.current_player
            obs = env.obs_for_current_player()
            valid = env.valid_actions_for_current_player()

            if not valid:
                break

            # Оновлення попереднього переходу цього гравця
            # (стан змінився після ходу суперника — тепер маємо next_state)
            if prev[player] is not None:
                p_obs, p_action = prev[player]
                # Невеликий проміжний сигнал на основі матеріалу
                p1 = float(np.sum(env.board > 0))
                p2 = float(np.sum(env.board < 0))
                r = 0.01 * (p1 - p2) * player / 6.0
                agent.update(p_obs, p_action, r, obs, False, valid)

            action = agent.choose_action(obs, valid)
            env_action = env.to_env_action(action)

            _, _, terminated, truncated, info = env.step(env_action)
            done = terminated or truncated

            prev[player] = (obs, action)

        # Фінальне оновлення для обох гравців
        winner = info.get("winner", 0)
        for p in [1, -1]:
            if prev[p] is not None:
                p_obs, p_action = prev[p]
                final_reward = float(winner) * p  # +1 якщо виграв, -1 якщо програв
                agent.update(p_obs, p_action, final_reward, p_obs, True, [])

        agent.decay_epsilon()

        result = {1: "win", -1: "loss", 0: "draw"}[winner]
        results.append(result)

        if (ep + 1) % LOG_EVERY == 0:
            last = results[-LOG_EVERY:]
            wins   = last.count("win")
            losses = last.count("loss")
            draws  = last.count("draw")
            win_rates.append(wins)
            print(
                f"Ep {ep+1:>6}/{episodes} | "
                f"P1 W:{wins:>3} L:{losses:>3} D:{draws:>3} | "
                f"ε={agent.epsilon:.3f} | "
                f"Q-станів: {len(agent.q_table)}"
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
    plt.ylabel(f"Перемог P1 за {log_every} епізодів")
    plt.title("Q-Learning: Шашки 6×6 — self-play прогрес")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("training_results.png", dpi=120)
    plt.show()
    print("Графік збережено: training_results.png")


# ------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Навчання Q-learning агента для Шашок 6x6 (self-play)")
    p.add_argument("--episodes",       type=int,   default=5000)
    p.add_argument("--alpha",          type=float, default=0.1)
    p.add_argument("--gamma",          type=float, default=0.95)
    p.add_argument("--epsilon-decay",  type=float, default=0.995)
    p.add_argument("--save",           type=str,   default="q_table.pkl")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train(
        episodes=args.episodes,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_decay=args.epsilon_decay,
        save_path=args.save,
    )
