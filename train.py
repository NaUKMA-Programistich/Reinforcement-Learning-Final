"""
Навчання Q-learning агента для гри в Шашки 6x6.

Запуск:
    python train.py
    python train.py --episodes 10000 --opponent-random-prob 0.5
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

from checkers_env import CheckersEnv
from agent import QLearningAgent


def train(
    episodes: int = 5000,
    opponent_random_prob: float = 0.3,
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon_decay: float = 0.995,
    save_path: str = "q_table.pkl",
):
    env = CheckersEnv(opponent_random_prob=opponent_random_prob)
    agent = QLearningAgent(alpha=alpha, gamma=gamma, epsilon_decay=epsilon_decay)

    results = []          # 'win', 'loss', 'draw' за кожен епізод
    win_rates = []        # % перемог за кожні 100 епізодів
    LOG_EVERY = 100

    print(f"Навчання: {episodes} епізодів | суперник рандом={opponent_random_prob}")
    print("-" * 55)

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        result = "draw"

        while not done:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break

            action = agent.choose_action(state, valid_actions)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            next_valid = env.get_valid_actions() if not done else []
            agent.update(state, action, reward, next_state, done, next_valid)
            state = next_state

        agent.decay_epsilon()

        winner = info.get("winner", 0)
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
                f"W:{wins:>3} L:{losses:>3} D:{draws:>3} | "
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
    plt.ylabel(f"Перемог за {log_every} епізодів")
    plt.title("Q-Learning: Шашки 6×6 — прогрес навчання")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("training_results.png", dpi=120)
    plt.show()
    print("Графік збережено: training_results.png")


# ------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Навчання Q-learning агента для Шашок 6x6")
    p.add_argument("--episodes",              type=int,   default=5000)
    p.add_argument("--opponent-random-prob",  type=float, default=0.3)
    p.add_argument("--alpha",                 type=float, default=0.1)
    p.add_argument("--gamma",                 type=float, default=0.95)
    p.add_argument("--epsilon-decay",         type=float, default=0.995)
    p.add_argument("--save",                  type=str,   default="q_table.pkl")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train(
        episodes=args.episodes,
        opponent_random_prob=args.opponent_random_prob,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_decay=args.epsilon_decay,
        save_path=args.save,
    )
