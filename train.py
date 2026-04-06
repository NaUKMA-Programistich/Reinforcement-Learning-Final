"""
Навчання Q-learning агента для гри в Шашки 8x8.

Запуск:
    python train.py
    python train.py --episodes 10000 --opponent-mode random
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from checkers_env import CheckersEnv
from agent import QLearningAgent
from experiment_utils import create_experiment_dir, write_hyperparameters


def train(
    episodes: int = 5000,
    opponent_mode: str = "random",
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon_decay: float = 0.995,
    save_path: str = "q_table.pkl",
):
    if opponent_mode not in {"random", "selfplay"}:
        raise ValueError("opponent_mode має бути 'random' або 'selfplay'")

    experiment_dir = create_experiment_dir()
    final_model_path = experiment_dir / Path(save_path).name
    plot_path = experiment_dir / "training_results.png"
    hyperparameters_path = experiment_dir / "hyperparameters.txt"

    env = CheckersEnv(board_size=8, initial_rows=3, max_steps=400, start_player=1)
    agent = QLearningAgent(alpha=alpha, gamma=gamma, epsilon_decay=epsilon_decay)

    write_hyperparameters(
        hyperparameters_path,
        {
            "episodes": episodes,
            "opponent_mode": opponent_mode,
            "alpha": alpha,
            "gamma": gamma,
            "epsilon_decay": epsilon_decay,
            "save_path": str(final_model_path),
            "board_size": 8,
            "initial_rows": 3,
            "max_steps": 400,
            "experiment_dir": str(experiment_dir),
        },
    )

    results = []          # 'win', 'loss', 'draw' за кожен епізод
    win_rates = []        # % перемог за кожні 100 епізодів
    LOG_EVERY = 100

    print(f"Навчання: {episodes} епізодів | режим суперника={opponent_mode}")
    print(f"Experiment folder: {experiment_dir}")
    print("-" * 55)

    def canon_state(obs: np.ndarray, player: int) -> np.ndarray:
        board = obs[:-1].astype(np.int8)
        return board * player

    for ep in range(episodes):
        obs, _ = env.reset(options={"start_player": 1})
        done = False
        info = {"winner": 0}

        while not done:
            player = int(obs[-1])

            if opponent_mode == "selfplay" or player == 1:
                state = canon_state(obs, player)
                valid_actions = env.get_valid_actions(player)
                if not valid_actions:
                    info = {"winner": -player}
                    break

                action = agent.choose_action(state, valid_actions)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                next_player = int(next_obs[-1])
                next_state = canon_state(next_obs, next_player)
                next_valid = env.get_valid_actions(next_player) if not done else []
                agent.update(state, action, reward, next_state, done, next_valid)
                obs = next_obs
                continue

            # Режим random: хід суперника виконується випадково, без оновлення Q
            valid_actions = env.get_valid_actions(player)
            if not valid_actions:
                info = {"winner": -player}
                break

            action = int(np.random.choice(valid_actions))
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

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

    agent.save(str(final_model_path))
    print(f"\nМодель збережено: {final_model_path}")
    print(f"Параметри збережено: {hyperparameters_path}")

    _plot(win_rates, LOG_EVERY, plot_path)
    return agent


def _plot(win_rates: list, log_every: int, plot_path: Path):
    episodes = range(log_every, (len(win_rates) + 1) * log_every, log_every)
    plt.figure(figsize=(10, 4))
    plt.plot(list(episodes), win_rates, marker="o", linewidth=1.5)
    plt.xlabel("Епізод")
    plt.ylabel(f"Перемог за {log_every} епізодів")
    plt.title("Q-Learning: Шашки 8×8 — прогрес навчання")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=120)
    plt.show()
    print(f"Графік збережено: {plot_path}")


# ------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Навчання Q-learning агента для Шашок 8x8")
    p.add_argument("--episodes",              type=int,   default=5000)
    p.add_argument("--opponent-mode",         type=str,   default="random", choices=["random", "selfplay"])
    p.add_argument("--alpha",                 type=float, default=0.1)
    p.add_argument("--gamma",                 type=float, default=0.95)
    p.add_argument("--epsilon-decay",         type=float, default=0.995)
    p.add_argument("--save",                  type=str,   default="q_table.pkl")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train(
        episodes=args.episodes,
        opponent_mode=args.opponent_mode,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_decay=args.epsilon_decay,
        save_path=args.save,
    )
