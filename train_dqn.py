"""
Навчання DQN-агента для шашок 8x8.

Приклади запуску:
  python train_dqn.py --episodes 20000 --opponent-mode random
  python train_dqn.py --episodes 20000 --opponent-mode selfplay
"""

from __future__ import annotations

import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path

from checkers_env import CheckersEnv
from dqn_agent import DQNAgent, DQNConfig
from experiment_utils import create_experiment_dir, write_hyperparameters


def evaluate_agent(agent: DQNAgent, env: CheckersEnv, num_games: int = 100) -> float:
    """Evaluate agent with epsilon=0 against random opponent. Returns win rate (0-100)."""
    old_eps = agent.epsilon
    agent.epsilon = 0.0
    wins = 0

    for _ in range(num_games):
        obs, _ = env.reset(options={"start_player": 1})
        done = False

        while not done:
            player = int(obs[-1])
            valid_actions = env.get_valid_actions(player)
            if not valid_actions:
                break

            if player == -1:
                action = int(np.random.choice(valid_actions))
            else:
                state_t = agent.obs_to_tensor(obs)
                action = agent.choose_action(state_t, valid_actions)

            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        if info.get("winner") == 1:
            wins += 1

    agent.epsilon = old_eps
    return 100.0 * wins / num_games


def train_dqn(
    episodes: int = 10000,
    opponent_mode: str = "random",
    board_size: int = 8,
    initial_rows: int = 3,
    max_steps: int = 400,
    gamma: float = 0.99,
    lr: float = 3e-4,
    batch_size: int = 128,
    buffer_size: int = 100_000,
    target_update_every: int = 1000,
    tau: float = 0.005,
    epsilon_decay: float = 0.9995,
    reward_clip: float = 1.0,
    save_path: str = "dqn_model.pt",
    eval_every: int = 500,
    eval_games: int = 50,
    chart_every: int = 500,
):
    if opponent_mode not in {"random", "selfplay"}:
        raise ValueError("opponent_mode має бути 'random' або 'selfplay'")

    experiment_dir = create_experiment_dir()
    final_model_path = experiment_dir / Path(save_path).name
    best_checkpoint_path = experiment_dir / f"{Path(save_path).stem}_best{Path(save_path).suffix}"
    plot_path = experiment_dir / "training_results_dqn.png"
    hyperparameters_path = experiment_dir / "hyperparameters.txt"

    cfg = DQNConfig(
        gamma=gamma,
        lr=lr,
        batch_size=batch_size,
        buffer_size=buffer_size,
        target_update_every=target_update_every,
        tau=tau,
        epsilon_decay=epsilon_decay,
        reward_clip=reward_clip,
    )

    env = CheckersEnv(board_size=board_size, initial_rows=initial_rows, max_steps=max_steps, start_player=1)
    agent = DQNAgent(config=cfg, board_size=board_size)

    write_hyperparameters(
        hyperparameters_path,
        {
            "episodes": episodes,
            "opponent_mode": opponent_mode,
            "board_size": board_size,
            "initial_rows": initial_rows,
            "max_steps": max_steps,
            "gamma": gamma,
            "lr": lr,
            "batch_size": batch_size,
            "buffer_size": buffer_size,
            "target_update_every": target_update_every,
            "tau": tau,
            "epsilon_decay": epsilon_decay,
            "reward_clip": reward_clip,
            "eval_every": eval_every,
            "eval_games": eval_games,
            "chart_every": chart_every,
            "save_path": str(final_model_path),
            "best_checkpoint_path": str(best_checkpoint_path),
            "experiment_dir": str(experiment_dir),
        },
    )

    results = []
    win_rates = []
    losses = []
    eval_results = []
    best_eval_win_rate = 0.0
    LOG_EVERY = 100

    print(
        f"DQN навчання: {episodes} епізодів | board={board_size}x{board_size} | режим суперника={opponent_mode} | device={agent.device}"
    )
    print(f"Experiment folder: {experiment_dir}")
    print(f"Оцінка кожні {eval_every} епізодів, checkpoint: {best_checkpoint_path}")
    print(f"Графік зберігається кожні {chart_every} епізодів: {plot_path}")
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
            q_probe = 0.0
            if len(agent.replay) >= agent.config.batch_size:
                probe_state = agent.replay[-1][0]
                with torch.no_grad():
                    q_vals = agent.online(
                        torch.tensor(probe_state, dtype=torch.float32, device=agent.device).unsqueeze(0)
                    )[0]
                q_probe = float(q_vals.abs().mean().item())
            win_rates.append(wins)
            print(
                f"Ep {ep+1:>6}/{episodes} | "
                f"W:{wins:>3} L:{losses_n:>3} D:{draws:>3} | "
                f"eps={agent.epsilon:.3f} | "
                f"replay={len(agent.replay):>6} | "
                f"loss={avg_loss:.4f} | "
                f"|Q|={q_probe:.3f}"
            )

        # Periodic evaluation and checkpointing
        if (ep + 1) % eval_every == 0:
            eval_wr = evaluate_agent(agent, env, eval_games)
            eval_results.append(eval_wr)
            print(
                f"  [EVAL @ Ep {ep+1}] Оцінка {eval_games} ігор | "
                f"Win Rate (eps=0): {eval_wr:.1f}% | "
                f"Best so far: {best_eval_win_rate:.1f}%"
            )
            if eval_wr > best_eval_win_rate:
                best_eval_win_rate = eval_wr
                agent.save(str(best_checkpoint_path))
                print(f"  ✓ Нова найкраща модель збережена: {best_checkpoint_path}")

        # Periodic chart saving for interrupted/stale runs.
        if chart_every > 0 and (ep + 1) % chart_every == 0:
            _plot(win_rates, LOG_EVERY, plot_path, eval_results, eval_every, show=False)
            print(f"  [PLOT @ Ep {ep+1}] Графік оновлено: {plot_path}")

    agent.save(str(final_model_path))
    print(f"\nФінальна модель збережено: {final_model_path}")
    print(f"Параметри збережено: {hyperparameters_path}")
    print(f"Найкраща модель (за оцінкою): {best_checkpoint_path} (win rate={best_eval_win_rate:.1f}%)")

    _plot(win_rates, LOG_EVERY, plot_path, eval_results, eval_every, show=True)
    return agent


def _plot(
    win_rates: list,
    log_every: int,
    plot_path: Path,
    eval_results: list = None,
    eval_every: int = 500,
    show: bool = False,
):
    fig, ax = plt.subplots(figsize=(12, 5))
    
    episodes = range(log_every, (len(win_rates) + 1) * log_every, log_every)
    ax.plot(list(episodes), win_rates, marker="o", linewidth=1.5, label="Training (100 games)")
    
    if eval_results:
        eval_episodes = range(eval_every, (len(eval_results) + 1) * eval_every, eval_every)
        ax.plot(list(eval_episodes), eval_results, marker="s", linewidth=2, label="Evaluation (greedy, eps=0)")
    
    ax.set_xlabel("Епізод")
    ax.set_ylabel("Win Rate (%)")
    ax.set_title("DQN: Шашки 8×8 — прогрес навчання")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_ylim([0, 105])
    plt.tight_layout()
    plt.savefig(plot_path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
    print(f"Графік збережено: {plot_path}")


def _parse_args():
    p = argparse.ArgumentParser(description="Навчання DQN агента для Шашок 8x8")
    p.add_argument("--episodes", type=int, default=10000)
    p.add_argument("--opponent-mode", type=str, default="random", choices=["random", "selfplay"])
    p.add_argument("--board-size", type=int, default=8)
    p.add_argument("--initial-rows", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--target-update-every", type=int, default=1000)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--epsilon-decay", type=float, default=0.9995)
    p.add_argument("--reward-clip", type=float, default=1.0)
    p.add_argument("--save", type=str, default="dqn_model.pt")
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-games", type=int, default=50)
    p.add_argument("--chart-every", type=int, default=500)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train_dqn(
        episodes=args.episodes,
        opponent_mode=args.opponent_mode,
        board_size=args.board_size,
        initial_rows=args.initial_rows,
        max_steps=args.max_steps,
        gamma=args.gamma,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        target_update_every=args.target_update_every,
        tau=args.tau,
        epsilon_decay=args.epsilon_decay,
        reward_clip=args.reward_clip,
        save_path=args.save,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        chart_every=args.chart_every,
    )
