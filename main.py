"""
Головний файл: меню для навчання, перегляду гри та оцінки агента.

Запуск:
    python main.py
"""

import os
import time
import numpy as np

from checkers_env import CheckersEnv
from agent import QLearningAgent

MODEL_PATH = "q_table.pkl"


# ------------------------------------------------------------------
# Навчання

def run_train():
    episodes = int(input("Кількість епізодів [5000]: ").strip() or 5000)
    mode = (input("Режим суперника (random/selfplay) [random]: ").strip() or "random").lower()
    if mode not in {"random", "selfplay"}:
        print("Невірний режим. Використано: random")
        mode = "random"
    alpha = float(input("Швидкість навчання alpha [0.1]: ").strip() or 0.1)
    gamma = float(input("Дисконт gamma [0.95]: ").strip() or 0.95)

    from train import train
    train(
        episodes=episodes,
        opponent_mode=mode,
        alpha=alpha,
        gamma=gamma,
        save_path=MODEL_PATH,
    )


def run_train_dqn():
    episodes = int(input("Кількість епізодів [10000]: ").strip() or 10000)
    mode = (input("Режим суперника (random/selfplay) [random]: ").strip() or "random").lower()
    if mode not in {"random", "selfplay"}:
        print("Невірний режим. Використано: random")
        mode = "random"

    lr = float(input("Learning rate [0.001]: ").strip() or 0.001)
    gamma = float(input("Дисконт gamma [0.99]: ").strip() or 0.99)

    from train_dqn import train_dqn
    train_dqn(
        episodes=episodes,
        opponent_mode=mode,
        board_size=8,
        lr=lr,
        gamma=gamma,
        save_path="dqn_model.pt",
    )


# ------------------------------------------------------------------
# Перегляд гри

_PIECE_SYMBOLS = {1: "o", 2: "O", -1: "x", -2: "X"}

def _format_event(event):
    """Форматує одну подію ходу для виводу в лог."""
    player_label = "Білі(+1)" if event["player"] == 1 else "Чорні(-1)"
    fr, fc = event["from"]
    tr, tc = event["to"]
    piece_sym = _PIECE_SYMBOLS.get(event["piece"], "?")
    step_num  = event.get("step", "?")

    cap_info = ""
    if event["captured_pos"]:
        cr, cc = event["captured_pos"]
        cap_sym = _PIECE_SYMBOLS.get(event["captured_piece"], "?")
        cap_info = f"  ★ б'є {cap_sym} на ({cr},{cc})"

    king_info = " → стала дамкою!" if event["became_king"] else ""

    return f"  #{step_num:>3} [{player_label}] {piece_sym} ({fr},{fc})→({tr},{tc}){cap_info}{king_info}"


def run_watch():
    delay = float(input("Затримка між ходами (сек) [0.5]: ").strip() or 0.5)

    env = CheckersEnv(board_size=8, initial_rows=3, max_steps=400, render_mode="human", start_player=1)
    agent = QLearningAgent(epsilon=0.0)

    if os.path.exists(MODEL_PATH):
        agent.load(MODEL_PATH)
        print(f"Завантажено модель: {MODEL_PATH}")
    else:
        print("Модель не знайдено — агент грає випадково.")

    state, _ = env.reset()
    done = False
    step = 0
    all_events = []

    os.system("clear" if os.name == "posix" else "cls")
    print("─" * 42)
    print("  RL Шашки 8×8  |  Хід #0 — початок гри")
    print("─" * 42)
    env.render()

    while not done:
        current_player = int(state[-1])
        valid_actions = env.get_valid_actions(current_player)
        if not valid_actions:
            print("Немає ходів!")
            break

        if current_player == 1:
            action = agent.choose_action(state[:-1], valid_actions)
        else:
            action = int(np.random.choice(valid_actions))

        state, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1

        new_events = info.get("last_events", [])
        all_events.extend(new_events)

        os.system("clear" if os.name == "posix" else "cls")
        print("─" * 42)
        print(f"  RL Шашки 8×8  |  Хід #{step}")
        print("─" * 42)
        env.render()
        print("─" * 42)

        recent = all_events[-8:]
        if recent:
            print("  Останні ходи:")
            for ev in recent:
                print(_format_event(ev))

        print()
        time.sleep(delay)

    winner = info.get("winner", 0)
    msg = {1: "Агент ПЕРЕМІГ!", -1: "Суперник переміг.", 0: "Нічия."}
    print("=" * 42)
    print(f"  {msg[winner]}")
    print(f"  Всього ходів: {step}")
    print("=" * 42)


# ------------------------------------------------------------------
# Оцінка

def run_evaluate():
    n = int(input("Кількість ігор [200]: ").strip() or 200)

    env = CheckersEnv(board_size=8, initial_rows=3, max_steps=400, start_player=1)
    agent = QLearningAgent(epsilon=0.0)

    if os.path.exists(MODEL_PATH):
        agent.load(MODEL_PATH)
        print(f"Завантажено модель: {MODEL_PATH}\n")
    else:
        print("Модель не знайдено — агент грає випадково.\n")

    wins = losses = draws = 0

    for i in range(n):
        state, _ = env.reset()
        done = False
        info = {}

        while not done:
            current_player = int(state[-1])
            valid_actions = env.get_valid_actions(current_player)
            if not valid_actions:
                break

            if current_player == 1:
                action = agent.choose_action(state[:-1], valid_actions)
            else:
                action = int(np.random.choice(valid_actions))

            state, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        w = info.get("winner", 0)
        if w == 1:   wins += 1
        elif w == -1: losses += 1
        else:         draws += 1

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{n} ігор...")

    print(f"\nРезультати ({n} ігор):")
    print(f"  Перемоги: {wins:>4}  ({wins/n*100:.1f}%)")
    print(f"  Поразки:  {losses:>4}  ({losses/n*100:.1f}%)")
    print(f"  Нічиї:    {draws:>4}  ({draws/n*100:.1f}%)")


# ------------------------------------------------------------------
# Меню

MENU = """
╔══════════════════════════════════════╗
║  RL: Шашки 8×8 (Q-Learning)         ║
╠══════════════════════════════════════╣
║  1. Навчити агента                   ║
║  2. Навчити DQN агента               ║
║  3. Переглянути гру агента           ║
║  4. Оцінити агента                   ║
║  0. Вийти                            ║
╚══════════════════════════════════════╝
"""

def main():
    while True:
        print(MENU)
        choice = input("Вибір: ").strip()

        if choice == "1":
            run_train()
        elif choice == "2":
            run_train_dqn()
        elif choice == "3":
            run_watch()
        elif choice == "4":
            run_evaluate()
        elif choice == "0":
            print("До побачення!")
            break
        else:
            print("Невірний вибір.")

        input("\nНатисніть Enter для продовження...")


if __name__ == "__main__":
    main()
