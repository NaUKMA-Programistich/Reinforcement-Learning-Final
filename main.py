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
    alpha = float(input("Швидкість навчання alpha [0.1]: ").strip() or 0.1)
    gamma = float(input("Дисконт gamma [0.95]: ").strip() or 0.95)

    from train import train
    train(
        episodes=episodes,
        alpha=alpha,
        gamma=gamma,
        save_path=MODEL_PATH,
    )


# ------------------------------------------------------------------
# Допоміжне

_PIECE_SYMBOLS = {1: "o", 2: "O", -1: "x", -2: "X"}


def _format_event(event):
    """Форматує одну подію ходу для виводу в лог."""
    player = event["player"]
    player_label = "Гравець 1" if player == 1 else "Гравець-1"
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


def _opponent_action(env, agent, mode):
    """Вибирає дію для суперника (гравець -1)."""
    if mode == "random":
        actions = env.get_valid_actions()
        if not actions:
            return None
        return actions[np.random.randint(len(actions))]
    else:  # self — агент грає за обидві сторони
        valid = env.valid_actions_for_current_player()
        if not valid:
            return None
        action = agent.choose_action(env.obs_for_current_player(), valid)
        return env.to_env_action(action)


# ------------------------------------------------------------------
# Перегляд гри

def run_watch():
    delay = float(input("Затримка між ходами (сек) [0.5]: ").strip() or 0.5)
    opp = input("Суперник (self/random) [self]: ").strip() or "self"

    env = CheckersEnv(render_mode="human")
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
    print("  RL Шашки 6×6  |  Хід #0 — початок гри")
    print("─" * 42)
    env.render()

    while not done:
        if env.current_player == 1:
            # Хід агента (гравець 1)
            valid = env.valid_actions_for_current_player()
            if not valid:
                break
            action = agent.choose_action(env.obs_for_current_player(), valid)
            env_action = env.to_env_action(action)
        else:
            # Хід суперника
            env_action = _opponent_action(env, agent, mode=opp)
            if env_action is None:
                break

        _, _, terminated, truncated, info = env.step(env_action)
        done = terminated or truncated
        step += 1

        new_events = info.get("last_events", [])
        all_events.extend(new_events)

        os.system("clear" if os.name == "posix" else "cls")
        print("─" * 42)
        print(f"  RL Шашки 6×6  |  Хід #{step}")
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
    msg = {1: "Гравець 1 ПЕРЕМІГ!", -1: "Гравець -1 переміг.", 0: "Нічия."}
    print("=" * 42)
    print(f"  {msg[winner]}")
    print(f"  Всього ходів: {step}")
    print("=" * 42)


# ------------------------------------------------------------------
# Оцінка

def run_evaluate():
    n = int(input("Кількість ігор [200]: ").strip() or 200)
    opp = input("Суперник (self/random) [random]: ").strip() or "random"

    env = CheckersEnv()
    agent = QLearningAgent(epsilon=0.0)

    if os.path.exists(MODEL_PATH):
        agent.load(MODEL_PATH)
        print(f"Завантажено модель: {MODEL_PATH}\n")
    else:
        print("Модель не знайдено — агент грає випадково.\n")

    wins = losses = draws = 0

    for i in range(n):
        env.reset()
        done = False
        info = {}

        while not done:
            if env.current_player == 1:
                valid = env.valid_actions_for_current_player()
                if not valid:
                    break
                action = agent.choose_action(env.obs_for_current_player(), valid)
                env_action = env.to_env_action(action)
            else:
                env_action = _opponent_action(env, agent, mode=opp)
                if env_action is None:
                    break

            _, _, terminated, truncated, info = env.step(env_action)
            done = terminated or truncated

        w = info.get("winner", 0)
        if w == 1:   wins += 1
        elif w == -1: losses += 1
        else:         draws += 1

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{n} ігор...")

    print(f"\nРезультати ({n} ігор):")
    print(f"  Перемоги P1: {wins:>4}  ({wins/n*100:.1f}%)")
    print(f"  Поразки P1:  {losses:>4}  ({losses/n*100:.1f}%)")
    print(f"  Нічиї:       {draws:>4}  ({draws/n*100:.1f}%)")


# ------------------------------------------------------------------
# Меню

MENU = """
╔══════════════════════════════════════╗
║  RL: Шашки 6×6 (Q-Learning)         ║
╠══════════════════════════════════════╣
║  1. Навчити агента (self-play)       ║
║  2. Переглянути гру агента           ║
║  3. Оцінити агента                   ║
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
            run_watch()
        elif choice == "3":
            run_evaluate()
        elif choice == "0":
            print("До побачення!")
            break
        else:
            print("Невірний вибір.")

        input("\nНатисніть Enter для продовження...")


if __name__ == "__main__":
    main()
