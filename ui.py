"""
Pygame UI для перегляду гри RL-агента в шашки 8×8.

Запуск:
    python ui.py

Управління:
    ПРОБІЛ     — пауза / продовжити
    R          — нова гра
    + / -      — прискорити / сповільнити
    ESC / Q    — вийти
"""

import os
import sys
import numpy as np
import pygame
import pygame._freetype

from checkers_env import CheckersEnv
from agent import QLearningAgent
from dqn_agent import DQNAgent


class _FTFont:
    """Adapts pygame._freetype.Font to pygame.font.Font render() API."""
    def __init__(self, ft_font: "pygame._freetype.Font") -> None:
        self._f = ft_font

    def render(self, text: str, antialias: bool, color, background=None):
        surf, _ = self._f.render(text, color, background)
        return surf

# MODEL_PATH = "q_table.pkl"
MODEL_PATH = r"D:\NAUKMA\year2\trim2\RL\project\Reinforcement-Learning-Final\experiments\20260405_214514\dqn_model_best.pt"
GAME_MODE = "human_vs_model"  # "model_vs_random" or "human_vs_model"
HUMAN_PLAYER = -1               # -1=black, 1=white in human_vs_model mode

# ── Розміри ──────────────────────────────────────────────────────────────────
CELL      = 70
BOARD_SIZE = 8
BOARD_W   = BOARD_SIZE * CELL   # 560
BOARD_H   = BOARD_SIZE * CELL   # 560
PANEL_W = 300
WIN_W   = BOARD_W + PANEL_W  # 860
WIN_H   = BOARD_H            # 560
FPS     = 60

# ── Кольори ───────────────────────────────────────────────────────────────────
C_LIGHT_SQ  = (240, 217, 181)
C_DARK_SQ   = (181, 136,  99)
C_BG        = ( 30,  30,  40)
C_PANEL_BG  = ( 38,  38,  52)
C_DIVIDER   = ( 70,  70,  90)

C_AGENT     = ( 90, 170, 255)   # блакитний — агент
C_AGENT_K   = ( 40, 110, 200)   # дамка агента
C_OPP       = (215,  70,  70)   # червоний — суперник
C_OPP_K     = (145,  25,  25)   # дамка суперника
C_OUTLINE   = (255, 255, 255)
C_KING_DOT  = (255, 215,  40)
C_SHADOW    = ( 20,  20,  30)

C_WHITE  = (255, 255, 255)
C_GRAY   = (165, 165, 180)
C_MUTED  = ( 95,  95, 115)
C_GREEN  = ( 75, 205, 125)
C_RED    = (215,  75,  75)
C_YELLOW = (255, 210,  50)

PIECE_SYMS = {1: "o", 2: "O", -1: "x", -2: "X"}


# ── Малювання дошки ───────────────────────────────────────────────────────────

def draw_board(surface: pygame.Surface) -> None:
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            color = C_LIGHT_SQ if (r + c) % 2 == 0 else C_DARK_SQ
            pygame.draw.rect(surface, color, (c * CELL, r * CELL, CELL, CELL))


def draw_highlight(surface: pygame.Surface, last_from, last_to) -> None:
    """Підсвічує клітинки останнього ходу агента."""
    for pos, alpha in ((last_from, 55), (last_to, 100)):
        if pos:
            r, c = pos
            overlay = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
            overlay.fill((255, 230, 0, alpha))
            surface.blit(overlay, (c * CELL, r * CELL))


def draw_selected_from(surface: pygame.Surface, selected_from) -> None:
    if not selected_from:
        return
    r, c = selected_from
    overlay = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
    overlay.fill((80, 170, 255, 95))
    surface.blit(overlay, (c * CELL, r * CELL))


def draw_pieces(surface: pygame.Surface, board: np.ndarray) -> None:
    radius = CELL // 2 - 10
    rows, cols = board.shape
    for row in range(rows):
        for col in range(cols):
            piece = int(board[row][col])
            if piece == 0:
                continue
            cx = col * CELL + CELL // 2
            cy = row * CELL + CELL // 2
            is_king = abs(piece) == 2
            fill = (C_AGENT_K if is_king else C_AGENT) if piece > 0 else (C_OPP_K if is_king else C_OPP)

            pygame.draw.circle(surface, C_SHADOW, (cx + 3, cy + 4), radius)
            pygame.draw.circle(surface, fill,     (cx, cy),          radius)
            pygame.draw.circle(surface, C_OUTLINE,(cx, cy),          radius, 2)
            if is_king:
                pygame.draw.circle(surface, C_KING_DOT, (cx, cy), radius // 3)


# ── Права панель ──────────────────────────────────────────────────────────────

def draw_panel(
    surface:      pygame.Surface,
    font_big:     _FTFont,
    font_med:     _FTFont,
    font_sm:      _FTFont,
    agent_count:  int,
    opp_count:    int,
    step:         int,
    paused:       bool,
    speed_ms:     int,
    winner,
    game_mode:    str,
    move_log:     list,
) -> None:
    px = BOARD_W
    pygame.draw.rect(surface, C_PANEL_BG, (px, 0, PANEL_W, WIN_H))
    pygame.draw.line(surface, C_DIVIDER, (px, 0), (px, WIN_H), 2)

    def divider(y):
        pygame.draw.line(surface, C_DIVIDER, (px + 10, y), (px + PANEL_W - 10, y))

    def blit_center(txt_surface, y):
        surface.blit(txt_surface, (px + (PANEL_W - txt_surface.get_width()) // 2, y))

    y = 14

    # Заголовок
    title = font_big.render("RL Шашки 8×8", True, C_WHITE)
    blit_center(title, y)
    y += title.get_height() + 8
    divider(y);  y += 12

    # Лічильники фігур
    for label, count, color in (
        ("Агент  (o/O):", agent_count, C_AGENT),
        ("Суперник (x/X):", opp_count,  C_OPP),
    ):
        lbl = font_med.render(label, True, C_GRAY)
        cnt = font_big.render(str(count), True, color)
        surface.blit(lbl, (px + 12, y))
        surface.blit(cnt, (px + PANEL_W - cnt.get_width() - 14, y))
        y += lbl.get_height() + 5

    y += 4;  divider(y);  y += 10

    # Хід
    surface.blit(font_med.render(f"Хід: {step}", True, C_GRAY), (px + 12, y))
    y += 22

    # Статус
    if winner is not None:
        msg, col = {
            1:  ("АГЕНТ ПЕРЕМІГ!",    C_GREEN),
            -1: ("Суперник переміг.", C_RED),
            0:  ("НІЧИЯ",             C_YELLOW),
        }[winner]
        st = font_med.render(msg, True, col)
        blit_center(st, y)
    else:
        st_text = "⏸  ПАУЗА" if paused else "▶  Грає..."
        st_col  = C_YELLOW  if paused else C_GREEN
        st = font_med.render(st_text, True, st_col)
        blit_center(st, y)
    y += 26

    # Швидкість
    spd = font_sm.render(f"Затримка: {speed_ms} мс  (+ / − щоб змінити)", True, C_MUTED)
    surface.blit(spd, (px + 12, y))
    y += spd.get_height() + 6

    mode_text = "Режим: Модель vs Рандом" if game_mode == "model_vs_random" else "Режим: Ти vs Модель"
    mode_surf = font_sm.render(mode_text, True, C_MUTED)
    surface.blit(mode_surf, (px + 12, y))
    y += mode_surf.get_height() + 6

    divider(y);  y += 10

    # Журнал ходів
    surface.blit(font_med.render("Останні ходи:", True, C_GRAY), (px + 12, y))
    y += 22

    for ev in move_log[-11:]:
        fr, fc = ev["from"]
        tr, tc = ev["to"]
        sym    = PIECE_SYMS.get(ev["piece"], "?")
        cap    = " ★" if ev["captured_pos"] else ""
        king   = " ♛" if ev["became_king"]  else ""
        pl     = "Бі" if ev["player"] == 1 else "Чо"
        line   = f"#{ev.get('step','?'):>3} {pl} {sym}({fr},{fc})→({tr},{tc}){cap}{king}"
        col    = C_AGENT if ev["player"] == 1 else C_OPP
        lt     = font_sm.render(line, True, col)
        surface.blit(lt, (px + 12, y))
        y += lt.get_height() + 1
        if y > WIN_H - 75:
            break

    # Підказки клавіш (знизу)
    hints = ["ПРОБІЛ — пауза/старт", "R — нова гра", "H — Ти vs Модель", "G — Модель vs Рандом", "ESC — вийти"]
    cy = WIN_H - len(hints) * 17 - 8
    divider(cy - 6)
    for h in hints:
        ht = font_sm.render(h, True, C_MUTED)
        surface.blit(ht, (px + 12, cy))
        cy += 17


# ── Головний цикл ─────────────────────────────────────────────────────────────

def main() -> None:
    pygame.init()
    pygame.display.set_caption("RL Шашки 8×8")
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    clock  = pygame.time.Clock()

    # Шрифти — використовуємо pygame._freetype безпосередньо (обхід circular import у Python 3.14)
    def make_font(size, bold=False):
        pygame._freetype.init()
        f = pygame._freetype.Font(None, size)
        if bold:
            f.strong = True
        return _FTFont(f)

    font_big = make_font(22, bold=True)
    font_med = make_font(17)
    font_sm  = make_font(14)

    # Завантаження агента: .pt/.pth -> DQN, .pkl -> Q-learning
    model_ext = os.path.splitext(MODEL_PATH)[1].lower()
    agent = None
    agent_kind = "none"

    if os.path.exists(MODEL_PATH):
        try:
            if model_ext in {".pt", ".pth"}:
                agent = DQNAgent(board_size=BOARD_SIZE)
                agent.load(MODEL_PATH)
                agent.epsilon = 0.0
                agent_kind = "dqn"
            elif model_ext == ".pkl":
                agent = QLearningAgent(epsilon=0.0)
                agent.load(MODEL_PATH)
                agent_kind = "qtable"
            else:
                print(f"Непідтримуваний формат моделі: {model_ext}")

            if agent is not None:
                print(f"Модель завантажено: {MODEL_PATH} ({agent_kind})")
        except Exception as exc:
            print(f"Не вдалося завантажити модель: {exc}")
            agent = None
    else:
        print("Модель не знайдена — агент грає випадково.")

    def new_game():
        e = CheckersEnv(board_size=8, initial_rows=3, max_steps=400, start_player=1)
        s, _ = e.reset()
        return e, s, False, None, [], None, None

    def action_to_move(action: int):
        board_area = BOARD_SIZE * BOARD_SIZE
        from_pos, to_pos = divmod(action, board_area)
        return (
            from_pos // BOARD_SIZE,
            from_pos % BOARD_SIZE,
            to_pos // BOARD_SIZE,
            to_pos % BOARD_SIZE,
        )

    def choose_model_action(curr_state, valid_actions):
        if agent is None:
            return int(np.random.choice(valid_actions))
        if agent_kind == "dqn":
            state_t = agent.obs_to_tensor(curr_state)
            return agent.choose_action(state_t, valid_actions)
        return agent.choose_action(curr_state[:-1], valid_actions)

    env, state, done, winner, move_log, last_from, last_to = new_game()
    game_mode = GAME_MODE
    selected_from = None
    pending_human_action = None

    paused         = False
    speed_ms       = 600
    last_step_time = pygame.time.get_ticks()

    running = True
    while running:
        clock.tick(FPS)
        now = pygame.time.get_ticks()

        # ── Обробка подій ──
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False

                elif event.key == pygame.K_SPACE:
                    if done:
                        env, state, done, winner, move_log, last_from, last_to = new_game()
                    else:
                        paused = not paused
                    last_step_time = now

                elif event.key == pygame.K_r:
                    env, state, done, winner, move_log, last_from, last_to = new_game()
                    paused = False
                    selected_from = None
                    pending_human_action = None
                    last_step_time = now

                elif event.key == pygame.K_h:
                    game_mode = "human_vs_model"
                    env, state, done, winner, move_log, last_from, last_to = new_game()
                    paused = False
                    selected_from = None
                    pending_human_action = None
                    last_step_time = now

                elif event.key == pygame.K_g:
                    game_mode = "model_vs_random"
                    env, state, done, winner, move_log, last_from, last_to = new_game()
                    paused = False
                    selected_from = None
                    pending_human_action = None
                    last_step_time = now

                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    speed_ms = max(100, speed_ms - 100)

                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed_ms = min(2000, speed_ms + 100)

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if game_mode == "human_vs_model" and not done and not paused:
                    current_player = int(state[-1])
                    if current_player == HUMAN_PLAYER:
                        mx, my = event.pos
                        if 0 <= mx < BOARD_W and 0 <= my < BOARD_H:
                            col = mx // CELL
                            row = my // CELL
                            clicked = (row, col)

                            valid_actions = env.get_valid_actions(current_player)
                            valid_moves = [action_to_move(a) for a in valid_actions]
                            start_cells = {(fr, fc) for fr, fc, _, _ in valid_moves}

                            if selected_from is None:
                                if clicked in start_cells:
                                    selected_from = clicked
                            else:
                                candidates = [
                                    a for a in valid_actions
                                    if action_to_move(a) == (selected_from[0], selected_from[1], clicked[0], clicked[1])
                                ]
                                if candidates:
                                    pending_human_action = int(candidates[0])
                                    selected_from = None
                                elif clicked in start_cells:
                                    selected_from = clicked
                                else:
                                    selected_from = None

        # ── Крок гри ──
        if not paused and not done and (now - last_step_time >= speed_ms):
            current_player = int(state[-1])
            valid_actions = env.get_valid_actions(current_player)
            if not valid_actions:
                done, winner = True, 0
            else:
                action = None

                if game_mode == "model_vs_random":
                    if current_player == 1:
                        action = choose_model_action(state, valid_actions)
                    else:
                        action = int(np.random.choice(valid_actions))
                else:
                    if current_player == HUMAN_PLAYER:
                        if pending_human_action in valid_actions:
                            action = int(pending_human_action)
                            pending_human_action = None
                        else:
                            pending_human_action = None
                    else:
                        action = choose_model_action(state, valid_actions)

                if action is not None:
                    state, _, terminated, truncated, info = env.step(action)
                    done = terminated or truncated

                    new_evs = info.get("last_events", [])
                    move_log.extend(new_evs)

                    if new_evs and new_evs[-1]["player"] == 1:
                        last_from = new_evs[-1]["from"]
                        last_to   = new_evs[-1]["to"]

                    if done:
                        winner = info.get("winner", 0)

            last_step_time = now

        # ── Рендеринг ──
        screen.fill(C_BG)
        draw_board(screen)
        draw_highlight(screen, last_from, last_to)
        draw_selected_from(screen, selected_from)
        draw_pieces(screen, env.board)

        agent_count = int(np.sum(env.board > 0))
        opp_count   = int(np.sum(env.board < 0))

        draw_panel(
            screen, font_big, font_med, font_sm,
            agent_count, opp_count, env.steps,
            paused, speed_ms, winner, game_mode, move_log,
        )

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
