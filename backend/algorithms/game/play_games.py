"""game/play_games.py - Playing games: slip simulator, rival move, many games with Wilson 95% confidence intervals, and the weight tuning grid search."""
import itertools
import math
import random
from .alphabeta import alpha_beta
from .alphabeta import alpha_beta_best_agent_move
from .rival_game import RivalGame


def rival_choose_move(rival_game, a, r, depth):
    """The rival searches `depth` plies with Alpha-Beta using ITS OWN weights. Many moves often tie (for example when every line already ends in the same
    win), so ties are broken by the rival's own evaluation of the position right after the move - that is what makes a chaser, a blocker and an
    interceptor play differently instead of all taking the first legal move."""
    best, bk = None, (math.inf, math.inf)
    for m in rival_game.legal_moves(r):
        v = alpha_beta(rival_game, a, m, depth - 1, True, -math.inf, math.inf, {"nodes": 0})
        k = (v, rival_game.evaluate(a, m))
        if k < bk: best, bk = m, k
    return best


def play_one_game(agent_game, rival_game, a0, r0, agent_depth, rival_depth, slip, rng, max_turns=40):
    """Returns (outcome, turns, slips). Slip: the agent ends on a different neighbouring cell than planned; the next turn's search is the replan."""
    a, r, slips = a0, r0, 0
    for turn in range(1, max_turns + 1):
        move, _, _ = alpha_beta_best_agent_move(agent_game, a, r, agent_depth)
        if rng.random() < slip:
            others = [m for m in agent_game.legal_moves(a) if m != move]
            if others: move = rng.choice(others); slips += 1
        a = move
        if rival_game.is_terminal(a, r): return ("win" if rival_game.terminal_value(a, r) > 0 else "loss"), turn, slips          # the real rules are the rival's
        r = rival_choose_move(rival_game, a, r, rival_depth)
        if rival_game.is_terminal(a, r): return ("win" if rival_game.terminal_value(a, r) > 0 else "loss"), turn, slips
    return "draw", max_turns, slips


def wilson_ci(successes, total, z=1.96):
    if total == 0: return (0.0, 0.0)
    p = successes / total; den = 1 + z * z / total; centre = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def play_many(agent_game, rival_game, a0, r0, n, slip, seed, agent_depth, rival_depth):
    rng = random.Random(seed); outs, turns, slips = [], [], []
    for _ in range(n):
        o, t, s = play_one_game(agent_game, rival_game, a0, r0, agent_depth, rival_depth, slip, rng)
        outs.append(o); turns.append(t); slips.append(s)
    return outs, turns, slips


def summarise(label, outs, turns, slips):
    n = len(outs); row = {"setting": label, "games": n}
    for k in ("win", "draw", "loss"):
        c = outs.count(k); lo, hi = wilson_ci(c, n)
        row[f"{k}_rate"] = round(c / n, 3); row[f"{k}_ci"] = [round(lo, 3), round(hi, 3)]
    row["avg_turns"] = round(sum(turns) / n, 2); row["avg_slips_replans"] = round(sum(slips) / n, 2)
    return row


def tune_weights(window, parcel, blocked, rival_game, a0, r0, slip, seed, agent_depth, rival_depth, games=10):
    grid = {"race_lead": [1.0, 3.0], "keep_away": [0.5, 1.5], "progress": [0.5, 1.5], "mobility": [0.0, 0.5]}; rows = []
    for combo in itertools.product(*grid.values()):
        w = dict(zip(grid, combo)); g = RivalGame(window, parcel, w, blocked)
        outs, turns, _ = play_many(g, rival_game, a0, r0, games, slip, seed, agent_depth, rival_depth)
        rows.append({**w, "win_rate": outs.count("win") / games, "loss_rate": outs.count("loss") / games, "avg_turns": round(sum(turns) / games, 2)})
    rows.sort(key=lambda x: (-x["win_rate"], x["avg_turns"]))
    return rows
