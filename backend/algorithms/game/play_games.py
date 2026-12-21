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
    # max_turns is the DEADLINE: a truck that has not delivered by then is late, and a late delivery is a loss for us (reported as 'draw' = not delivered in time)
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


def play_many(agent_game, rival_game, a0, r0, n, slip, seed, agent_depth, rival_depth, max_turns=40):
    rng = random.Random(seed); outs, turns, slips = [], [], []
    for _ in range(n):
        o, t, s = play_one_game(agent_game, rival_game, a0, r0, agent_depth, rival_depth, slip, rng, max_turns)
        outs.append(o); turns.append(t); slips.append(s)
    return outs, turns, slips


def summarise(label, outs, turns, slips):
    n = len(outs); row = {"setting": label, "games": n}
    for k in ("win", "draw", "loss"):
        c = outs.count(k); lo, hi = wilson_ci(c, n)
        row[f"{k}_rate"] = round(c / n, 3); row[f"{k}_ci"] = [round(lo, 3), round(hi, 3)]
    row["avg_turns"] = round(sum(turns) / n, 2); row["avg_slips_replans"] = round(sum(slips) / n, 2)
    return row


def tune_weights(window, parcel, blocked, rival_game, a0, r0, slip, seed, agent_depth, rival_depth, games=10, max_turns=40, late_is_loss=False):
    grid = {"race_lead": [1.0, 3.0], "keep_away": [0.5, 1.5], "progress": [0.5, 1.5], "mobility": [0.0, 0.5]}; rows = []
    for combo in itertools.product(*grid.values()):
        w = dict(zip(grid, combo)); g = RivalGame(window, parcel, w, blocked)
        outs, turns, _ = play_many(g, rival_game, a0, r0, games, slip, seed, agent_depth, rival_depth, max_turns)
        rows.append({**w, "win_rate": outs.count("win") / games, "loss_rate": (outs.count("loss") + (outs.count("draw") if late_is_loss else 0)) / games, "avg_turns": round(sum(turns) / games, 2)})
    rows.sort(key=lambda x: (-x["win_rate"], x["avg_turns"]))
    return rows


def tune_weights_suite(window, parcel, blocked, rival_types, a0, r0, slips, seed, agent_depth, rival_depth, games=8, grid=None, combos=None, starts=None):
    """Weight tuning that separates candidates: each weight set is scored on a suite (every rival type x every slip level) with a shallow agent search,
    so the evaluation function, not the search depth, decides. Ranked by mean win rate (ties: fewer turns); per-rival win rates show where a set is weak."""
    from .rival_game import RIVAL_TYPE_WEIGHTS
    grid = grid or {"race_lead": [0.5, 1.0, 3.0], "keep_away": [0.0, 0.5, 1.5], "progress": [0.0, 0.5, 1.5], "mobility": [0.0, 0.5]}; rows = []
    rivals = {t: RivalGame(window, parcel, RIVAL_TYPE_WEIGHTS[t], blocked) for t in rival_types}
    for combo in (combos or itertools.product(*grid.values())):
        w = dict(zip(grid, combo)); g = RivalGame(window, parcel, w, blocked); per = {}; wins = n = turns = 0
        for t, rg in rivals.items():
            tw = tn = 0
            for s in slips:
                for (sa, sr) in (starts or [(a0, r0)]):          # several start positions: a weight set must work from different openings, not just the two corners
                    outs, tu, _ = play_many(g, rg, sa, sr, games, s, seed, agent_depth, rival_depth)
                    tw += outs.count("win"); tn += len(outs); turns += sum(tu)
            per[f"win_vs_{t}"] = round(tw / tn, 3); wins += tw; n += tn
        lo, hi = wilson_ci(wins, n)
        rows.append({**w, "suite_win_rate": round(wins / n, 3), "suite_ci": [round(lo, 3), round(hi, 3)], **per, "avg_turns": round(turns / n, 2), "games": n})
    rows.sort(key=lambda x: (-x["suite_win_rate"], x["avg_turns"]))
    for r in rows: r["win_rate"] = r["suite_win_rate"]; r["loss_rate"] = round(1 - r["suite_win_rate"], 3)
    return rows
