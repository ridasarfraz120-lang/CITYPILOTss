"""tower/rival_task.py - Task 1: the rival agent. Minimax, Alpha-Beta and the evaluation function are the OEL ones
(algorithms/game); this file runs the experiments the project asks for and gives the city simulation a windowed move.
"""
import math, random, time
import numpy as np
from ..game import rival_game as RG
from ..game.alphabeta import alpha_beta, alpha_beta_best_agent_move, pruning_table
from ..game.minimax import minimax
from ..game.play_games import rival_choose_move, play_many, summarise as _summarise, tune_weights, wilson_ci


ARENA_SIZES = (7, 9, 11, 13)
DEFAULT_ARENA = 7


def arena_instance(inst, size=None):
    """The Control Tower plays on a bigger, harder board than the 7x7 OEL window: a size x size window cut out of the REAL city grid
    (houses and water become walls), agent and rival start in opposite corners, and walls are only removed if a side cannot reach the parcel."""
    size = DEFAULT_ARENA if size is None else int(size)
    if size not in ARENA_SIZES: size = DEFAULT_ARENA
    codes = np.asarray(inst["terrain_grid"]); size = min(size, *codes.shape)
    if size == inst["game_window_size"]: return inst
    from data.official import derive_game_window
    d = derive_game_window(codes, tuple(inst["start_cell"]), [tuple(x) for x in inst["delivery_stops"]], size=size)
    return {**inst, **d}


RIVAL_TYPES = tuple(RG.RIVAL_TYPE_WEIGHTS)
RULES_VERSION = 2          # 1: deadline added; 2: a late delivery counts as a rival win (the page warns when the server is older than this)
DEADLINE_SLACK = 3          # the parcel must arrive within (shortest free path + 3) turns; a late delivery counts as a loss for the vehicle ("not delivered in time")


def summarise(label, outs, turns, slips):
    """Task 1 rule: a delivery after the deadline is LOST (the rival wins by delay, which is how a blocker wins). 'late' = the part of the losses that came from the deadline."""
    late = outs.count("draw"); outs = ["loss" if o == "draw" else o for o in outs]; row = _summarise(label, outs, turns, slips)
    lo, hi = wilson_ci(late, len(outs)); row["late_rate"] = round(late / len(outs), 3); row["late_ci"] = [round(lo, 3), round(hi, 3)]; row["lost_late"] = late
    return row


def deadline_of(g, a0, slack=DEADLINE_SLACK):
    """(deadline, shortest): shortest = fewest moves from our start to the parcel with the rival ignored; deadline = shortest + slack turns."""
    from collections import deque
    seen = {tuple(a0): 0}; q = deque([tuple(a0)])
    while q:
        c = q.popleft()
        if c == g.parcel_cell: break
        for m in g.legal_moves(c):
            if m not in seen: seen[m] = seen[c] + 1; q.append(m)
    d0 = seen.get(g.parcel_cell, 2 * g.window_size); return d0 + slack, d0


def with_rival(inst, rival_type=None):
    """The instance gives one rival type; the dashboard can also try the other two (same arena, depth and slip)."""
    return {**inst, "rival_type": rival_type} if rival_type in RIVAL_TYPES else inst


def _games(inst):
    g = RG.RivalGame(inst["game_window_size"], inst["game_parcel_cell"], inst["evaluation_weights"], inst["game_blocked_cells"])
    rg = RG.RivalGame(g.window_size, g.parcel_cell, RG.RIVAL_TYPE_WEIGHTS[inst["rival_type"]], g.blocked_cells)
    return g, rg, tuple(inst["game_agent_start"]), tuple(inst["game_rival_start"])


def rival_report(inst, games=40, seed=None, max_depth=5, tune_games=6, arena=None, rival_type=None, slip=None):
    """Everything Task 1 asks for: nodes per depth, >= 30 games with 95% CIs, replanning, and the weight tuning experiment."""
    own = inst["rival_type"]; inst = with_rival(arena_instance(inst, arena), rival_type)
    g, rg, a0, r0 = _games(inst); seed = seed if seed is not None else sum(int(c) for _, c in inst["group_members"])
    t0 = time.time(); table = pruning_table(g, a0, r0, max_depth)
    slip = inst["slip_probability"] if slip is None else float(slip)          # the page can try other slip values; the instance value is the default
    outs, turns, slips = play_many(g, rg, a0, r0, games, slip, seed, 3, inst["rival_depth_limit"], max_turns=deadline_of(g, a0)[0])
    main = summarise(f"slip={slip}", outs, turns, slips)
    main["games_with_replan"] = sum(1 for s in slips if s > 0); main["replan_rate"] = round(main["games_with_replan"] / games, 3)
    main["total_replans"] = int(sum(slips)); main["replans_per_game_ci"] = _mean_ci(slips)
    by_slip = []
    for s in (0.0, slip, 0.3):
        o, t, sl = play_many(g, rg, a0, r0, games, s, seed, 3, inst["rival_depth_limit"], max_turns=deadline_of(g, a0)[0])
        row = summarise(f"slip={s}", o, t, sl); row["slip"] = s; by_slip.append(row)
    by_depth = []
    for d in (1, 2, 3, 4):
        o, t, sl = play_many(g, rg, a0, r0, games, slip, seed, d, inst["rival_depth_limit"], max_turns=deadline_of(g, a0)[0])
        row = summarise(f"our depth {d}", o, t, sl); row["agent_depth"] = d; by_depth.append(row)
    by_rival = []
    for t in RIVAL_TYPES:
        rgt = RG.RivalGame(g.window_size, g.parcel_cell, RG.RIVAL_TYPE_WEIGHTS[t], g.blocked_cells); rng = random.Random(seed); o, tu, sl, why = [], [], [], []
        for _ in range(games):
            a_, b_, c_, fr_ = play_one_traced(g, rgt, a0, r0, 3, inst["rival_depth_limit"], slip, rng, deadline_of(g, a0)[0]); o.append(a_); tu.append(b_); sl.append(c_)
            if a_ in ("loss", "draw"): why.append(_loss_reason(fr_))
        row = summarise(t, o, tu, sl); row["rival"] = t; row["lost_caught"] = why.count("caught"); row["lost_parcel"] = why.count("parcel"); row["lost_late"] = why.count("late"); by_rival.append(row)
    tuning = tune_weights(g.window_size, g.parcel_cell, g.blocked_cells, rg, a0, r0, slip, seed + 1, 3, inst["rival_depth_limit"], games=tune_games, max_turns=deadline_of(g, a0)[0], late_is_loss=True)
    return {"arena": g.window_size, "walls": len(g.blocked_cells), "rival_type": inst["rival_type"], "rival_depth": inst["rival_depth_limit"], "slip": slip, "rules_version": RULES_VERSION, "deadline": deadline_of(g, a0)[0], "shortest": deadline_of(g, a0)[1], "slack": DEADLINE_SLACK, "weights": inst["evaluation_weights"],
            "rival_weights": RG.RIVAL_TYPE_WEIGHTS[inst["rival_type"]], "pruning": table, "summary": main, "by_slip": by_slip, "by_agent_depth": by_depth, "by_rival": by_rival, "instance_rival": own,
            "tuning": tuning[:8], "tuning_best": tuning[0], "seconds": round(time.time() - t0, 2),
            "features": ["race_lead (rival distance to parcel minus ours)", "keep_away (distance to the rival)", "progress (negative distance to the parcel)", "mobility (free neighbouring cells)"]}


def _mean_ci(xs):
    n = len(xs); m = sum(xs) / n; sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, n - 1)); h = 1.96 * sd / math.sqrt(n)
    return [round(m, 3), round(m - h, 3), round(m + h, 3)]


def play_trace(inst, seed=1, slip=None, depth=3, arena=None, rival_type=None):
    """One game, move by move, for the dashboard animation."""
    inst = with_rival(arena_instance(inst, arena), rival_type)
    g, rg, a, r = _games(inst); slip = inst["slip_probability"] if slip is None else slip; rng = random.Random(seed)
    frames = [{"turn": 0, "agent": list(a), "rival": list(r), "event": "start"}]
    dl, d0 = deadline_of(g, a)
    for turn in range(1, dl + 1):
        move, values, nodes = alpha_beta_best_agent_move(g, a, r, depth); slipped = False
        if rng.random() < slip:
            others = [m for m in g.legal_moves(a) if m != move]
            if others: move = rng.choice(others); slipped = True
        a = move
        fr = {"turn": turn, "agent": list(a), "rival": list(r), "nodes": nodes, "slipped": slipped, "values": {f"{k[0]},{k[1]}": round(v, 2) for k, v in values.items()}}
        if rg.is_terminal(a, r): fr["event"] = "win" if rg.terminal_value(a, r) > 0 else "loss"; frames.append(fr); break
        r = rival_choose_move(rg, a, r, inst["rival_depth_limit"]); fr["rival"] = list(r)
        if rg.is_terminal(a, r): fr["event"] = "win" if rg.terminal_value(a, r) > 0 else "loss"
        frames.append(fr)
        if "event" in fr: break
    else:
        frames[-1]["event"] = "loss"; frames[-1]["late"] = True          # the deadline passed: the rival wins by delay
    return {"window": g.window_size, "parcel": list(g.parcel_cell), "blocked": [list(b) for b in g.blocked_cells], "frames": frames,
            "origin": list(inst.get("game_window_origin", (0, 0))), "rival_type": inst["rival_type"], "deadline": dl, "shortest": d0}


def _loss_reason(frames):
    f = frames[-1]
    if f.get("late"): return "late"
    return "caught" if f["agent"] == f["rival"] else "parcel"


def play_one_traced(g, rg, a, r, agent_depth, rival_depth, slip, rng, max_turns=40):
    """Same rules and same random numbers as play_games.play_one_game, but it also returns every move so the page can show the game."""
    frames = [{"turn": 0, "agent": list(a), "rival": list(r), "event": "start"}]; slips = 0
    for turn in range(1, max_turns + 1):
        move, values, nodes = alpha_beta_best_agent_move(g, a, r, agent_depth); slipped = False
        if rng.random() < slip:
            others = [m for m in g.legal_moves(a) if m != move]
            if others: move = rng.choice(others); slipped = True; slips += 1
        a = move
        fr = {"turn": turn, "agent": list(a), "rival": list(r), "nodes": nodes, "slipped": slipped, "values": {f"{k[0]},{k[1]}": round(v, 2) for k, v in values.items()}}
        if rg.is_terminal(a, r):
            fr["event"] = "win" if rg.terminal_value(a, r) > 0 else "loss"; frames.append(fr); return fr["event"], turn, slips, frames
        r = rival_choose_move(rg, a, r, rival_depth); fr["rival"] = list(r)
        if rg.is_terminal(a, r): fr["event"] = "win" if rg.terminal_value(a, r) > 0 else "loss"
        frames.append(fr)
        if "event" in fr: return fr["event"], turn, slips, frames
    frames[-1]["event"] = "loss"; frames[-1]["late"] = True; return "draw", max_turns, slips, frames      # "draw" is turned into a loss with reason "late" by summarise() and _loss_reason()


def _row(label, outs, turns, slips):
    r = summarise(label, outs, turns, slips); r["games_with_replan"] = sum(1 for x in slips if x > 0); r["replan_rate"] = round(r["games_with_replan"] / len(outs), 3)
    r["replans_per_game_ci"] = _mean_ci(slips); return r


def stream_games(inst, games=40, arena=None, rival_type=None, seed=None, slip=None):
    """Plays the games one after the other and yields an event after each one (the page draws it and updates its tables), then fills the comparison tables game by game."""
    inst = with_rival(arena_instance(inst, arena), rival_type); g, rg, a0, r0 = _games(inst)
    seed = seed if seed is not None else sum(int(c) for _, c in inst["group_members"]); slip = inst["slip_probability"] if slip is None else float(slip); rd = inst["rival_depth_limit"]
    dl_, d0_ = deadline_of(g, a0)
    yield {"event": "start", "rival_type": inst["rival_type"], "window": g.window_size, "parcel": list(g.parcel_cell), "blocked": [list(b) for b in g.blocked_cells], "games": games, "slip": slip, "rival_depth": rd, "deadline": dl_, "shortest": d0_}
    dl, d0 = deadline_of(g, a0); rng = random.Random(seed); outs, turns, sl = [], [], []
    for i in range(games):
        o, t, s_, frames = play_one_traced(g, rg, a0, r0, 3, rd, slip, rng, dl)
        outs.append(o); turns.append(t); sl.append(s_)
        yield {"event": "game", "i": i, "outcome": "loss" if o == "draw" else o, "reason": _loss_reason(frames) if o in ("loss", "draw") else None, "turns": t, "slips": s_, "frames": frames, "summary": _row(f"slip={slip}", outs, turns, sl)}

    def table(phase, settings):
        for key, kw in settings:
            rng = random.Random(seed); outs, turns, sl, why = [], [], [], []
            for i in range(games):
                o, t, s_, fr = play_one_traced(g, kw.get("rg", rg), a0, r0, kw.get("depth", 3), rd, kw.get("slip", slip), rng, dl)
                outs.append(o); turns.append(t); sl.append(s_)
                if o in ("loss", "draw"): why.append(_loss_reason(fr))
                row = summarise(str(key), outs, turns, sl); row["key"] = key; row["lost_caught"] = why.count("caught"); row["lost_parcel"] = why.count("parcel")
                yield {"event": "row", "phase": phase, "key": key, "i": i + 1, "n": games, "row": row}
    yield from table("slip", [(x, {"slip": x}) for x in (0.0, slip, 0.3)])
    yield from table("depth", [(d, {"depth": d}) for d in (1, 2, 3, 4)])
    yield from table("rival", [(t, {"rg": RG.RivalGame(g.window_size, g.parcel_cell, RG.RIVAL_TYPE_WEIGHTS[t], g.blocked_cells)}) for t in RIVAL_TYPES])
    yield {"event": "done", "games": games}


# ---------- windowed adversarial move used by the city simulation ----------
WINDOW = 7


def window_origin(cell, rows, cols):
    return (min(max(cell[0] - WINDOW // 2, 0), rows - WINDOW), min(max(cell[1] - WINDOW // 2, 0), cols - WINDOW))


def local_game(inst, planner, vehicle, target, rival_type, weights=None):
    rows, cols = planner.rows, planner.cols; o = window_origin(vehicle, rows, cols)
    blocked = [(r - o[0], c - o[1]) for r in range(o[0], o[0] + WINDOW) for c in range(o[1], o[1] + WINDOW) if planner.grid[r, c] == math.inf]
    tl = (min(max(target[0] - o[0], 0), WINDOW - 1), min(max(target[1] - o[1], 0), WINDOW - 1))
    blocked = [b for b in blocked if b != tl]
    g = RG.RivalGame(WINDOW, tl, weights or inst["evaluation_weights"], blocked)
    rg = RG.RivalGame(WINDOW, tl, RG.RIVAL_TYPE_WEIGHTS[rival_type], blocked)
    return g, rg, o


def vehicle_move(inst, planner, vehicle, rival, target, rival_type, depth=3):
    """Our next cell chosen by Alpha-Beta against the rival inside a 7x7 window. Returns (cell, nodes)."""
    g, rg, o = local_game(inst, planner, vehicle, target, rival_type)
    a = (vehicle[0] - o[0], vehicle[1] - o[1]); r = (rival[0] - o[0], rival[1] - o[1])
    if not (0 <= r[0] < WINDOW and 0 <= r[1] < WINDOW): return None, 0
    move, _, nodes = alpha_beta_best_agent_move(g, a, r, depth)
    return (move[0] + o[0], move[1] + o[1]), nodes


def rival_move(inst, planner, vehicle, rival, target, rival_type, depth, rng):
    """Rival policy: greedy walk towards its goal; inside the window it searches with Alpha-Beta like in Task 1."""
    if abs(rival[0] - vehicle[0]) + abs(rival[1] - vehicle[1]) <= 4:
        g, rg, o = local_game(inst, planner, vehicle, target, rival_type)
        a = (vehicle[0] - o[0], vehicle[1] - o[1]); r = (rival[0] - o[0], rival[1] - o[1])
        if 0 <= r[0] < WINDOW and 0 <= r[1] < WINDOW:
            m = rival_choose_move(rg, a, r, depth)
            if m is not None: return (m[0] + o[0], m[1] + o[1]), True
    goal = {"chaser": vehicle, "interceptor": target, "blocker": ((vehicle[0] + target[0]) // 2, (vehicle[1] + target[1]) // 2)}[rival_type]
    best, bd = rival, 10 ** 9
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        n = (rival[0] + dr, rival[1] + dc)
        if 0 <= n[0] < planner.rows and 0 <= n[1] < planner.cols and planner.grid[n] != math.inf:
            d = abs(n[0] - goal[0]) + abs(n[1] - goal[1]) + rng.random() * 0.1
            if d < bd: best, bd = n, d
    return best, False
