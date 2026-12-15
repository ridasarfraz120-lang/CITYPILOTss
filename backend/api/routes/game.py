"""api/routes/game.py - The rival game: minimax / alpha-beta, play, sweeps, weight tuning.
"""
import random, time
from fastapi import APIRouter
from data import loader as D
from algorithms import game as G
from ..schemas import GameReq, PlayReq, SweepReq, TuneReq
from ..core import current, to_py

router = APIRouter()


@router.post("/api/game")
def game(req: GameReq):
    inst = current(); g = G.RivalGame(inst["game_window_size"], inst["game_parcel_cell"], req.weights or inst["evaluation_weights"], inst["game_blocked_cells"])
    a0, r0 = tuple(inst["game_agent_start"]), tuple(inst["game_rival_start"]); table = G.pruning_table(g, a0, r0, max(3, req.depth))
    rg = G.RivalGame(g.window_size, g.parcel_cell, G.RIVAL_TYPE_WEIGHTS[inst["rival_type"]], g.blocked_cells); slip = inst["slip_probability"] if req.slip is None else req.slip
    t = time.time(); o, turns, slips = G.play_many(g, rg, a0, r0, max(1, min(60, req.games)), slip, D.seed_from_ids(inst), 3, inst["rival_depth_limit"])
    return to_py({"pruning": table, "summary": G.summarise(f"slip={slip}", o, turns, slips), "seconds": round(time.time() - t, 2), "stamp": D.stamp(inst)})


@router.post("/api/game/play")
def game_play(req: PlayReq):
    """One game, recorded turn by turn for the rival-game visualiser (positions, slips, node counts, evaluation features)."""
    inst = current(); w = req.weights or inst["evaluation_weights"]; g = G.RivalGame(inst["game_window_size"], inst["game_parcel_cell"], w, inst["game_blocked_cells"])
    rg = G.RivalGame(g.window_size, g.parcel_cell, G.RIVAL_TYPE_WEIGHTS[inst["rival_type"]], g.blocked_cells)
    rdepth = req.rival_depth or inst["rival_depth_limit"]; a, r = tuple(inst["game_agent_start"]), tuple(inst["game_rival_start"]); rng = random.Random(req.seed); frames = []; outcome = "draw"

    def feats(a_, r_):
        da, dr_, dar = G.manhattan(a_, g.parcel_cell), G.manhattan(r_, g.parcel_cell), G.manhattan(a_, r_)
        f = {"race_lead": dr_ - da, "keep_away": dar, "progress": -da, "mobility": len(g.legal_moves(a_))}
        return {k: {"raw": v, "weighted": round(w[k] * v, 2)} for k, v in f.items()}
    for turn in range(1, req.max_turns + 1):
        mm = G.minimax_best_agent_move(g, a, r, req.agent_depth); ab = G.alpha_beta_best_agent_move(g, a, r, req.agent_depth)
        planned = ab[0] if req.use_alphabeta else mm[0]; actual, slipped = planned, False
        if rng.random() < req.slip:
            others = [m for m in g.legal_moves(a) if m != planned]
            if others: actual, slipped = rng.choice(others), True
        fr = {"turn": turn, "a_from": a, "planned": planned, "a_to": actual, "slipped": slipped, "mm_nodes": mm[2], "ab_nodes": ab[2], "values": {f"{m[0]},{m[1]}": v for m, v in ab[1].items()},
              "features": feats(a, r), "r_from": r}
        a = actual
        if rg.is_terminal(a, r):
            fr["r_to"] = r; frames.append(fr); outcome = "win" if rg.terminal_value(a, r) > 0 else "loss"; break
        r = G.rival_choose_move(rg, a, r, rdepth); fr["r_to"] = r; frames.append(fr)
        if rg.is_terminal(a, r): outcome = "win" if rg.terminal_value(a, r) > 0 else "loss"; break
    return to_py({"frames": frames, "outcome": outcome, "window": g.window_size, "parcel": g.parcel_cell, "blocked": inst["game_blocked_cells"], "rival_type": inst["rival_type"],
                  "weights": w, "stamp": D.stamp(inst)})


@router.post("/api/game/sweep")
def game_sweep(req: SweepReq):
    inst = current(); g = G.RivalGame(inst["game_window_size"], inst["game_parcel_cell"], req.weights or inst["evaluation_weights"], inst["game_blocked_cells"])
    rg = G.RivalGame(g.window_size, g.parcel_cell, G.RIVAL_TYPE_WEIGHTS[inst["rival_type"]], g.blocked_cells); a0, r0 = tuple(inst["game_agent_start"]), tuple(inst["game_rival_start"]); rows = []
    for s in req.slips:
        o, t, sl = G.play_many(g, rg, a0, r0, max(1, min(60, req.games)), s, D.seed_from_ids(inst) + 9, req.agent_depth, inst["rival_depth_limit"]); row = G.summarise(str(s), o, t, sl); row["slip"] = s; rows.append(row)
    return to_py({"rows": rows, "stamp": D.stamp(inst)})


@router.post("/api/game/tune")
def game_tune(req: TuneReq):
    inst = current(); g = G.RivalGame(inst["game_window_size"], inst["game_parcel_cell"], inst["evaluation_weights"], inst["game_blocked_cells"])
    rg = G.RivalGame(g.window_size, g.parcel_cell, G.RIVAL_TYPE_WEIGHTS[inst["rival_type"]], g.blocked_cells); a0, r0 = tuple(inst["game_agent_start"]), tuple(inst["game_rival_start"])
    rows = G.tune_weights(g.window_size, g.parcel_cell, g.blocked_cells, rg, a0, r0, req.slip, D.seed_from_ids(inst) + 1, 3, inst["rival_depth_limit"], games=max(2, min(16, req.games)))
    return to_py({"top": rows[:6], "stamp": D.stamp(inst)})
