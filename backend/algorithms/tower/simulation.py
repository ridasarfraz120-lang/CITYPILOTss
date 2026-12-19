"""tower/simulation.py - Task 4: the daily control loop and the C0 / C1 / C2 comparison.

One simulated day: schedule (CSP) -> route every run (planner, optionally risk-aware) -> drive with slips and a rival
-> when a disruption event fires, schedule the rest of the day again.
"""
import math, random, time, zlib
import numpy as np
from .csp import FleetCSP, make_parcels, solve, slot_length
from .planner_api import Planner, Planner_from
from .risk import sample_zone_state, true_p_delay, risk_multiplier, DELAY_EXTRA
from .rival_task import vehicle_move, rival_move
from .settings import zone_grid, EVENTS

INTERCEPT_PENALTY = 15.0
CONFIGS = {"C0": "OEL planner only", "C1": "C0 + CSP scheduling", "C2": "C1 + risk-aware costs"}


def rush_slots(S):
    a, b = round(0.25 * S), round(0.7 * S)
    return {a, min(S - 1, a + 1), b, min(S - 1, b + 1)}


class RunStopped(Exception):
    """Raised inside a live run when the page closes the stream."""


class World:
    """What really happens on a day: weather, rush hour, zone conditions per slot, events. Same seed = same world for every configuration."""
    def __init__(self, inst, settings, seed, events=True):
        self.S = settings["time_slots"]; rng = random.Random(f"{seed}|world"); self.rng = rng; self.delay_extra = float(settings["risk_factor"])   # a delayed stretch takes (1 + lambda) times as long
        self.base_weather = int(rng.random() < 0.3); self.rush = [1 if s in rush_slots(self.S) else 0 for s in range(self.S)]
        self.events = []
        if events:
            for name in settings["disruption_events"]:
                if rng.random() < 0.65:
                    self.events.append({"event": name, "slot": rng.randint(2, max(2, self.S - 3)), "vehicle": rng.randrange(settings["fleet_size"]), "extra": rng.randint(3, 5), "zone": rng.choice([1, 3, 4, 5, 7])})
        self.events.sort(key=lambda e: e["slot"])
        storm = [e["slot"] for e in self.events if e["event"] == "storm"]; self.storm_slot = storm[0] if storm else None
        # crc32, not hash(): hash() of a string changes from one run to the next
        nrng = np.random.default_rng(zlib.crc32(f"{seed}|zones".encode())); k = sample_zone_state(nrng, self.base_weather, 0)
        self.zones = []; self.delayed = {}
        for s in range(self.S):
            w = self.weather_at(s); st = sample_zone_state(nrng, w, self.rush[s])
            for z in range(9): st[z]["k1"], st[z]["k2"] = k[z]["k1"], k[z]["k2"]
            self.zones.append(st)
            for z in range(9): self.delayed[(s, z)] = rng.random() < float(true_p_delay(w, st[z]["c"], st[z]["k1"], st[z]["k2"]))

    def weather_at(self, s):
        return 1 if (self.storm_slot is not None and s >= self.storm_slot) else self.base_weather


def closure_cells(inst, planner, zone, parcels, depot):
    rows, cols = planner.rows, planner.cols; zr, zc = divmod(zone, 3); cr, cc = int((zr + .5) * rows / 3), int((zc + .5) * cols / 3)
    keep = {depot} | {tuple(p["cell"]) for p in parcels}; cells = []
    for dc in range(-5, 6):
        c = (cr, min(cols - 1, max(0, cc + dc)))
        if planner.grid[c] != math.inf and c not in keep: cells.append(c)
    while cells:
        test = planner.with_closed(cells)
        if all(test.cost(depot, tuple(p["cell"])) < math.inf for p in parcels): return cells
        cells = cells[:-2]
    return []


def naive_assign(parcels, vehicles, alive, from_slot, S):
    """C0 dispatch: round-robin over the vehicles still running, parcel goes to the slot its window opens."""
    out, k = {}, 0; live = [i for i in range(len(vehicles)) if alive[i]]
    for p in sorted(parcels, key=lambda p: (p["open"], p["id"])):
        out[p["id"]] = (live[k % len(live)], max(p["open"], from_slot)); k += 1
    return out


def csp_assign(parcels, settings, planner, L, assign, done, from_slot, unavail, bays, seed, slot_risk=None):
    S = settings["time_slots"]; copies = []
    for p in parcels:
        q = dict(p)
        if p["id"] not in done and q["close"] < from_slot: q["open"] = from_slot; q["close"] = min(S - 1, from_slot + 1)
        copies.append(q)
    fixed_ids = {p["id"]: assign[p["id"]] for p in copies if p["id"] in done and p["id"] in assign}
    csp = FleetCSP(copies, settings, planner, L, fixed={i: fixed_ids[p["id"]] for i, p in enumerate(copies) if p["id"] in fixed_ids}, from_slot=from_slot, unavailable=unavail, bays=bays, slot_risk=slot_risk)
    stranded = [p["id"] for i, p in enumerate(copies) if not csp.domains[i] and p["id"] not in fixed_ids]
    if stranded:                                       # nobody can carry these any more: leave them out of the search and report them
        copies = [p for p in copies if p["id"] not in stranded]
        csp = FleetCSP(copies, settings, planner, L, fixed={i: fixed_ids[p["id"]] for i, p in enumerate(copies) if p["id"] in fixed_ids}, from_slot=from_slot, unavailable=unavail, bays=bays, slot_risk=slot_risk)
    r = solve(csp, "backtracking", seed=seed)
    out = {p["id"]: tuple(r["assignment"][i]) for i, p in enumerate(copies) if i in r["assignment"]}
    for p in parcels:                                  # anything the solver could not place keeps its old slot or goes to the first vehicle
        out.setdefault(p["id"], assign.get(p["id"], (0, max(p["open"], from_slot))))
    return out, {"method": r["method"], "success": r["success"] and not stranded, "assignments_tried": r["assignments_tried"], "seconds": r["seconds"], "stranded": stranded}


def _slot_risk(model, world, settings, known_from=0):
    """Expected P(delay) per slot from the network, using only what is known when scheduling: weather (rain only once the storm has started) and rush hour."""
    from .risk import W_STATES, R_STATES
    out = []
    for s in range(settings["time_slots"]):
        w = world.weather_at(s) if (world.storm_slot is None or s <= known_from or known_from > 0) else world.base_weather
        out.append(model.p_delay({"Weather": W_STATES[w], "Rush": R_STATES[world.rush[s]]}))
    return out


def run_day(inst, settings, model, seed, config="C2", events=True, record=False, L=None, base_planner=None, rival_on=True, n_parcels=None, on_slot=None):
    t_start = time.perf_counter()
    base = base_planner or Planner(inst); L = L or slot_length(inst, base); S = settings["time_slots"]; V = settings["vehicles"]
    depot = tuple(inst["start_cell"]); world = World(inst, settings, seed, events); zg = zone_grid(base.rows, base.cols)
    parcels = make_parcels(inst, settings, base, n_parcels or settings["parcels_per_day"], seed)
    lam = settings.get("plan_lambda", settings["risk_factor"]); slip = settings["slip_probability"]; rival_type, rdepth = settings["rival_type"], settings["rival_depth"]
    alive = [True] * len(V); unavail = {}; bays = {s: settings["charging_bays"] for s in range(S)}; closed = []
    done, results, event_log, runs_trace = set(), {}, [], []
    stats = {"cost": 0.0, "interceptions": 0, "slips": 0, "replans": 0, "ab_nodes": 0, "waiting": 0.0}
    clock = [0.0] * len(V)
    if config == "C0": assign = naive_assign(parcels, V, alive, 0, S); csp_info = None
    else:
        assign, csp_info = csp_assign(parcels, settings, base, L, {}, set(), 0, unavail, bays, seed, None)
    sched0 = {pid: list(v) for pid, v in assign.items()}
    prng = random.Random(f"{seed}|exec")
    pending_events = list(world.events)
    if on_slot and on_slot({"event": "scheduled", "config": config, "slots": S, "parcels": len(parcels), "L": L, "parcel_list": parcels, "weather": "rain" if world.base_weather else "clear", "csp": csp_info, "planned_events": [{"event": e["event"], "slot": e["slot"]} for e in world.events]}): raise RunStopped()

    for s in range(S):
        n_ev0, n_tr0 = len(event_log), len(runs_trace)
        # ---- disruption events that fire at the start of this slot ----
        while pending_events and pending_events[0]["slot"] == s:
            ev = pending_events.pop(0); name = ev["event"]; info = {"event": name, "slot": s, "text": EVENTS[name]}
            if name == "road_closure":
                cells = closure_cells(inst, base, ev["zone"], [p for p in parcels if p["id"] not in done], depot); closed = list(set(closed) | set(cells)); info["detail"] = f"{len(cells)} road cells closed"; info["cells"] = [list(c) for c in cells]
            elif name == "vehicle_breakdown":
                v = ev["vehicle"]; alive[v] = False; unavail[v] = s; info["detail"] = f"{V[v]['id']} is out of service"; info["vehicle"] = V[v]["id"]
            elif name == "surge_orders":
                new = make_parcels(inst, settings, base, ev["extra"], f"{seed}|surge", first_id=100 + len(parcels), min_slot=min(s + 1, S - 3)); parcels += new; info["detail"] = f"{len(new)} new parcels"
            elif name == "storm": info["detail"] = "rain starts"
            elif name == "depot_outage":
                for k in (s, s + 1):
                    if k < S: bays[k] = max(1, bays[k] - 1)
                info["detail"] = "one loading bay lost for two slots"
            base_now = base.with_closed(closed) if closed else base
            todo = [p for p in parcels if p["id"] not in done]
            if config == "C0":
                if name in ("vehicle_breakdown", "surge_orders"):
                    redo = naive_assign(todo, V, alive, s, S); assign.update(redo)
                info["resched"] = {"method": "round-robin again", "success": True, "assignments_tried": 0, "seconds": 0.0}
            else:
                before = dict(assign)
                assign, rs = csp_assign(parcels, settings, base_now, L, assign, {p["id"] for p in parcels if p["id"] in done or assign.get(p["id"], (0, 99))[1] < s}, s, unavail, bays, f"{seed}|{name}", None)
                rs["moved"] = sum(1 for pid in assign if before.get(pid) != assign[pid] and pid not in done); info["resched"] = rs
            event_log.append(info)

        # ---- this slot's runs ----
        planner = base.with_closed(closed) if closed else base
        zstate = world.zones[s]; w_now = world.weather_at(s); risk_p = None
        if config == "C2":
            risk_p = model.zone_risk(w_now, world.rush[s], zstate); planner = Planner_from(planner, risk_multiplier(inst, risk_p, lam), set(closed))
        by_v = {}
        for p in parcels:
            if p["id"] in done: continue
            v, sl = assign.get(p["id"], (None, None))
            if v is not None and sl == s and alive[v] and not (v in unavail and s >= unavail[v]): by_v.setdefault(v, []).append(p)
        rank = 0
        for v in sorted(by_v):
            plist = by_v[v]
            if config == "C0":                                              # no CSP: nobody checked classes or capacity
                ok_cls = [p for p in plist if p["cls"] == "none" or p["cls"] in V[v]["classes"]]
                for p in plist:
                    if p not in ok_cls: results[p["id"]] = {"status": "rejected", "why": f"{V[v]['id']} cannot carry {p['cls']}", "vehicle": V[v]["id"]}; done.add(p["id"])
                load, keep = 0, []
                for p in sorted(ok_cls, key=lambda p: p["close"]):
                    if load + p["weight"] <= V[v]["capacity"]: keep.append(p); load += p["weight"]
                    else: results[p["id"]] = {"status": "rejected", "why": "over capacity", "vehicle": V[v]["id"]}; done.add(p["id"])
                plist = keep
            if not plist: continue
            start = max(clock[v], s * L)
            if rank >= bays[s]: start += L * 0.5 * (rank - bays[s] + 1)    # a bay is busy: wait at the depot
            rank += 1
            rr = random.Random(f"{seed}|run|{v}|{s}")
            clock[v] = _execute_run(inst, settings, planner, base, closed, v, plist, start, s, L, world, results, done, stats, rr, rival_type, rdepth, slip, depot, zg, record, runs_trace, rival_on)
        if on_slot:
            fin = [r for r in results.values() if r.get("status") in ("on_time", "late")]
            if on_slot({"event": "slot", "slot": s, "slots": S, "config": config, "events": event_log[n_ev0:], "runs": runs_trace[n_tr0:] if record else [], "rush": bool(world.rush[s]), "weather": "rain" if world.weather_at(s) else "clear",
                        "delivered": len(fin), "on_time": sum(1 for r in fin if r["status"] == "on_time"), "parcels": len(parcels), "cost": round(stats["cost"], 1), "interceptions": stats["interceptions"], "slips": stats["slips"], "replans": stats["replans"]}): raise RunStopped()

    total = len(parcels); ontime = sum(1 for p in parcels if results.get(p["id"], {}).get("status") == "on_time")
    for p in parcels:
        results.setdefault(p["id"], {"status": "unserved", "why": "never scheduled or vehicle lost"})
    out = {"config": config, "seed": seed, "parcels": total, "on_time": ontime, "on_time_rate": ontime / total, "route_cost": round(stats["cost"], 2),
           "interceptions": stats["interceptions"], "slips": stats["slips"], "replans": stats["replans"], "alphabeta_nodes": stats["ab_nodes"],
           "late": sum(1 for r in results.values() if r["status"] == "late"), "rejected": sum(1 for r in results.values() if r["status"] == "rejected"),
           "unserved": sum(1 for r in results.values() if r["status"] == "unserved"), "events": event_log, "weather": "rain" if world.base_weather else "clear",
           "seconds": round(time.perf_counter() - t_start, 2), "csp": csp_info}
    if record:
        out["trace"] = runs_trace; out["parcel_list"] = parcels; out["results"] = {str(k): v for k, v in results.items()}; out["L"] = L
        out["initial_schedule"] = sched0; out["final_schedule"] = {pid: list(v) for pid, v in assign.items()}
        out["rush_slots"] = [s for s in range(S) if world.rush[s]]; out["zones_by_slot"] = world.zones; out["weather_by_slot"] = [world.weather_at(s) for s in range(S)]
    return out


def _execute_run(inst, settings, planner, base, closed, v, plist, start, s, L, world, results, done, stats, rng, rival_type, rdepth, slip, depot, zg, record, trace, rival_on):
    V = settings["vehicles"]; at_cell = {}
    for p in plist: at_cell.setdefault(tuple(p["cell"]), []).append(p)
    plan = planner.plan(depot, list(at_cell), return_to=depot)
    if not plan["found"]:
        for p in plist: results[p["id"]] = {"status": "unserved", "why": "no route", "vehicle": V[v]["id"]}; done.add(p["id"])
        return start
    queue = list(plan["order"]) + [depot]; pos = depot; t = start; rows, cols = base.rows, base.cols
    rival = _spawn_rival(base, depot, rng, rows, cols); cells = [[*pos, round(t, 1)]]; rv = [list(rival)]; hits = []
    guard = 0; visits = {}; commit_until = -1          # loop protection: a vehicle that keeps returning to a cell stops dodging for a while
    while queue and guard < 4000:
        guard += 1; target = queue[0]
        visits[pos] = visits.get(pos, 0) + 1
        if visits[pos] >= 4: commit_until = guard + 25; visits.clear()
        if pos == target:
            queue.pop(0)
            for p in at_cell.get(target, []):
                if target == depot: break
                arrive = t; opens, closes = p["open"] * L, (p["close"] + 1) * L
                if t < opens: stats["waiting"] += opens - t; t = opens
                results[p["id"]] = {"status": "on_time" if t <= closes else "late", "t": round(t, 1), "arrived": round(arrive, 1), "vehicle": V[v]["id"], "slot": s}
                done.add(p["id"])
            continue
        nxt = planner.next_step(pos, target)
        if nxt is None: break
        if rival_on and guard > commit_until and abs(pos[0] - rival[0]) + abs(pos[1] - rival[1]) <= 4:
            ahead = pos; 
            for _ in range(3):
                if ahead == target: break
                ahead = planner.next_step(ahead, target)
            mv, nodes = vehicle_move(inst, planner, pos, rival, ahead, rival_type, 3); stats["ab_nodes"] += nodes
            if mv is not None and mv != nxt and mv in planner.neighbours(pos): nxt = mv; stats["replans"] += 1
        if rng.random() < slip:
            others = [c for c in planner.neighbours(pos) if c != nxt]
            if others: nxt = rng.choice(others); stats["slips"] += 1; stats["replans"] += 1
        z = int(zg[nxt]); mult = 1 + world.delay_extra if world.delayed.get((min(S_of(settings) - 1, int(t // L)), z)) else 1.0
        step = float(base.base[nxt]) * mult; t += step; stats["cost"] += step; pos = nxt
        if rival_on:
            tgt = target if target != depot else pos
            rival, _ = rival_move(inst, planner, pos, rival, tgt, rival_type, rdepth, rng)
            if rival == pos:
                stats["interceptions"] += 1; t += INTERCEPT_PENALTY; hits.append([*pos, round(t, 1)]); rival = _spawn_rival(base, pos, rng, rows, cols)
        if record: cells.append([*pos, round(t, 1)]); rv.append(list(rival))
    for p in plist:
        results.setdefault(p["id"], {"status": "unserved", "why": "run aborted", "vehicle": V[v]["id"]}); done.add(p["id"])
    if record: trace.append({"vehicle": V[v]["id"], "vehicle_index": v, "slot": s, "start": round(start, 1), "end": round(t, 1), "cells": cells, "rival": rv, "hits": hits, "order": [list(c) for c in plan["order"]]})
    return t


def S_of(settings):
    return settings["time_slots"]


def _spawn_rival(planner, near, rng, rows, cols):
    for _ in range(200):
        c = (rng.randrange(rows), rng.randrange(cols)); d = abs(c[0] - near[0]) + abs(c[1] - near[1])
        if 6 <= d <= 14 and planner.grid[c] != math.inf: return c
    return near


T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20, 12: 2.18, 13: 2.16, 14: 2.14, 15: 2.13, 19: 2.09, 24: 2.06, 29: 2.05}


def mean_ci(xs, clip=None):
    xs = list(map(float, xs)); n = len(xs); m = sum(xs) / n
    if n < 2: return [m, m, m]
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)); df = n - 1
    t = T975.get(df) or T975[max(k for k in T975 if k <= df)] if df < 30 else 1.96
    h = t * sd / math.sqrt(n)
    lo, hi = m - h, m + h
    if clip: lo, hi = max(clip[0], lo), min(clip[1], hi)
    return [round(m, 4), round(lo, 4), round(hi, 4)]


def summarise(rows, days):
    """The comparison table and the paired differences for the days finished so far (rows: config -> list of day results)."""
    table = {}
    for c, rs in rows.items():
        table[c] = {"label": CONFIGS[c], "days": days, "on_time_rate": mean_ci([r["on_time_rate"] for r in rs], (0, 1)), "route_cost": mean_ci([r["route_cost"] for r in rs]),
                    "interceptions": mean_ci([r["interceptions"] for r in rs]), "late": mean_ci([r["late"] + r["rejected"] + r["unserved"] for r in rs]),
                    "events_per_day": round(sum(len(r["events"]) for r in rs) / days, 2)}
    paired = {}
    for a, b in (("C0", "C1"), ("C1", "C2"), ("C0", "C2")):
        paired[f"{b} - {a}"] = {k: mean_ci([rows[b][i][k] - rows[a][i][k] for i in range(days)]) for k in ("on_time_rate", "route_cost", "interceptions")}
    return table, paired


DAY_KEYS = ("config", "seed", "on_time_rate", "route_cost", "interceptions", "slips", "replans", "late", "rejected", "unserved", "weather")


def day_row(r):
    return {k: r[k] for k in DAY_KEYS} | {"events": [e["event"] for e in r["events"]]}


def compare(inst, settings, model, days=10, seed=100, events=True, progress=None, on_day=None):
    """on_day(d, {config: day row}, table, paired) is called after every finished day, with the table of the days so far."""
    base = Planner(inst); L = slot_length(inst, base); rows = {c: [] for c in CONFIGS}
    for d in range(days):
        for c in CONFIGS:
            rows[c].append(run_day(inst, settings, model, seed + d, c, events=events, L=L, base_planner=base))
            if progress: progress(d, c)
        if on_day:
            table, paired = summarise(rows, d + 1)
            if on_day(d, {c: day_row(rows[c][d]) for c in CONFIGS}, table, paired): raise RunStopped()
    table, paired = summarise(rows, days)
    return {"table": table, "paired": paired, "days": [[day_row(r) for r in rows[c]] for c in CONFIGS], "lambda": settings["risk_factor"], "seconds": None}


def lambda_sweep(inst, settings, model, days=20, lambdas=None, seed=100, events=True, on_step=None):
    """Task 4 extra: where does risk-aware routing (C2) help or hurt compared with C1? The planner's lambda is varied, the world's true delay cost stays fixed
    (settings['risk_factor']), so lambda=0 must give exactly C1. on_step(dict) is called after every simulated day, so a page can fill the table while it runs."""
    import numpy as np
    base = Planner(inst); L = slot_length(inst, base); lam0 = settings["risk_factor"]
    lambdas = list(lambdas or (0.0, 0.5, lam0, 2.5, 4.0, 6.0)); lambdas = sorted(set(round(float(x), 2) for x in lambdas))
    c1 = []
    for d in range(days):
        c1.append(run_day(inst, settings, model, seed + d, "C1", events=events, L=L, base_planner=base))
        if on_step: on_step({"event": "baseline_day", "d": d, "n": days, "on_time_rate": c1[-1]["on_time_rate"]})
    rows = []
    for li, lam in enumerate(lambdas):
        s2 = dict(settings, plan_lambda=lam); c2 = []
        for d in range(days):
            c2.append(run_day(inst, s2, model, seed + d, "C2", events=events, L=L, base_planner=base))
            row = {"lambda": lam, "days": d + 1, "is_default": abs(lam - lam0) < 1e-9}
            for key in ("on_time_rate", "route_cost", "late"):
                diff = np.array([b[key] - a[key] for a, b in zip(c1, c2)], float); m = float(diff.mean()); h = float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0
                row[key] = [round(m, 4), round(m - h, 4), round(m + h, 4)]
            row["c2_on_time"] = round(float(np.mean([x["on_time_rate"] for x in c2])), 4)
            if on_step: on_step({"event": "lambda_day", "li": li, "nl": len(lambdas), "d": d, "n": days, "row": row})
        rows.append(row)
    return {"lambdas": lambdas, "days": days, "rows": rows, "c1_on_time": round(float(np.mean([x["on_time_rate"] for x in c1])), 4), "default_lambda": lam0}
