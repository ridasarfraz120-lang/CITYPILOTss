"""tower/csp.py - Task 2: fleet scheduling as a constraint satisfaction problem.

Variable: one per parcel, value = (vehicle, time slot). Everything here is written from scratch:
backtracking search with MRV + forward checking, and min-conflicts local search.
"""
import math, random, time
import numpy as np


def customer_cells(inst, planner, cap=None):
    depot = tuple(inst["start_cell"]); dist = planner._field(depot)[0]
    cells = [(r, c) for r in range(planner.rows) for c in range(planner.cols) if 0 < dist[r, c] < math.inf]
    d = np.array([dist[c] for c in cells])
    cap = cap or float(np.percentile(d, 80))
    return [c for c in cells if dist[c] <= cap], dist


def slot_length(inst, planner):
    cells, dist = customer_cells(inst, planner)
    med = float(np.median([dist[c] for c in cells]))
    return int(5 * math.ceil(3.0 * med / 5))


def make_parcels(inst, settings, planner, n, seed, first_id=1, min_slot=0):
    rng = random.Random(f"{seed}|parcels|{n}")
    cells, _ = customer_cells(inst, planner); S = settings["time_slots"]; out = []
    for k in range(n):
        o = rng.randint(min_slot, max(min_slot, S - 3)); w = rng.choice([1, 2, 2, 3])
        out.append({"id": first_id + k, "cell": list(rng.choice(cells)), "weight": rng.choice([1, 1, 2, 3]),
                    "cls": rng.choice(settings["special_parcel_classes"]) if rng.random() < 0.35 else "none",
                    "open": o, "close": min(S - 1, o + w - 1)})
    return out


class FleetCSP:
    def __init__(self, parcels, settings, planner, L, fixed=None, from_slot=0, unavailable=None, bays=None, max_per_vehicle=None, allow_base=0.4, max_factor=1.12, slot_risk=None):
        self.parcels = parcels; self.vehicles = settings["vehicles"]; self.S = settings["time_slots"]; self.L = L
        self.planner = planner; self.bays = bays or {s: settings["charging_bays"] for s in range(self.S)}
        self.unavail = unavailable or {}; self.fixed = fixed or {}
        n = len(parcels)
        self.allow_base = allow_base; self.slot_risk = slot_risk
        self.max_per = max_per_vehicle or max(3, math.ceil(max_factor * n / len(self.vehicles)))
        V, raw = len(self.vehicles), max_factor * n / len(self.vehicles)     # rule (f), written out for the UI
        self.fuel_rule = (f"limit set to {self.max_per} deliveries per vehicle per day" if max_per_vehicle else
                          f"max(3, ⌈{max_factor} × {n} parcels ÷ {V} vehicles = {raw:.2f}⌉) = {self.max_per} deliveries per vehicle per day")
        self.fuel = None if max_per_vehicle else {"factor": max_factor, "parcels": n, "vehicles": V, "raw": raw, "limit": self.max_per}
        self.idx = {p["id"]: i for i, p in enumerate(parcels)}
        cells = [tuple(p["cell"]) for p in parcels]
        self.D = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                self.D[i][j] = self.D[j][i] = max(planner.cost(cells[i], cells[j]), planner.cost(cells[j], cells[i]))
        self.domains = []
        for p in parcels:                                          # (a) window and (b) vehicle abilities, node-consistent
            dom = []
            for vi, v in enumerate(self.vehicles):
                if p["cls"] != "none" and p["cls"] not in v["classes"]: continue
                for s in range(max(p["open"], from_slot), p["close"] + 1):
                    if s < self.unavail.get(vi, 99) and p["weight"] <= v["capacity"]: dom.append((vi, s))
            self.domains.append(dom)

    def allowance(self, gap):
        return (gap + self.allow_base) * self.L

    # one assignment state: load per (vehicle, slot), vehicles used per slot, parcels per vehicle
    def new_state(self):
        return {"load": {}, "used": {s: {} for s in range(self.S)}, "plist": {v: [] for v in range(len(self.vehicles))}, "val": {}}

    def add(self, st, i, val):
        v, s = val; st["val"][i] = val
        st["load"][(v, s)] = st["load"].get((v, s), 0) + self.parcels[i]["weight"]
        st["used"][s][v] = st["used"][s].get(v, 0) + 1; st["plist"][v].append(i)

    def remove(self, st, i):
        v, s = st["val"].pop(i)
        st["load"][(v, s)] -= self.parcels[i]["weight"]
        st["used"][s][v] -= 1
        if st["used"][s][v] == 0: del st["used"][s][v]
        st["plist"][v].remove(i)

    def violations_if(self, st, i, val):
        """Number of broken rules if parcel i took `val` (state excludes i)."""
        v, s = val; veh = self.vehicles[v]; n = 0
        n += max(0, st["load"].get((v, s), 0) + self.parcels[i]["weight"] - veh["capacity"])       # (c) capacity
        for q in st["plist"][v]:                                                                       # (d) time to drive between parcels
            if self.D[i][q] > self.allowance(abs(s - st["val"][q][1])): n += 1
        n += max(0, len(set(st["used"][s]) | {v}) - self.bays.get(s, 1))                                # (e) depot bays
        n += max(0, len(st["plist"][v]) + 1 - self.max_per)                                            # (f) fuel range per vehicle
        return n

    def check(self, assignment):
        """Full check of a finished schedule; returns a list of readable problems (empty = valid)."""
        st = self.new_state(); bad = []
        for i, val in assignment.items(): self.add(st, i, val)
        for i, (v, s) in assignment.items():
            p = self.parcels[i]
            if not (p["open"] <= s <= p["close"]): bad.append(f"parcel {p['id']} outside its window")
            if p["cls"] != "none" and p["cls"] not in self.vehicles[v]["classes"]: bad.append(f"parcel {p['id']} ({p['cls']}) on {self.vehicles[v]['id']}")
        for (v, s), l in st["load"].items():
            if l > self.vehicles[v]["capacity"]: bad.append(f"{self.vehicles[v]['id']} slot {s} carries {l} > {self.vehicles[v]['capacity']}")
        for v, lst in st["plist"].items():
            if len(lst) > self.max_per: bad.append(f"{self.vehicles[v]['id']} has {len(lst)} parcels > {self.max_per}")
            for a in range(len(lst)):
                for b in range(a + 1, len(lst)):
                    i, j = lst[a], lst[b]
                    if self.D[i][j] > self.allowance(abs(assignment[i][1] - assignment[j][1])): bad.append(f"{self.vehicles[v]['id']}: not enough time between parcels {self.parcels[i]['id']} and {self.parcels[j]['id']}")
        for s, used in st["used"].items():
            if len(used) > self.bays.get(s, 1): bad.append(f"slot {s}: {len(used)} vehicles at the depot > {self.bays.get(s, 1)} bays")
        return bad

    # ---------- backtracking with MRV + forward checking ----------
    def backtracking(self, node_limit=200000, time_limit=20.0, rng_seed=0, progress=None):
        t0 = time.perf_counter(); st = self.new_state(); tried = [0]; n = len(self.parcels)
        doms = [list(d) for d in self.domains]
        back, stop, last = [0], [False], [0.0]

        def note(action, i, val=None, dom=None):
            """Live view: `progress` gets the partial schedule after every step (the first 300 steps all, then about every 50 ms). It may return True to stop the search."""
            if progress is None: return
            now = time.perf_counter()
            if tried[0] > 300 and now - last[0] < 0.05: return
            last[0] = now
            if progress({"event": "progress", "kind": "bt", "action": action, "var": i, "val": list(val) if val else None, "domain": dom, "tried": tried[0], "backtracks": back[0],
                         "assigned": len(st["val"]), "total": n, "elapsed": round(now - t0, 4), "assign": dict(st["val"])}): stop[0] = True
        for i, val in self.fixed.items(): self.add(st, i, tuple(val))
        todo = set(range(n)) - set(self.fixed)
        for i in todo:                                              # the fixed part already prunes the rest
            doms[i] = [x for x in doms[i] if self.violations_if(st, i, x) == 0]

        def pick():
            return min(todo, key=lambda i: (len(doms[i]), self.parcels[i]["close"] - self.parcels[i]["open"]))

        def order(i):
            if self.slot_risk:                                  # risk-aware: calmer slots first, then load balance
                return sorted(doms[i], key=lambda x: (round(self.slot_risk[x[1]], 2), len(st["plist"][x[0]]), x[1], x[0]))
            return sorted(doms[i], key=lambda x: (len(st["plist"][x[0]]), x[1], x[0]))

        def solve():
            if not todo: return True
            if tried[0] > node_limit or time.perf_counter() - t0 > time_limit or stop[0]: return None
            i = pick(); todo.discard(i); dsz = len(doms[i])
            for val in order(i):
                tried[0] += 1; self.add(st, i, val); saved = {}; dead = False; note("assign", i, val, dsz)
                for q in todo:                                      # forward checking: drop values that now clash
                    keep = [x for x in doms[q] if self.violations_if(st, q, x) == 0]
                    if len(keep) != len(doms[q]): saved[q] = doms[q]; doms[q] = keep
                    if not keep: dead = True; break
                if dead: note("dead-end", i, val, dsz)
                else:
                    r = solve()
                    if r is not False: return r
                for q, d in saved.items(): doms[q] = d
                self.remove(st, i); back[0] += 1; note("undo", i, val, dsz)
            todo.add(i)
            return False

        r = solve(); ok = r is True
        return {"method": "backtracking + MRV + forward checking", "success": ok, "assignments_tried": tried[0],
                "seconds": round(time.perf_counter() - t0, 4), "assignment": dict(st["val"]) if ok else {}, "aborted": r is None, "backtracks": back[0]}

    # ---------- min-conflicts local search ----------
    def min_conflicts(self, max_steps=40000, seed=0, time_limit=20.0, noise=0.03, progress=None):
        rng = random.Random(seed); t0 = time.perf_counter(); n = len(self.parcels); tried = 0
        free = [i for i in range(n) if i not in self.fixed]
        if any(not self.domains[i] for i in free):
            return {"method": "min-conflicts", "success": False, "assignments_tried": 0, "seconds": 0.0, "assignment": {}, "aborted": False, "conflicts_left": n}
        st = self.new_state()
        for i, val in self.fixed.items(): self.add(st, i, tuple(val))
        for i in free: self.add(st, i, rng.choice(self.domains[i])); tried += 1
        best, best_assign, step, last_emit = 10 ** 9, None, 0, 0.0
        while step < max_steps and time.perf_counter() - t0 < time_limit:
            conflicted = []
            for i in free:
                val = st["val"][i]; self.remove(st, i); c = self.violations_if(st, i, val); self.add(st, i, val)
                if c: conflicted.append((i, c))
            total = sum(c for _, c in conflicted)
            if total < best: best, best_assign = total, dict(st["val"])
            if progress is not None and (step <= 300 or time.perf_counter() - last_emit > 0.05):
                last_emit = time.perf_counter()
                if progress({"event": "progress", "kind": "mc", "step": step, "conflicts": total, "best": best, "conflicted": [i for i, _ in conflicted], "tried": tried,
                             "assigned": len(free) - len(conflicted) + len(self.fixed), "total": n, "elapsed": round(last_emit - t0, 4), "assign": dict(st["val"])}): break
            if not conflicted: break
            i = rng.choice(conflicted)[0]; old = st["val"][i]; self.remove(st, i)
            if rng.random() < noise: new = rng.choice(self.domains[i])
            else:
                scores = [(self.violations_if(st, i, x), rng.random(), x) for x in self.domains[i]]
                new = min(scores)[2]
            self.add(st, i, new); tried += 1; step += 1
        ok = best == 0
        return {"method": "min-conflicts", "success": ok, "assignments_tried": tried, "seconds": round(time.perf_counter() - t0, 4),
                "assignment": best_assign if best_assign is not None else dict(st["val"]), "aborted": False, "conflicts_left": best}


def solve(csp, prefer="backtracking", seed=0):
    """Backtracking first (complete); if it gives up or has no answer, min-conflicts gives a best-effort schedule."""
    r = csp.backtracking() if prefer == "backtracking" else csp.min_conflicts(seed=seed)
    if not r["success"]:
        r2 = csp.min_conflicts(seed=seed) if prefer == "backtracking" else csp.backtracking()
        if r2["success"] or not r["assignment"]: r2["tried_before"] = r["assignments_tried"]; r = r2
    return r


def schedule_rows(csp, assignment):
    rows = []
    for i, (v, s) in sorted(assignment.items(), key=lambda kv: (kv[1][0], kv[1][1])):
        p = csp.parcels[i]; rows.append({"parcel": p["id"], "vehicle": csp.vehicles[v]["id"], "vehicle_index": v, "slot": s, "cell": p["cell"],
                                          "weight": p["weight"], "cls": p["cls"], "window": [p["open"], p["close"]]})
    return rows


def constraint_table(settings, twist_name="fuel"):
    return [
        {"id": "a", "rule": "Delivery slot lies inside the parcel's time window", "kind": "unary"},
        {"id": "b", "rule": "Fragile / cold-chain / hazmat parcels only go to vehicles that can carry that class", "kind": "unary"},
        {"id": "c", "rule": "Parcels of one vehicle in one slot weigh at most the vehicle capacity", "kind": "global (sum)"},
        {"id": "d", "rule": "Two parcels of the same vehicle are at most (gap + 0.4) slots apart in driving cost (cost(a,b) from the OEL planner)", "kind": "binary"},
        {"id": "e", "rule": f"At most {settings['charging_bays']} vehicles load at the depot in the same slot", "kind": "global (count)"},
        {"id": "f", "rule": f"Twist rule ({twist_name}): a vehicle has fuel for a limited number of deliveries per day", "kind": "global (count)"},
    ]


def find_infeasible(inst, settings, planner, L, seed, n0=None, tries=40, node_limit=20000, time_limit=5):
    """An over-constrained day on which backtracking PROVES that no schedule exists (it finishes without being aborted). Tries `tries` random days at n0 parcels,
    then adds parcels (+10 each round) until one day is provably infeasible, so a fleet of any size gets such a day. Returns (parcels, n)."""
    n = n0 or settings["stress_parcels"]; tight = None
    for rnd in range(8):
        for k in range(tries):
            tight = make_parcels(inst, settings, planner, n, seed + k)
            r = FleetCSP(tight, settings, planner, L, allow_base=0.5, max_factor=1.2).backtracking(node_limit=node_limit, time_limit=time_limit)
            if not r["success"] and not r["aborted"]: return tight, n
        n += 10; tries = 12
    return tight, n
