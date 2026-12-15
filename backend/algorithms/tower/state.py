"""tower/state.py - one live control tower per instance: today's parcels, the current schedule, the current risk situation.
The dashboard and the LLM dispatcher both work on this object.
"""
import math, random, time
import numpy as np
from .settings import project_settings, ZONES, CORRIDORS, EVENTS, zone_grid
from .planner_api import Planner, Planner_from
from .csp import FleetCSP, make_parcels, slot_length, solve, schedule_rows, constraint_table
from .risk import RiskModel, risk_multiplier, W_STATES, R_STATES, C_STATES, B_STATES, sample_zone_state
from .simulation import World, run_day, csp_assign, closure_cells, CONFIGS, mean_ci, _slot_risk
from ..world.terrain import TERRAIN_NAMES

_TOWERS = {}


def tower_key(inst):
    return f"{inst.get('name')}|{inst['start_cell']}|{inst['delivery_stops']}|{[c for _, c in inst['group_members']]}"


def get_tower(inst):
    k = tower_key(inst)
    if k not in _TOWERS: _TOWERS.clear(); _TOWERS[k] = Tower(inst)
    return _TOWERS[k]


class Tower:
    def __init__(self, inst):
        self.inst = inst; self.settings = project_settings(inst); self.seed = sum(int(c) for _, c in inst["group_members"])
        self.planner = Planner(inst); self.L = slot_length(inst, self.planner); self.depot = tuple(inst["start_cell"])
        self.model = RiskModel(self.settings["risk_causes"]).learn(20000, self.seed)
        self.zg = zone_grid(self.planner.rows, self.planner.cols); self._sim_cache = {}
        self.reset()

    def reset(self):
        S = self.settings; self.parcels = make_parcels(self.inst, S, self.planner, S["parcels_per_day"], self.seed)
        self.unavail, self.closed = {}, []; self.bays = {s: S["charging_bays"] for s in range(S["time_slots"])}
        self.world = World(self.inst, S, self.seed, events=False); self.slot = min(3, S["time_slots"] - 1)
        self.csp = FleetCSP(self.parcels, S, self.planner, self.L); self.solve_info = solve(self.csp, "backtracking", self.seed)
        self.assign = {self.parcels[i]["id"]: tuple(v) for i, v in self.solve_info["assignment"].items()}
        self.log = []

    # ---------- views ----------
    def overview(self):
        S = self.settings
        return {"settings": {k: v for k, v in S.items()}, "slot_length": self.L, "depot": list(self.depot), "slot": self.slot, "zones": ZONES, "corridors": CORRIDORS,
                "stops": [{"n": i + 1, "cell": list(c)} for i, c in enumerate(self.inst["delivery_stops"])], "events": EVENTS,
                "rush_slots": [x for x in range(S["time_slots"]) if self.world.rush[x]], "constraints": constraint_table(S, "fuel"), "graph": self.model.graph(), "situation": self.situation()}

    def situation(self):
        w = self.world.weather_at(self.slot); r = self.world.rush[self.slot]; zs = self.world.zones[self.slot]
        p = self.model.zone_risk(w, r, zs); true_p = [float(x) for x in __import__("algorithms.tower.risk", fromlist=["x"]).true_zone_delay(w, zs)]
        return {"slot": self.slot, "weather": W_STATES[w], "rush_hour": R_STATES[r], "zones": [{"zone": ZONES[z], "congestion": C_STATES[zs[z]["c"]], self.model.names["Cause1"]: B_STATES[zs[z]["k1"]], "p_delay": round(p[z], 3)} for z in range(9)]}

    def set_situation(self, slot=None, weather=None):
        if slot is not None: self.slot = int(min(max(slot, 0), self.settings["time_slots"] - 1))
        if weather in ("rain", "clear"):
            self.world.storm_slot = 0 if weather == "rain" else None; self.world.base_weather = 1 if weather == "rain" else 0
            nrng = np.random.default_rng(self.seed)
            for s in range(self.settings["time_slots"]):
                k = [dict(z) for z in self.world.zones[s]]; st = sample_zone_state(nrng, self.world.weather_at(s), self.world.rush[s])
                for z in range(9): st[z]["k1"], st[z]["k2"] = k[z]["k1"], k[z]["k2"]
                self.world.zones[s] = st
        return self.situation()

    def schedule(self):
        rows = schedule_rows(self.csp, {self.csp.idx[pid]: v for pid, v in self.assign.items() if pid in self.csp.idx})
        return {"rows": rows, "violations": self.csp.check({self.csp.idx[pid]: v for pid, v in self.assign.items() if pid in self.csp.idx}), "vehicles": self.settings["vehicles"],
                "slots": self.settings["time_slots"], "L": self.L, "rush_slots": [s for s in range(self.settings["time_slots"]) if self.world.rush[s]], "bays": self.bays,
                "parcels": [dict(p) for p in self.parcels], "unavailable": {self.settings["vehicles"][v]["id"]: s for v, s in self.unavail.items()}}

    # ---------- the four dispatcher tools ----------
    def risk_planner(self, base=None):
        base = base or self.planner; w = self.world.weather_at(self.slot); r = self.world.rush[self.slot]
        p = self.model.zone_risk(w, r, self.world.zones[self.slot])
        return Planner_from(base, risk_multiplier(self.inst, p, self.settings["risk_factor"]), base.closed), p

    def plan_route(self, first_stop=None, order=None, avoid_terrain=None, risk_aware=False, **_):
        forb = [TERRAIN_NAMES[t] for t in (avoid_terrain or [])]
        base = Planner(self.inst, forbidden_codes=forb, closed=self.closed, allow_cells=self.inst["delivery_stops"]) if (forb or self.closed) else self.planner
        stops = [tuple(c) for c in self.inst["delivery_stops"]]; idx = {c: i + 1 for i, c in enumerate(stops)}
        pl, risk_p = (self.risk_planner(base) if risk_aware else (base, None))
        kw = {}
        if order: kw["order"] = [stops[i - 1] for i in order]
        elif first_stop: kw["first"] = stops[first_stop - 1]
        res = pl.plan(self.depot, stops, **kw)
        if not res["found"]: return {"found": False, "message": "no route exists with these constraints"}
        plain = self.planner.plan(self.depot, stops)
        true_cost = sum(float(self.planner.base[c]) for c in res["path"][1:])
        return {"found": True, "order": [idx[tuple(c)] for c in res["order"]], "cost": round(true_cost, 1), "planner_cost": round(res["cost"], 1), "cheapest_plain_cost": round(plain["cost"], 1),
                "moves": len(res["path"]) - 1, "path": [list(c) for c in res["path"]], "risk_aware": bool(risk_aware), "avoid": avoid_terrain or [],
                "changed_vs_plain": [list(c) for c in res["path"]] != [list(c) for c in plain["path"]]}

    def simulate(self, config="C2", days=2, events=True, **_):
        key = (config, int(days), bool(events))
        if key in self._sim_cache: return self._sim_cache[key]
        rs = [run_day(self.inst, self.settings, self.model, self.seed + 500 + d, config, events=events, L=self.L, base_planner=self.planner) for d in range(int(days))]
        out = {"config": config, "label": CONFIGS[config], "days": int(days), "on_time_rate": mean_ci([r["on_time_rate"] for r in rs], (0, 1)), "route_cost": mean_ci([r["route_cost"] for r in rs]),
               "interceptions": mean_ci([r["interceptions"] for r in rs]), "events": [[e["event"] for e in r["events"]] for r in rs]}
        self._sim_cache[key] = out
        return out

    def reschedule(self, event="vehicle_breakdown", slot=3, vehicle=None, **_):
        S = self.settings; slot = int(min(max(slot, 0), S["time_slots"] - 1)); V = S["vehicles"]; info = {"event": event, "slot": slot}
        parcels = self.parcels
        if event == "vehicle_breakdown":
            v = next(i for i, x in enumerate(V) if x["id"] == vehicle); self.unavail[v] = slot; info["detail"] = f"{vehicle} is out of service from slot {slot}"
        elif event == "surge_orders":
            new = make_parcels(self.inst, S, self.planner, 4, f"{self.seed}|surge|{len(self.log)}", first_id=100 + len(parcels), min_slot=min(slot + 1, S["time_slots"] - 3)); self.parcels = parcels = parcels + new; info["detail"] = f"{len(new)} new parcels"
        elif event == "road_closure":
            cells = closure_cells(self.inst, self.planner, 4, parcels, self.depot); self.closed = list(set(self.closed) | set(cells)); info["detail"] = f"{len(cells)} road cells closed around the centre"
        elif event == "depot_outage":
            for k in (slot, slot + 1):
                if k < S: self.bays[k] = max(1, self.bays[k] - 1)
            info["detail"] = "one loading bay lost for two slots"
        elif event == "storm":
            self.set_situation(slot=slot, weather="rain"); info["detail"] = "rain starts: risk values updated"
        planner = self.planner.with_closed(self.closed) if self.closed else self.planner
        before = dict(self.assign); done = {p["id"] for p in parcels if self.assign.get(p["id"], (0, 99))[1] < slot}
        self.assign, rs = csp_assign(parcels, S, planner, self.L, self.assign, done, slot, self.unavail, self.bays, f"{self.seed}|{event}|{slot}")
        self.csp = FleetCSP([dict(p) for p in parcels], S, planner, self.L, unavailable=self.unavail, bays=self.bays)
        moved = [pid for pid in self.assign if pid not in done and before.get(pid) != self.assign[pid] and pid not in rs.get("stranded", [])]
        info.update({"moved": len(moved), "moved_parcels": moved[:20], "method": rs["method"], "success": rs["success"], "assignments_tried": rs["assignments_tried"], "seconds": rs["seconds"],
                     "pending": len([p for p in parcels if p["id"] not in done]), "violations_left": len(self.csp.check({self.csp.idx[pid]: v for pid, v in self.assign.items() if pid in self.csp.idx and pid not in done}))})
        alive = [i for i in range(len(V)) if i not in self.unavail or self.unavail[i] > S["time_slots"]]
        info["stranded"] = rs.get("stranded", [])
        self.log.append(info)
        return info

    def query_risk(self, area="all", weather=None, rush_hour=None, congestion=None, **extra):
        names = self.model.names; cause1, cause2 = names["Cause1"], names["Cause2"]
        sit_w = W_STATES[self.world.weather_at(self.slot)]; sit_r = R_STATES[self.world.rush[self.slot]]
        zones = list(range(9)) if area == "all" else CORRIDORS.get(area) or [ZONES.index(area)]
        out = []
        hyp = weather or rush_hour or congestion                  # a what-if question ignores today's sensors
        for z in zones:
            st = self.world.zones[self.slot][z]
            ev = {"Zone": ZONES[z], "Weather": weather or sit_w, "Rush": rush_hour or sit_r}
            if congestion: ev["Congestion"] = congestion
            elif not hyp: ev["Congestion"] = C_STATES[st["c"]]; ev["Cause1"] = B_STATES[st["k1"]]
            for key, nm in (("Cause1", cause1), ("Cause2", cause2)):
                if nm in extra: ev[key] = extra[nm]
            out.append({"zone": ZONES[z], "p_delay": round(self.model.p_delay(ev), 3), "evidence": {self.model.names.get(k, k): v for k, v in ev.items()}})
        p = float(np.mean([o["p_delay"] for o in out])); worst = max(out, key=lambda o: o["p_delay"])
        return {"area": area, "p_delay": round(p, 3), "worst_zone": worst["zone"], "worst_p": worst["p_delay"], "zones": out, "slot": self.slot, "level": "high" if p >= 0.5 else "moderate" if p >= 0.3 else "low"}

    def route_change_example(self):
        """A heavy-risk situation (rain, rush hour, jammed centre) and the stop pair whose route changes most because of the risk costs."""
        zs = [{"c": 0, "k1": 0, "k2": 0} for _ in range(9)]; zs[4] = {"c": 2, "k1": 1, "k2": 0}; zs[5] = {"c": 1, "k1": 0, "k2": 1}
        p = self.model.zone_risk(1, 1, zs); mult = risk_multiplier(self.inst, p, self.settings["risk_factor"]); aware = Planner_from(self.planner, mult, set())
        cells = [tuple(c) for c in self.inst["delivery_stops"]] + [tuple(q["cell"]) for q in self.parcels[:8]]
        best = None
        for a in [self.depot] + cells:
            for b in cells:
                if a == b: continue
                pa, pb = self.planner.path(a, b), aware.path(a, b)
                if pa is None or pb is None or pa == pb: continue
                rc = lambda path: sum(float(self.planner.base[c]) * float(mult[c]) for c in path[1:])
                gain = rc(pa) - rc(pb)
                if best is None or gain > best[0]: best = (gain, a, b, pa, pb, rc(pa), rc(pb))
        out = {"zone_p": [round(x, 3) for x in p], "multiplier_centre": round(float(mult[self.planner.rows // 2, self.planner.cols // 2]), 2), "lambda": self.settings["risk_factor"],
               "situation": "rain, rush hour, congested centre with a festival-type cause", "zones": ZONES}
        if best:
            gain, a, b, pa, pb, ca, cb = best
            out["example"] = {"from": list(a), "to": list(b), "plain": {"path": [list(c) for c in pa], "base_cost": round(sum(float(self.planner.base[c]) for c in pa[1:]), 1), "risk_cost": round(ca, 1)},
                              "aware": {"path": [list(c) for c in pb], "base_cost": round(sum(float(self.planner.base[c]) for c in pb[1:]), 1), "risk_cost": round(cb, 1)}}
        return out
