"""api/routes/tower.py - Smart City Delivery Control Tower (semester project): rival, CSP, risk, simulation, LLM dispatcher."""
import threading, time
from fastapi import APIRouter
from pydantic import BaseModel
from data import loader as D
from algorithms.tower import settings as TS
from algorithms.tower.state import get_tower
from algorithms.tower import csp as C, risk as R, rival_task as RT, simulation as SIM, dispatcher as DISP
from algorithms.tower.csp import FleetCSP, make_parcels, find_infeasible
from ..schemas import LLMConfig
from ..core import current, to_py

router = APIRouter()
_CACHE = {}
_JOB = {"state": "idle", "i": 0, "n": 0, "result": None, "error": None}


def tower():
    return get_tower(current())


def stamped(data):
    return to_py({**data, "stamp": D.stamp(current())})


def cached(key, fn):
    k = (get_key(), key)
    if k not in _CACHE: _CACHE[k] = fn()
    return _CACHE[k]


def get_key():
    from algorithms.tower.state import tower_key
    return tower_key(current())


class SituationReq(BaseModel):
    slot: int | None = None
    weather: str | None = None


class CspReq(BaseModel):
    instance: str = "daily"
    method: str = "backtracking"
    seed: int = 0


class RiskQueryReq(BaseModel):
    query: str = "Delay"
    evidence: dict = {}
    samples: int = 0


class DayReq(BaseModel):
    config: str = "C2"
    seed: int = 100
    events: bool = True


class CompareReq(BaseModel):
    days: int = 10
    events: bool = True


class DispatchReq(BaseModel):
    text: str
    llm: LLMConfig | None = None


class SuiteReq(BaseModel):
    llm: LLMConfig | None = None
    requests: list[str] | None = None


@router.get("/api/tower/overview")
def overview():
    return stamped(tower().overview())


@router.post("/api/tower/reset")
def reset():
    t = tower(); t.reset(); return stamped({"ok": True})


@router.post("/api/tower/situation")
def situation(req: SituationReq):
    return stamped(tower().set_situation(req.slot, req.weather))


@router.get("/api/tower/schedule")
def schedule():
    return stamped(tower().schedule())


# ---------------- Task 1 ----------------
@router.get("/api/tower/rival/report")
def rival_report(games: int = 40, arena: int = RT.DEFAULT_ARENA, rival: str = "", slip: float | None = None):
    inst = current(); rv = rival if rival in RT.RIVAL_TYPES else ""; sl = None if slip is None else round(max(0.0, min(0.5, slip)), 2)
    return stamped(cached(("rival", games, arena, rv, sl), lambda: RT.rival_report(inst, games=max(30, min(100, games)), max_depth=6, arena=arena, rival_type=rv or None, slip=sl)))


@router.get("/api/tower/rival/trace")
def rival_trace(seed: int = 1, slip: float | None = None, arena: int = RT.DEFAULT_ARENA, rival: str = ""):
    return stamped(RT.play_trace(current(), seed=seed, slip=slip, arena=arena, rival_type=rival or None))


@router.get("/api/tower/rival/run")
def rival_run(games: int = 40, arena: int = RT.DEFAULT_ARENA, rival: str = "", slip: float | None = None):
    """Streams the games one by one (one JSON line each) so the page can show them and fill its tables while they are played."""
    import json
    from fastapi.responses import StreamingResponse
    inst = current(); games = max(5, min(100, games))
    def gen():
        for e in RT.stream_games(inst, games=games, arena=arena, rival_type=rival or None, slip=None if slip is None else max(0.0, min(0.5, slip))): yield json.dumps(e) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------- Task 2 ----------------
def _csp_instances(t):
    S = t.settings
    daily = make_parcels(t.inst, S, t.planner, S["parcels_per_day"], t.seed)
    seed = t.seed
    for k in range(20):                                           # first seed whose stress instance has a solution
        stress = make_parcels(t.inst, S, t.planner, S["stress_parcels"], t.seed + k)
        c = FleetCSP(stress, S, t.planner, t.L, allow_base=0.9, max_factor=1.3)
        if c.backtracking(node_limit=20000, time_limit=5)["success"]: seed = t.seed + k; break
    return daily, stress, seed


def _compare_plan(t):
    """The eight solver runs of the comparison table, in order. Used by the cached table and by the live stream, so both show the same rows."""
    S = t.settings; daily, stress, _ = _csp_instances(t); items = []
    for name, parcels, kw in (("daily", daily, {}), ("stress", stress, {"allow_base": 0.9, "max_factor": 1.3})):
        for method in ("backtracking", "min-conflicts"):
            items.append({"instance": name, "parcels": parcels, "method": method, "kw": kw, "node_limit": 200000, "time_limit": 15, "max_steps": 40000, "kind": ""})
    tight, _n = find_infeasible(t.inst, S, t.planner, t.L, t.seed)         # an over-constrained day: backtracking proves it has no solution
    for method in ("backtracking", "min-conflicts"):
        items.append({"instance": "over-constrained (no solution)", "parcels": tight, "method": method, "kw": {"allow_base": 0.5, "max_factor": 1.2}, "node_limit": 200000, "time_limit": 10, "max_steps": 8000, "kind": "over"})
    big = make_parcels(t.inst, S, t.planner, 115, t.seed + 7)
    for method in ("backtracking", "min-conflicts"):
        items.append({"instance": "scaling test (115 parcels)", "parcels": big, "method": method, "kw": {"allow_base": 1.2, "max_factor": 1.3}, "node_limit": 400000, "time_limit": 10, "max_steps": 40000, "kind": "big"})
    return items, daily


def _run_item(t, it, progress=None):
    csp = FleetCSP(it["parcels"], t.settings, t.planner, t.L, **it["kw"])
    r = csp.backtracking(node_limit=it["node_limit"], time_limit=it["time_limit"], progress=progress) if it["method"] == "backtracking" else csp.min_conflicts(seed=t.seed, max_steps=it["max_steps"], time_limit=it["time_limit"], progress=progress)
    row = {"instance": it["instance"], "parcels": len(it["parcels"]), "method": it["method"], "success": r["success"], "assignments_tried": r["assignments_tried"], "seconds": r["seconds"], "fuel_rule": csp.fuel_rule,
           "problems": len(csp.check(r["assignment"])) if r["success"] and it["kind"] != "over" else None}
    if it["kind"] == "over": row["note"] = "proved infeasible" if (it["method"] == "backtracking" and not r["success"] and not r["aborted"]) else "gave up at its step limit" if not r["success"] else "found a solution"
    if it["kind"] == "big": row["note"] = "" if r["success"] else ("hit the time limit" if r["aborted"] else "no solution")
    return row


@router.get("/api/tower/csp/compare")
def csp_compare():
    t = tower()

    def build():
        items, daily = _compare_plan(t); S = t.settings
        return {"rows": [_run_item(t, it) for it in items], "constraints": C.constraint_table(S, "fuel"), "slot_length": t.L, "max_per_vehicle": FleetCSP(daily, S, t.planner, t.L).max_per}
    return stamped(cached("csp", build))


def _threaded(fn):
    """Runs fn(progress) in a thread and yields what it reports, so the solver can be watched while it works. Closing the stream stops the solver."""
    import queue
    q = queue.Queue(); stop = threading.Event()

    def progress(ev): q.put(ev); return stop.is_set()

    def work():
        try: q.put({"event": "_result", "result": fn(progress)})
        except Exception as e: q.put({"event": "_error", "message": str(e)})
    threading.Thread(target=work, daemon=True).start()
    try:
        while True:
            ev = q.get(); yield ev
            if ev["event"] in ("_result", "_error"): break
    finally:
        stop.set()


@router.get("/api/tower/csp/run")
def csp_run(mode: str = "solve", instance: str = "daily", method: str = "backtracking", seed: int = 0, n: int | None = None, day: int = 0):
    """Streams a solver run, one JSON line per step (mode=solve), or all eight comparison runs one after the other (mode=compare)."""
    import json
    from fastapi.responses import StreamingResponse
    t = tower(); S = t.settings
    dump = lambda e: json.dumps(e, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n"

    def gen_solve():
        yield {"event": "preparing", "text": "Building the parcels and the distance table"}
        daily, stress, _ = _csp_instances(t)
        parcels, kw = (daily, {}) if instance == "daily" else (stress, {"allow_base": 0.9, "max_factor": 1.3}); label = instance
        if n:                                                  # the page chose its own number of parcels and a random day: a new instance, same rules
            nn = max(6, min(150, int(n))); parcels = make_parcels(t.inst, S, t.planner, nn, t.seed + int(day)); kw = {} if nn <= S["parcels_per_day"] else {"allow_base": 0.9, "max_factor": 1.3}; label = f"custom ({nn} parcels, day {int(day)})"
        csp = FleetCSP(parcels, S, t.planner, t.L, **kw)
        yield {"event": "start", "instance": label, "method": method, "parcels": parcels, "vehicles": S["vehicles"], "slots": S["time_slots"], "L": t.L, "bays": S["charging_bays"],
               "domains": [len(d) for d in csp.domains], "max_per_vehicle": csp.max_per, "fuel_rule": csp.fuel_rule, "fuel": csp.fuel}
        def work(progress):
            return csp.backtracking(node_limit=200000, time_limit=15, progress=progress) if method == "backtracking" else csp.min_conflicts(seed=seed, time_limit=15, progress=progress)
        for ev in _threaded(work):
            if ev["event"] == "_error": yield {"event": "error", "message": ev["message"]}; return
            if ev["event"] == "_result":
                r = ev["result"]
                yield {"event": "result", "method": r["method"], "success": r["success"], "assignments_tried": r["assignments_tried"], "seconds": r["seconds"], "backtracks": r.get("backtracks"),
                       "aborted": r.get("aborted"), "conflicts_left": r.get("conflicts_left"), "rows": C.schedule_rows(csp, r["assignment"]) if r["assignment"] else [],
                       "problems": csp.check(r["assignment"]) if r["success"] else ["no complete schedule found"], "instance": instance}
            else: yield ev

    def gen_compare():
        yield {"event": "preparing", "text": "Building the eight instances (the over-constrained day takes a moment to find)"}
        items, _ = _compare_plan(t)
        yield {"event": "plan", "rows": [{"instance": it["instance"], "parcels": len(it["parcels"]), "method": it["method"]} for it in items]}
        for k, it in enumerate(items):
            yield {"event": "row_start", "k": k}
            last = [0.0]
            def work(progress, it=it):
                def lite(ev):                                    # only the counters, about ten times a second
                    now = time.perf_counter()
                    if now - last[0] < 0.1: return progress({"event": "noop"}) if False else False
                    last[0] = now; return progress({"event": "row_progress", "k": k, **{x: ev.get(x) for x in ("tried", "elapsed", "backtracks", "step", "conflicts", "assigned", "total")}})
                return _run_item(t, it, progress=lite)
            for ev in _threaded(work):
                if ev["event"] == "_error": yield {"event": "error", "message": ev["message"]}; return
                if ev["event"] == "_result": yield {"event": "row_done", "k": k, "row": ev["result"]}
                else: yield ev
        yield {"event": "done"}

    def gen():
        for e in (gen_compare() if mode == "compare" else gen_solve()): yield dump(e)
    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/api/tower/csp/solve")
def csp_solve(req: CspReq):
    t = tower(); S = t.settings
    daily, stress, seed = _csp_instances(t)
    parcels, kw = (daily, {}) if req.instance == "daily" else (stress, {"allow_base": 0.9, "max_factor": 1.3})
    csp = FleetCSP(parcels, S, t.planner, t.L, **kw)
    r = csp.backtracking(node_limit=200000, time_limit=15) if req.method == "backtracking" else csp.min_conflicts(seed=req.seed, time_limit=15)
    return stamped({"method": r["method"], "fuel_rule": csp.fuel_rule, "fuel": csp.fuel, "success": r["success"], "assignments_tried": r["assignments_tried"], "seconds": r["seconds"], "rows": C.schedule_rows(csp, r["assignment"]) if r["assignment"] else [],
                    "problems": csp.check(r["assignment"]) if r["success"] else ["no complete schedule found"], "parcels": parcels, "vehicles": S["vehicles"], "slots": S["time_slots"], "L": t.L, "instance": req.instance})


# ---------------- Task 3 ----------------
@router.get("/api/tower/risk/model")
def risk_model():
    t = tower(); m = t.model

    def build():
        return {"graph": m.graph(), "tables": m.cpt_tables(), "records": m.n_records, "queries": [
                    {"label": lab, "answer": m.exact(q, ev), "state": st} for lab, q, ev, st in R.standard_queries(m)],
                "explaining_away": R.explaining_away(m), "sampling": R.sampling_vs_exact(m, repeats=12), "lambda": t.settings["risk_factor"], "causes": t.settings["risk_causes"],
                "route_change": t.route_change_example()}
    return stamped(cached("risk", build))


@router.post("/api/tower/risk/query")
def risk_query(req: RiskQueryReq):
    m = tower().model
    try:
        out = {"exact": m.exact(req.query, req.evidence)}
        if req.samples > 0: out["rejection"] = m.rejection(req.query, req.evidence, min(req.samples, 500000), seed=3)
    except Exception as e:
        return {"error": f"could not answer: {e}"}
    return stamped(out)


@router.get("/api/tower/risk/run")
def risk_run(repeats: int = 30, records: int | None = None):
    """Streams Task 3 live (one JSON line per step): learning by counting, each exact answer with its sampling estimate settling, explaining away, then the repeated-sampling table."""
    import json
    from fastapi.responses import StreamingResponse
    t = tower(); m = t.model; repeats = max(5, min(50, repeats))
    ex = [{"c": 0, "k1": 0, "k2": 0} for _ in range(9)]; ex[4] = {"c": 2, "k1": 1, "k2": 0}; ex[5] = {"c": 1, "k1": 0, "k2": 1}      # the same situation as the route example
    sit = {"zones": (t.world.weather_at(t.slot), t.world.rush[t.slot], t.world.zones[t.slot]), "route_zones": (1, 1, ex)}

    def gen():
        try:
            for e in R.stream_risk(m, repeats=repeats, situations=sit, records=None if not records else max(1000, min(60000, records))): yield json.dumps(e) + "\n"
        except Exception as e: yield json.dumps({"event": "error", "message": f"{type(e).__name__}: {e}"}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/api/tower/risk/ask/run")
def risk_ask_run(evidence: str = "{}", query: str = "Delay", state: str = "yes", seed: int = 3):
    """Streams one question of the page: the exact answer, then rejection sampling with 100, 300, ... 100,000 samples, so the estimate can be watched settling."""
    import json
    from fastapi.responses import StreamingResponse
    m = tower().model

    def gen():
        try:
            ev = {k: v for k, v in (json.loads(evidence) or {}).items() if v}
            for e in R.stream_query(m, query, ev, state, seed=seed): yield json.dumps(e) + "\n"
        except Exception as e: yield json.dumps({"event": "error", "message": f"could not answer: {e}"}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/api/tower/risk/map")
def risk_map():
    t = tower(); return stamped({"situation": t.situation(), "lambda": t.settings["risk_factor"]})


# ---------------- Task 4 ----------------
@router.post("/api/tower/day")
def run_one_day(req: DayReq):
    t = tower(); cfg = req.config if req.config in SIM.CONFIGS else "C2"
    r = SIM.run_day(t.inst, t.settings, t.model, req.seed, cfg, events=req.events, record=True, L=t.L, base_planner=t.planner)
    return stamped(r)


@router.get("/api/tower/day/run")
def day_run(config: str = "C2", seed: int = 100, events: bool = True):
    """Streams one simulated day slot by slot: scheduled -> slot 0 ... slot S-1 (runs driven, deliveries so far, disruptions that fired) -> done (the full recorded day, as /api/tower/day)."""
    import json
    from fastapi.responses import StreamingResponse
    t = tower(); cfg = config if config in SIM.CONFIGS else "C2"
    dump = lambda e: json.dumps(to_py(e)) + "\n"

    def gen():
        def work(progress): return SIM.run_day(t.inst, t.settings, t.model, seed, cfg, events=events, record=True, L=t.L, base_planner=t.planner, on_slot=progress)
        for ev in _threaded(work):
            if ev["event"] == "_error": yield dump({"event": "error", "message": ev["message"]}); return
            if ev["event"] == "_result": yield dump({"event": "done", "day": stamped(ev["result"])}); return
            yield dump(ev)
    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/api/tower/compare/run")
def compare_run(days: int = 10, events: bool = True):
    """Streams the C0 / C1 / C2 comparison day by day: after each day the table and the paired differences of the days so far, then the full result."""
    import json
    from fastapi.responses import StreamingResponse
    t = tower(); days = max(5, min(30, days))
    dump = lambda e: json.dumps(to_py(e)) + "\n"

    def gen():
        t0 = time.time()
        yield dump({"event": "start", "days": days, "lambda": t.settings["risk_factor"]})
        def work(progress):
            return SIM.compare(t.inst, t.settings, t.model, days=days, seed=100, events=events, on_day=lambda d, rows, table, paired: progress({"event": "day", "d": d, "n": days, "rows": rows, "table": table, "paired": paired}))
        for ev in _threaded(work):
            if ev["event"] == "_error": yield dump({"event": "error", "message": ev["message"]}); return
            if ev["event"] == "_result":
                res = ev["result"]; res["seconds"] = round(time.time() - t0, 1); res["stamp"] = D.stamp(t.inst); _CACHE[(get_key(), "compare")] = res
                yield dump({"event": "done", "result": res}); return
            yield dump(ev)
    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _compare_job(days, events):
    t = tower()
    try:
        _JOB.update(state="running", i=0, n=days * 3, result=None, error=None); t0 = time.time()
        res = SIM.compare(t.inst, t.settings, t.model, days=days, seed=100, events=events, progress=lambda d, c: _JOB.update(i=_JOB["i"] + 1))
        res["seconds"] = round(time.time() - t0, 1); res["stamp"] = D.stamp(t.inst); _JOB.update(state="done", result=to_py(res))
        _CACHE[(get_key(), "compare")] = res
    except Exception as e:
        _JOB.update(state="error", error=str(e))


@router.post("/api/tower/compare/start")
def compare_start(req: CompareReq):
    if _JOB["state"] == "running": return {"state": "running"}
    threading.Thread(target=_compare_job, args=(max(10, min(30, req.days)), req.events), daemon=True).start()
    return {"state": "started"}


@router.get("/api/tower/compare/status")
def compare_status():
    k = (get_key(), "compare")
    if _JOB["state"] == "idle" and k in _CACHE: return {"state": "done", "i": 0, "n": 0, "result": to_py({**_CACHE[k], "stamp": D.stamp(current())})}
    return {k2: _JOB[k2] for k2 in ("state", "i", "n", "result", "error")}


def _llm(cfg):
    return DISP.get_llm(cfg.model_dump() if cfg else None, seed=sum(int(c) for _, c in current()["group_members"]))


@router.post("/api/tower/dispatch")
def dispatch(req: DispatchReq):
    try: llm = _llm(req.llm)
    except Exception as e: return {"error": str(e)}
    return stamped(DISP.dispatch(tower(), req.text, llm))


@router.get("/api/tower/dispatch/requests")
def dispatch_requests():
    return {"requests": [{"text": t, "expected_tool": g} for t, g in DISP.TEST_REQUESTS], "tools": DISP.tool_specs(tower())}


@router.post("/api/tower/dispatch/suite")
def dispatch_suite(req: SuiteReq):
    try: llm = _llm(req.llm)
    except Exception as e: return {"error": str(e)}
    t = tower(); t.reset()
    return stamped(DISP.run_suite(t, llm))


def _stream_post(work_fn):
    """Runs work_fn(progress) in a thread and streams every reported event as one JSON line, so the page shows the dispatcher while it works."""
    import json
    from fastapi.responses import StreamingResponse
    dump = lambda e: json.dumps(to_py(e)) + "\n"

    def gen():
        for ev in _threaded(work_fn):
            if ev["event"] == "_error": yield dump({"event": "error", "message": ev["message"]}); return
            if ev["event"] == "_result": yield dump({"event": "done", "result": stamped(ev["result"])}); return
            yield dump(ev)
    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/api/tower/dispatch/run")
def dispatch_run(req: DispatchReq):
    """One request, live: prompt sent, LLM reply, validator verdict, tool run, observation."""
    try: llm = _llm(req.llm)
    except Exception as e: return {"error": str(e)}
    t = tower()
    return _stream_post(lambda progress: DISP.dispatch(t, req.text, llm, on_event=progress))


@router.post("/api/tower/dispatch/suite/run")
def dispatch_suite_run(req: SuiteReq):
    """The 10 test requests, live: every request streams its steps, and the running totals update after each one."""
    try: llm = _llm(req.llm)
    except Exception as e: return {"error": str(e)}
    t = tower(); t.reset()
    return _stream_post(lambda progress: DISP.run_suite(t, llm, on_event=progress))


@router.get("/api/tower/lambda/run")
def lambda_run(days: int = 12, events: bool = True):
    """Task 4 lambda sweep, live: one line per simulated day; the row of the lambda being simulated is refreshed day by day."""
    import json
    from fastapi.responses import StreamingResponse
    t = tower(); days = max(6, min(30, days)); dump = lambda e: json.dumps(to_py(e)) + "\n"

    def gen():
        yield dump({"event": "start", "days": days, "default_lambda": t.settings["risk_factor"]})
        for ev in _threaded(lambda progress: SIM.lambda_sweep(t.inst, t.settings, t.model, days=days, events=events, on_step=progress)):
            if ev["event"] == "_error": yield dump({"event": "error", "message": ev["message"]}); return
            if ev["event"] == "_result": yield dump({"event": "done", "result": {**ev["result"], "stamp": D.stamp(t.inst)}}); return
            yield dump(ev)
    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
