"""llm_agent/validator.py - Validation layer: checks every LLM-generated call against the instance BEFORE it runs (schema, invented stops, ignored constraints)."""
import re


# ------------------------------------------------------------------ validation layer (checks LLM output against the instance BEFORE execution)
COVERAGE = [(r"avoid mud", lambda a: "mud" in (a.get("avoid_terrain") or []), "request says 'avoid mud' but avoid_terrain lacks 'mud'"),
            (r"stop (\d) first", lambda a: bool(a.get("first_stop") or a.get("order")), "request names a stop to deliver first but first_stop/order is missing"),
            (r"\bfuel\b", lambda a: "fuel" in (a.get("twists") or []), "request mentions fuel but twists lacks 'fuel'"),
            (r"\bwind\b|headwind|drift", lambda a: "wind_drift" in (a.get("twists") or []), "request mentions wind but twists lacks 'wind_drift'"),
            (r"avoid (?:\w+ and )?ford", lambda a: "ford" in (a.get("avoid_terrain") or []), "request says 'avoid ford' but avoid_terrain lacks 'ford'"),
            (r"rush hour", lambda a: "rush_hour" in (a.get("twists") or []), "request mentions rush hour but twists lacks 'rush_hour'"),
            (r"traffic", lambda a: "traffic" in (a.get("twists") or []), "request mentions traffic but twists lacks 'traffic'")]


ALGO_ALIASES = {"a*": "astar", "a *": "astar", "a star": "astar", "a-star": "astar", "a_star": "astar", "dijkstra": "ucs", "uniform cost": "ucs", "uniform-cost": "ucs", "uniform cost search": "ucs",
                "breadth first": "bfs", "breadth-first": "bfs", "greedy best first": "greedy", "greedy best-first": "greedy", "greedy search": "greedy"}
TWIST_WORDS = {"fuel": r"\bfuel\b|charging", "wind_drift": r"\bwind\b|headwind|drift", "rush_hour": r"rush hour|rush_hour", "traffic": r"traffic"}


def _num(v):
    """'3', 'stop 3', 3.0 -> 3 (int); anything else is returned unchanged so the validator can reject it."""
    if isinstance(v, bool): return v
    if isinstance(v, float) and v.is_integer(): return int(v)
    if isinstance(v, str):
        m = re.fullmatch(r"\s*(?:stop\s*)?(\d+)\s*", v.lower())
        if m: return int(m.group(1))
    return v


def normalize_args(action, args, request):
    """Fix the harmless FORMAT slips of a small LLM (spelling of an algorithm, case, '3' instead of 3, a twist the request never mentioned) BEFORE validation.
    Real errors (an invented stop, an unknown tool, a constraint of the request that was ignored) are NOT repaired here: the validator still rejects them.
    Returns (clean_args, notes)."""
    a = {k: v for k, v in dict(args or {}).items() if v is not None}; notes = []
    if action == "plan_route":
        alg = a.get("algorithm")
        if isinstance(alg, str):
            k = alg.strip().lower(); new = ALGO_ALIASES.get(k, k)
            if new != alg: notes.append(f"algorithm '{alg}' -> '{new}'"); a["algorithm"] = new
        for key in ("avoid_terrain", "twists"):
            if isinstance(a.get(key), list):
                new = []
                for x in a[key]:
                    y = str(x).strip().lower().replace(" ", "_").replace("-", "_") if isinstance(x, str) else x
                    if key == "twists": y = {"wind": "wind_drift", "rush": "rush_hour"}.get(y, y)
                    new.append(y)
                if new != a[key]: notes.append(f"{key} spelling fixed"); a[key] = new
        if isinstance(a.get("twists"), list):
            low = (request or "").lower(); keep = [t for t in a["twists"] if t not in TWIST_WORDS or re.search(TWIST_WORDS[t], low)]
            if keep != a["twists"]: notes.append(f"twists {sorted(set(a['twists']) - set(keep))} dropped: the request does not mention them"); a["twists"] = keep
            if not a["twists"]: del a["twists"]
        for key in ("first_stop", "fuel_capacity"):
            if key in a and _num(a[key]) != a[key]: notes.append(f"{key} '{a[key]}' -> {_num(a[key])}"); a[key] = _num(a[key])
        if isinstance(a.get("order"), list): a["order"] = [_num(x) for x in a["order"]]
        if a.get("first_stop") and a.get("order") == [a["first_stop"]]: notes.append("order repeated first_stop: removed"); del a["order"]
    if action == "simulate" and isinstance(a.get("slip_probability"), str):
        try: a["slip_probability"] = float(a["slip_probability"]); notes.append("slip_probability text -> number")
        except ValueError: pass
    return a, notes


def validate_call(ctx, action, args, request):
    from .langgraph_agent import ALGOS, TERRAIN_NAMES, TOOLS, TWISTS        # imported here: langgraph_agent imports this file too
    errs = []
    if action not in TOOLS: return [f"unknown tool '{action}'; allowed: {sorted(TOOLS)}"]
    extra = set(args) - TOOLS[action]
    if extra: errs.append(f"unexpected arguments {sorted(extra)} for {action}")
    n = ctx.n_stops
    if action == "plan_route":
        if args.get("algorithm", "astar") not in ALGOS: errs.append(f"algorithm must be one of {ALGOS}")
        for key in ("first_stop",):
            v = args.get(key)
            if v is not None and not (isinstance(v, int) and 1 <= v <= n): errs.append(f"{key}={v} is not a stop of this instance (valid 1..{n})")
        o = args.get("order") or []
        if any((not isinstance(i, int)) or not 1 <= i <= n for i in o) or len(set(o)) != len(o): errs.append(f"order {o} invalid (unique stops 1..{n})")
        bad = [t for t in (args.get("avoid_terrain") or []) if t not in TERRAIN_NAMES]
        if bad: errs.append(f"unknown terrain {bad}; allowed {sorted(TERRAIN_NAMES)}")
        badt = [t for t in (args.get("twists") or []) if t not in TWISTS]
        if badt: errs.append(f"unknown twist {badt}; allowed {TWISTS}")
        fc = args.get("fuel_capacity")
        if fc is not None and not (isinstance(fc, (int, float)) and 1 <= fc <= 1000): errs.append("fuel_capacity must be in 1..1000")
        low = request.lower()
        for pattern, ok, msg in COVERAGE:                       # request <-> arguments consistency (catches ignored constraints)
            if re.search(pattern, low) and not ok(args): errs.append(msg)
    if action == "twist_check" and args.get("twist", "fuel") not in TWISTS: errs.append(f"unknown twist '{args.get('twist')}'; allowed {TWISTS}")
    if action in ("simulate", "fuel_check", "twist_check") and (ctx.last_result is None or not ctx.last_result.found_solution):
        errs.append(f"{action} needs a successful plan_route first")
    if action == "simulate":
        s = args.get("slip_probability", .2)
        if not isinstance(s, (int, float)) or not 0 <= s <= .6: errs.append("slip_probability must be between 0 and 0.6")
    return errs


# ------------------------------------------------------------------ LLMs
def parse_request(text, n_stops):
    """What a competent reader extracts from the request (used by the simulated LLM as its 'understanding')."""
    t, a = text.lower(), {}
    m = re.search(r"stop (\d)\s+first", t)
    if m: a["first_stop"] = int(m.group(1))
    m = re.search(r"visit stop (\d) then stop (\d)", t)
    if m: a["order"] = [int(m.group(1)), int(m.group(2))]
    av = [n for n in ("mud", "ford") if f"avoid {n}" in t or re.search(rf"avoid (?:\w+ and )?{n}", t)]
    if av: a["avoid_terrain"] = av
    for key, name in (("a*", "astar"), ("ucs", "ucs"), ("bfs", "bfs"), ("greedy", "greedy")):
        if key in t: a["algorithm"] = name
    tw = [k for k, w in (("fuel", "fuel"), ("wind_drift", "wind"), ("rush_hour", "rush hour"), ("traffic", "traffic")) if w in t]
    if tw: a["twists"] = tw
    m = re.search(r"fuel capacity of (\d+)", t)
    if m: a["fuel_capacity"] = int(m.group(1))
    m = re.search(r"slip probability (0?\.\d+)", t)
    return {"plan": a, "simulate": float(m.group(1)) if m else None, "fuel_check": "check the fuel" in t or "fuel is enough" in t or "enough" in t and "fuel" in t,
            "budget": (int(re.search(r"budget of (\d+)", t).group(1)) if re.search(r"budget of (\d+)", t) else None)}
