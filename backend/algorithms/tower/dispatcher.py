"""tower/dispatcher.py - Task 4: the LLM dispatcher with four tools (plan_route, simulate, reschedule, query_risk).

The LLM only writes JSON {"tool": ..., "args": {...}}. Nothing runs before validate_call() has checked the tool name, every
argument and every value against the real instance. Wrong tools and invented values are logged as incidents.
"""
import json, random, re, time
from .settings import ZONES, CORRIDORS, EVENTS
from .simulation import CONFIGS

TOOLS = ["plan_route", "simulate", "reschedule", "query_risk"]

TEST_REQUESTS = [
    ("Deliver stop 3 first, then the rest.", "plan_route"),
    ("Plan the cheapest route but stay off the mud.", "plan_route"),
    ("Is the east corridor risky right now?", "query_risk"),
    ("What is the chance of a delay in the centre if it rains in rush hour?", "query_risk"),
    ("Vehicle V2 broke down at slot 4. Fix the schedule.", "reschedule"),
    ("A storm starts at slot 5. Reschedule what is left.", "reschedule"),
    ("Simulate 3 days with risk-aware costs.", "simulate"),
    ("Plan the safest route and avoid the risky zones.", "plan_route"),
    ("What happens to the schedule if a surge of new orders arrives at slot 3?", "reschedule"),
    ("Which zone is the riskiest in rain during rush hour?", "query_risk"),
]


def tool_specs(tower):
    S = tower.settings; n = len(tower.inst["delivery_stops"]); causes = [c for c in S["risk_causes"]]
    return {
        "plan_route": {"about": "Cheapest delivery route over the numbered stops.", "args": {"first_stop": f"int 1..{n}, optional", "order": f"list of distinct ints 1..{n}, optional (forced opening order)", "avoid_terrain": "list from [mud, ford, grass], optional", "risk_aware": "bool, optional: use risk-aware costs"}},
        "simulate": {"about": "Simulate whole days and report on-time rate, cost and interceptions.", "args": {"config": "one of C0 (OEL planner only), C1 (CSP scheduling), C2 (CSP + risk-aware costs), required", "days": "int 1..5, default 2", "events": "bool, default true"}},
        "reschedule": {"about": "Apply a disruption and schedule the rest of the day again.", "args": {"event": f"one of {list(EVENTS)}, required", "slot": f"int 0..{S['time_slots'] - 1}, required", "vehicle": f"one of {[v['id'] for v in S['vehicles']]}, required only for vehicle_breakdown"}},
        "query_risk": {"about": "Probability of a delivery delay (Bayesian network, exact inference).", "args": {"area": f"one of {ZONES + list(CORRIDORS) + ['all']}, required", "weather": "clear|rain, optional", "rush_hour": "yes|no, optional", "congestion": "low|medium|high, optional", **{c: "yes|no, optional" for c in causes}}},
    }


def system_prompt(tower):
    return ("You are the dispatcher of a delivery control tower. Choose exactly ONE tool for the user's request and answer with JSON only:\n"
            '{"tool": "<name>", "args": {...}}\nNo prose, no markdown. Use only values that exist. If a value is not given, leave the argument out.\n'
            "Tools:\n" + json.dumps(tool_specs(tower), indent=1))


def intent_of(text, tower):
    """A cheap, independent check of what the user wants. It is NOT used to choose the tool, only to catch a wrong choice."""
    t = text.lower()
    if re.search(r"broke|breakdown|out of service|storm|surge|closure|closed|outage|reschedule|fix the schedule", t): return "reschedule"
    if re.search(r"simulate|simulation|\bdays?\b|on-time|baseline", t): return "simulate"
    if re.search(r"risk|chance|probab|delay|congest|rain|rush", t) and not re.search(r"route|avoid|safest|plan", t): return "query_risk"
    if re.search(r"route|stop|first|avoid|plan|cheapest|safest", t): return "plan_route"
    if re.search(r"risk|chance|probab|delay|congest|rain|rush", t): return "query_risk"
    return None


def _num(t):
    m = re.search(r"\b(\d+)\b", t); return int(m.group(1)) if m else None


class SimulatedLLM:
    """Offline stand-in used when no API key is set. It reads the request with regular expressions and makes the usual LLM mistakes
    (wrong tool, invented value) for a fixed share of requests so the validator can be demonstrated. Use a real model for real numbers."""
    name = "simulated (offline)"

    def __init__(self, seed=0, mistake_rate=0.3):
        self.rng = random.Random(seed); self.rate = mistake_rate

    def choose(self, text, tower, feedback=None):
        t = text.lower(); S = tower.settings; n = len(tower.inst["delivery_stops"]); call = None
        if re.search(r"broke|breakdown|out of service", t):
            v = re.search(r"\bv(\d+)\b", t); call = ("reschedule", {"event": "vehicle_breakdown", "slot": (re.search(r"slot (\d+)", t) and int(re.search(r"slot (\d+)", t).group(1))) or 3, "vehicle": f"V{v.group(1)}" if v else "V1"})
        elif re.search(r"storm|rain starts", t): call = ("reschedule", {"event": "storm", "slot": int((re.search(r"slot (\d+)", t) or [0, 4])[1])})
        elif re.search(r"surge|new orders", t): call = ("reschedule", {"event": "surge_orders", "slot": int((re.search(r"slot (\d+)", t) or [0, 3])[1])})
        elif re.search(r"closure|road.*closed", t): call = ("reschedule", {"event": "road_closure", "slot": int((re.search(r"slot (\d+)", t) or [0, 3])[1])})
        elif re.search(r"outage", t): call = ("reschedule", {"event": "depot_outage", "slot": int((re.search(r"slot (\d+)", t) or [0, 3])[1])})
        elif re.search(r"simulat|\bdays?\b", t):
            cfg = "C2" if re.search(r"risk", t) else "C1" if re.search(r"csp|schedul", t) else "C0" if re.search(r"baseline|oel", t) else "C2"
            d = re.search(r"(\d+)\s*days?", t); call = ("simulate", {"config": cfg, "days": int(d.group(1)) if d else 2})
        elif re.search(r"risk|chance|probab|delay|congest|rain|rush", t) and not re.search(r"route|safest|avoid the risky", t):
            area = "all"
            for z in ZONES + list(CORRIDORS):
                if z in t: area = z
            if "riskiest" in t or "which zone" in t: area = "all"
            a = {"area": area}
            if "rain" in t: a["weather"] = "rain"
            if "rush" in t: a["rush_hour"] = "yes"
            call = ("query_risk", a)
        else:
            a = {}; m = re.search(r"stop (\d+) first", t)
            if m: a["first_stop"] = int(m.group(1))
            terr = [x for x in ("mud", "ford", "grass") if re.search(rf"(off|avoid|without|no)\W+(the\W+)?{x}", t)]
            if terr: a["avoid_terrain"] = terr
            if re.search(r"safest|risk", t): a["risk_aware"] = True
            call = ("plan_route", a)
        tool, args = call
        if feedback is None and self.rng.random() < self.rate:           # first attempts go wrong sometimes; a repair prompt gets it right
            kind = self.rng.choice(["wrong_tool", "invented_value"])
            if kind == "wrong_tool": tool, args = {"plan_route": ("simulate", {"config": "C1", "days": 2}), "query_risk": ("plan_route", {"risk_aware": True}), "reschedule": ("query_risk", {"area": "all"}), "simulate": ("plan_route", {})}[tool]
            else:
                if tool == "plan_route": args = {**args, "first_stop": n + 4}
                elif tool == "query_risk": args = {**args, "area": "downtown"}
                elif tool == "reschedule": args = {**args, "slot": S["time_slots"] + 6}
                else: args = {**args, "config": "C3"}
        return json.dumps({"tool": tool, "args": args})


def user_message(text, feedback=None):
    """The user part of the prompt: the request, plus the validator's feedback after a rejected answer."""
    return text if not feedback else f"{text}\n\nYour previous answer was rejected: {feedback}\nAnswer again with corrected JSON only."


class RealLLM:
    def __init__(self, cfg):
        self.cfg = cfg; self.name = f"{cfg['provider']} · {cfg.get('model')}"

    def choose(self, text, tower, feedback=None):
        from ..llm_agent.llm_client import chat_text
        user = user_message(text, feedback)
        return chat_text(self.cfg, system_prompt(tower), user, max_tokens=900)


def get_llm(llm_cfg=None, seed=0):
    from ..llm_agent.llm_client import resolve_config
    cfg = resolve_config(llm_cfg)
    return SimulatedLLM(seed) if cfg["provider"] == "mock" else RealLLM(cfg)


def parse_json(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception: return None


def validate_call(call, tower):
    """Returns (clean_args, issues). Every issue is either an invented value, a wrong type or an unknown name."""
    issues = []
    if not isinstance(call, dict) or call.get("tool") not in TOOLS: return None, [f"unknown tool {call.get('tool') if isinstance(call, dict) else call!r}"]
    tool = call["tool"]; args = call.get("args") or {}; S = tower.settings; n = len(tower.inst["delivery_stops"]); clean = {}
    if not isinstance(args, dict): return None, ["args must be an object"]
    spec = tool_specs(tower)[tool]["args"]
    for k in args:
        if k not in spec: issues.append(f"invented argument '{k}'")
    def isint(x): return isinstance(x, int) and not isinstance(x, bool)
    if tool == "plan_route":
        if "first_stop" in args:
            v = args["first_stop"]
            if isint(v) and 1 <= v <= n: clean["first_stop"] = v
            else: issues.append(f"first_stop {v!r} does not exist (stops are 1..{n})")
        if "order" in args:
            o = args["order"]
            if isinstance(o, list) and o and all(isint(x) and 1 <= x <= n for x in o) and len(set(o)) == len(o): clean["order"] = o
            else: issues.append(f"order {o!r} is not a list of distinct stops 1..{n}")
        if "avoid_terrain" in args:
            a = args["avoid_terrain"]
            if isinstance(a, list) and all(x in ("mud", "ford", "grass") for x in a): clean["avoid_terrain"] = a
            else: issues.append(f"avoid_terrain {a!r} must be a list of mud / ford / grass")
        if "risk_aware" in args:
            if isinstance(args["risk_aware"], bool): clean["risk_aware"] = args["risk_aware"]
            else: issues.append("risk_aware must be true or false")
    elif tool == "simulate":
        c = args.get("config")
        if c in CONFIGS: clean["config"] = c
        else: issues.append(f"config {c!r} is not one of C0, C1, C2")
        if "days" in args:
            d = args["days"]
            if isint(d) and 1 <= d <= 5: clean["days"] = d
            else: issues.append(f"days {d!r} must be 1..5")
        if "events" in args:
            if isinstance(args["events"], bool): clean["events"] = args["events"]
            else: issues.append("events must be true or false")
    elif tool == "reschedule":
        e = args.get("event")
        if e in EVENTS: clean["event"] = e
        else: issues.append(f"event {e!r} is not one of {list(EVENTS)}")
        sl = args.get("slot")
        if isint(sl) and 0 <= sl < S["time_slots"]: clean["slot"] = sl
        else: issues.append(f"slot {sl!r} does not exist (slots are 0..{S['time_slots'] - 1})")
        ids = [v["id"] for v in S["vehicles"]]
        if e == "vehicle_breakdown":
            v = args.get("vehicle")
            if v in ids: clean["vehicle"] = v
            else: issues.append(f"vehicle {v!r} does not exist (fleet: {ids})")
    elif tool == "query_risk":
        a = args.get("area"); allowed = ZONES + list(CORRIDORS) + ["all"]
        if a in allowed: clean["area"] = a
        else: issues.append(f"area {a!r} is not a zone of this city")
        for k, allowed_v in (("weather", ("clear", "rain")), ("rush_hour", ("yes", "no")), ("congestion", ("low", "medium", "high"))):
            if k in args:
                if args[k] in allowed_v: clean[k] = args[k]
                else: issues.append(f"{k} {args[k]!r} must be one of {allowed_v}")
        for c in S["risk_causes"]:
            if c in args:
                if args[c] in ("yes", "no"): clean[c] = args[c]
                else: issues.append(f"{c} must be yes or no")
    return (None if issues else clean), issues


def execute(tower, tool, args):
    return getattr(tower, tool)(**args)


def answer_text(tool, args, res):
    """The wording comes from the tool result only, never from the LLM, so it cannot sound more sure than the numbers are."""
    if tool == "plan_route":
        if not res.get("found"): return "No route exists with these constraints."
        extra = " It differs from the cheapest plain route because of the risk costs." if res.get("changed_vs_plain") and res.get("risk_aware") else ""
        return f"Visit the stops in order {res['order']}: cost {res['cost']} over {res['moves']} moves (cheapest unconstrained route: {res['cheapest_plain_cost']}).{extra}"
    if tool == "simulate":
        m = res["on_time_rate"]; return f"{res['label']} over {res['days']} day(s): on-time rate {m[0]:.0%} (95% CI {m[1]:.0%} to {m[2]:.0%}), cost {res['route_cost'][0]:.0f}, interceptions {res['interceptions'][0]:.1f} per day."
    if tool == "reschedule":
        s = f"{res['detail']}. {res['moved']} parcels moved using {res['method']} ({res['assignments_tried']} assignments, {res['seconds']}s)."
        if res.get("stranded"): s += f" Warning: parcels {res['stranded']} cannot be carried by any remaining vehicle."
        return s
    if tool == "query_risk":
        return f"Delay probability for {res['area']}: {res['p_delay']:.0%} ({res['level']}). Worst zone: {res['worst_zone']} at {res['worst_p']:.0%}."
    return ""


def dispatch(tower, text, llm, expected=None, max_attempts=2, on_event=None, rid=0):
    """on_event(dict) is called at every step (prompt, reply, check, tool, observation) so a page can show the run while it happens."""
    emit = (lambda e: on_event({**e, "rid": rid})) if on_event else (lambda e: None)
    t0 = time.time(); attempts = []; feedback = None; final = None; sysmsg = system_prompt(tower)
    for k in range(max_attempts):
        emit({"event": "prompt", "attempt": k + 1, "retry": k > 0, "system": sysmsg, "user": user_message(text, feedback), "llm": llm.name}); t1 = time.time()
        try: raw = llm.choose(text, tower, feedback)
        except Exception as e: attempts.append({"raw": "", "error": str(e), "issues": [str(e)]}); emit({"event": "reply", "attempt": k + 1, "raw": "", "error": str(e), "ms": int((time.time() - t1) * 1000)}); emit({"event": "check", "attempt": k + 1, "ok": False, "issues": [str(e)]}); break
        emit({"event": "reply", "attempt": k + 1, "raw": raw, "ms": int((time.time() - t1) * 1000)})
        call = parse_json(raw); problems = []; clean = None
        if call is None: problems.append("the reply was not valid JSON")
        else:
            clean, problems = validate_call(call, tower)
            intent = intent_of(text, tower)
            if not problems and intent and intent != call["tool"]: problems.append(f"the request looks like '{intent}' but you chose '{call['tool']}'")
        attempts.append({"raw": raw, "call": call, "issues": problems}); emit({"event": "check", "attempt": k + 1, "ok": not problems, "issues": problems})
        if not problems: final = (call["tool"], clean); emit({"event": "tool", "tool": call["tool"], "args": clean}); break
        feedback = "; ".join(problems)
    incidents = []
    for a in attempts:
        for i in a["issues"]:
            kind = "invalid_json" if "JSON" in i else "wrong_tool" if "looks like" in i or "unknown tool" in i else "invented_value"
            incidents.append({"kind": kind, "text": i})
    out = {"request": text, "expected_tool": expected, "attempts": attempts, "incidents": incidents, "llm": llm.name, "seconds": round(time.time() - t0, 2)}
    if final:
        tool, args = final; res = execute(tower, tool, args); emit({"event": "observation", "tool": tool, "result": res, "answer": answer_text(tool, args, res)})
        out.update({"tool": tool, "args": args, "executed": True, "result": res, "answer": answer_text(tool, args, res), "wrong_final": bool(expected and tool != expected)})
    else:
        out.update({"tool": None, "args": None, "executed": False, "result": None, "answer": "I could not turn this into a safe tool call, so nothing was executed. " + (attempts[-1]["issues"][0] if attempts and attempts[-1]["issues"] else ""), "wrong_final": False})
    return out


def run_suite(tower, llm, requests=None, on_event=None):
    reqs = list(requests or TEST_REQUESTS); rows = []
    for i, (t, g) in enumerate(reqs):
        if on_event: on_event({"event": "request", "i": i, "n": len(reqs), "text": t, "expected": g})
        r = dispatch(tower, t, llm, g, on_event=on_event, rid=i); rows.append(r)
        if on_event: on_event({"event": "request_done", "i": i, "n": len(reqs), "row": r, "running": _suite_summary(rows, llm)})
    return _suite_summary(rows, llm, with_rows=True)


def _suite_summary(rows, llm, with_rows=False):
    kinds = {}
    for r in rows:
        for i in r["incidents"]: kinds[i["kind"]] = kinds.get(i["kind"], 0) + 1
    out = {"incidents": kinds, "requests": len(rows), "executed": sum(1 for r in rows if r["executed"]), "blocked": sum(1 for r in rows if not r["executed"]),
           "first_try_correct": sum(1 for r in rows if r["attempts"] and not r["attempts"][0]["issues"]), "wrong_final": sum(1 for r in rows if r["wrong_final"]), "llm": llm.name}
    if with_rows: out["rows"] = rows
    return out
