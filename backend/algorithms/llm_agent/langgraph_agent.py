"""llm_agent/langgraph_agent.py - THE WHOLE LLM DISPATCHER IN ONE FILE (read it top to bottom).

    START -> think -> validate -> act -> think -> ... -> final_answer -> END
             (LLM)    (checker)   (Python tool)

  1. STATE    what travels through the graph (the trace of Thought / Action / Observation).
  2. NODES    think = ask the LLM for the next tool call | validate = check that call | act = run the real Python tool.
  3. PROMPT   the exact text the LLM receives: system prompt (built from the tool list) + user message (request + trace).
  4. TOOLS    the tools, each described by a Pydantic model; BIND = the models are turned into the tool list inside the prompt.
  5. GRAPH    LangGraph wiring of the nodes + run_request (one request = one run).

The LLM never computes anything: it only writes JSON {"thought", "action", "args"}. Python checks it and runs the tool (A*, simulator ...).
"""
import json
import random
from typing import Literal, Optional, TypedDict, get_args

import numpy as np
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from algorithms.search import DeliveryProblem, run_algorithm, simulate_execution
from algorithms.world.terrain import TERRAIN_NAMES
from .llm_client import LLMError
from .validator import normalize_args, validate_call


# =====================================================================================================================
# 1. STATE - the data every node reads and writes
# =====================================================================================================================
class AgentState(TypedDict, total=False):
    request: str          # the dispatcher sentence from the user
    level: int            # difficulty level of the request (1..)
    trace: list           # every step so far: thought, action, args, observation
    pending: dict         # the tool call the LLM just proposed {"thought", "action", "args"}
    feedback: str         # validator message sent back to the LLM so it can fix its call
    retries: int          # how many times the validator rejected a call
    step: int             # number of LLM calls so far
    route: str            # where the graph goes next: act | think | abort | end
    tool_calls: int       # tools really executed
    invalid: list         # every rejected call with its errors
    done: bool            # final_answer reached
    answer: dict          # the final_answer arguments
    llm_error: str        # bad key / rate limit / network problem


# =====================================================================================================================
# 2. NODES - think -> validate -> act
# =====================================================================================================================
def make_nodes(llm, ctx, use_validation=True, max_steps=7):
    def think(s):
        """Ask the LLM for the next tool call (JSON)."""
        try: d = llm.next(s["trace"], s.get("feedback", ""))
        except LLMError as e:                                  # bad key / rate limit / network: stop cleanly and say why
            return {"pending": {"thought": f"LLM error: {e}", "action": "final_answer", "args": {"summary": "llm error", "within_budget": None}}, "step": s["step"] + 1, "feedback": "", "llm_error": str(e)}
        return {"pending": d, "step": s["step"] + 1, "feedback": ""}

    def validate(s):
        """Check the proposed call BEFORE it runs: known tool, known arguments, real stops, request constraints not ignored."""
        d = s["pending"]; args, notes = normalize_args(d.get("action"), d.get("args") or {}, s["request"])
        if use_validation and notes: d = {**d, "args": args, "thought": (d.get("thought", "") + "  [auto-corrected: " + "; ".join(notes) + "]").strip()}
        if not use_validation: return {"route": "act"}
        errs = validate_call(ctx, d.get("action"), args, s["request"])
        if not errs: return {"route": "act", "pending": d}
        entry = {"step": s["step"], "thought": d.get("thought", ""), "action": d.get("action"), "args": args,
                 "observation": "VALIDATION REJECTED: " + "; ".join(errs), "data": None, "rejected": True}
        inv = s["invalid"] + [{"action": d.get("action"), "errors": errs}]
        if s["retries"] >= 2: return {"route": "abort", "trace": s["trace"] + [entry], "invalid": inv}
        return {"route": "think", "feedback": "; ".join(errs), "retries": s["retries"] + 1, "trace": s["trace"] + [entry], "invalid": inv}

    def act(s):
        """Run the real Python tool and store its result as the Observation."""
        d = s["pending"]; action, args = d.get("action"), d.get("args") or {}
        entry = {"step": s["step"], "thought": d.get("thought", ""), "action": action, "args": args, "data": None}
        if action == "final_answer":
            entry["observation"] = "final answer"; return {"trace": s["trace"] + [entry], "done": True, "answer": args, "route": "end"}
        try:
            data = run_tool(ctx, action, args); entry["data"] = data; entry["observation"] = json.dumps(data)
            if any(t.get("action") == action and t.get("args") == args and not t.get("rejected") for t in s["trace"]):
                entry["observation"] += "  HINT: this exact call already ran and gave the same result. Do not repeat it: call final_answer and explain the result to the user."
            elif isinstance(data, dict) and data.get("found") is False:
                entry["observation"] += "  HINT: no plan exists for these constraints. Do not retry the same call: call final_answer and say it is impossible and why."
        except Exception as e:
            entry["observation"] = f"Error: {type(e).__name__}: {e}"
        route = "end" if s["step"] >= max_steps else "think"
        return {"trace": s["trace"] + [entry], "tool_calls": s["tool_calls"] + 1, "route": route}

    return think, validate, act


# =====================================================================================================================
# 3. PROMPT - exactly what the LLM reads
# =====================================================================================================================
def system_prompt():
    """System prompt. The tool list inside it is generated from the Pydantic models of section 4 (see tool_list_text)."""
    return ("You are a delivery dispatcher. Reply with ONE JSON object and nothing else: {\"thought\":str,\"action\":str,\"args\":object}.\n"
            "Tools you may call:\n" + tool_list_text() + "\n"
            "Stops are numbered from 1. "
            "Call plan_route first (copy every constraint of the request into its arguments), then other tools only if the request needs them, then final_answer. "
            "Write algorithm as exactly astar, ucs, bfs or greedy (A* is astar). Only set twists the request names. "
            "If an observation says found=false, relaxed=true or repeats an earlier one, do not repeat the call: give final_answer and explain it. "
            "If the request names a budget and the plan cost is known, set within_budget to true/false in final_answer.")


def user_message(n_stops, request, trace, feedback):
    """User message of every turn: the instance size, the request, all earlier Action / Observation lines and the validator feedback (if any)."""
    history = "\n".join(f"Action: {t['action']} {json.dumps(t['args'])}\nObservation: {str(t['observation'])[:600]}" for t in trace)
    return (f"The instance has {n_stops} stops.\nRequest: {request}\n{history}\n"
            + (f"Validator feedback (fix your arguments): {feedback}\n" if feedback else "") + "Next JSON:")


# =====================================================================================================================
# 4. TOOLS + BIND - every tool is a Pydantic model (its arguments) + a Python function (its work)
# =====================================================================================================================
Algo = Literal["astar", "ucs", "bfs", "greedy"]
Terrain = Literal["road", "grass", "mud", "ford"]
Twist = Literal["fuel", "wind_drift", "rush_hour", "traffic"]      # fuel + wind_drift (assigned), rush_hour (optional), traffic (our own third twist)
ALGOS, TWISTS = list(get_args(Algo)), list(get_args(Twist))


class PlanRoute(BaseModel):
    """Plan the delivery route with a search algorithm. Copy every constraint of the request into the arguments."""
    algorithm: Algo = "astar"
    first_stop: Optional[int] = None             # deliver this stop first (1-based)
    order: Optional[list[int]] = None            # deliver these stops in this order (1-based)
    avoid_terrain: Optional[list[Terrain]] = None
    twists: Optional[list[Twist]] = None
    fuel_capacity: Optional[int] = None


class Simulate(BaseModel):
    """Drive the planned route in the world with random slips; the agent replans after every slip."""
    slip_probability: float = 0.2


class FuelCheck(BaseModel):
    """Twist tool: replay the last plan and report whether the fuel is enough."""


class TwistCheck(BaseModel):
    """Twist tool: replay the last plan with one twist switched on and report its facts."""
    twist: Twist = "fuel"


class FinalAnswer(BaseModel):
    """Finish: short summary; within_budget only if the request names a budget."""
    summary: str
    within_budget: Optional[bool] = None


# BIND: this one dictionary is the single source of truth -> the prompt (tool_list_text) and the validator (TOOLS) are both built from it.
TOOL_MODELS = {"plan_route": PlanRoute, "simulate": Simulate, "fuel_check": FuelCheck, "twist_check": TwistCheck, "final_answer": FinalAnswer}
TOOLS = {name: set(model.model_fields) for name, model in TOOL_MODELS.items()}        # allowed argument names per tool (used by validator.py)


def _type_text(p, defs):
    if "$ref" in p: return _type_text(defs[p["$ref"].split("/")[-1]], defs)
    if "enum" in p: return "|".join(map(str, p["enum"]))
    if "anyOf" in p: return "|".join(_type_text(x, defs) for x in p["anyOf"] if x.get("type") != "null")
    if p.get("type") == "array": return "[" + _type_text(p.get("items", {}), defs) + "]"
    return {"integer": "int", "number": "float", "boolean": "bool", "string": "str"}.get(p.get("type"), p.get("type") or "any")


def tool_list_text():
    """BIND: turn the Pydantic models into the lines the LLM reads, e.g.  - simulate(slip_probability: float): Drive the planned route ..."""
    lines = []
    for name, model in TOOL_MODELS.items():
        sch = model.model_json_schema(); defs = sch.get("$defs", {})
        args = ", ".join(f"{k}: {_type_text(v, defs)}" for k, v in sch.get("properties", {}).items())
        lines.append(f"- {name}({args}): {(model.__doc__ or '').strip()}")
    return "\n".join(lines)


ALGOS_MAP = {a: a for a in ALGOS}
_PLAN_CACHE = {}


# ------------------------------------------------------------------ the tool functions (plain Python - this is where the real work happens)
class Context:
    def __init__(self, instance, seed=0):
        self.instance, self.rng = instance, random.Random(seed)
        self.last_args, self.last_problem, self.last_result, self.sim_done, self.fuel_done = None, None, None, False, False

    @property
    def n_stops(self):
        return len(self.instance["delivery_stops"])


def _constraints(ctx, args):
    stops = [tuple(s) for s in ctx.instance["delivery_stops"]]
    order = [stops[i - 1] for i in (args.get("order") or ([args["first_stop"]] if args.get("first_stop") else []))]
    cons = {"order": order, "forbidden_codes": set() if args.get("soft_avoid") else {TERRAIN_NAMES[t] for t in (args.get("avoid_terrain") or [])}}   # soft_avoid: the hard ban was impossible, see _soft_avoid_plan
    if args.get("fuel_capacity"): cons["fuel_capacity"] = int(args["fuel_capacity"])
    return cons


def stops_idx(ctx, cell):
    return [tuple(x) for x in ctx.instance["delivery_stops"]].index(cell) + 1


def tool_plan_route(ctx, algorithm="astar", first_stop=None, order=None, avoid_terrain=None, twists=None, fuel_capacity=None):
    args = dict(algorithm=algorithm, first_stop=first_stop, order=order, avoid_terrain=avoid_terrain, twists=twists, fuel_capacity=fuel_capacity)
    inst = ctx.instance; key = (np.asarray(inst["terrain_grid"]).tobytes(), tuple(inst["start_cell"]), tuple(map(tuple, inst["delivery_stops"])), repr(sorted(args.items(), key=lambda kv: kv[0])), repr(inst.get("twists", {}).get("fuel", {}).get("capacity")))
    if key in _PLAN_CACHE: problem, res = _PLAN_CACHE[key]              # the evaluation repeats the same request many times: plan it once (a planner is deterministic)
    else:
        problem = DeliveryProblem(inst, twists=twists or (), constraints=_constraints(ctx, args))
        res = run_algorithm(problem, ALGOS_MAP[algorithm], "ours") if algorithm in ("astar", "greedy") else run_algorithm(problem, ALGOS_MAP[algorithm])
        _PLAN_CACHE[key] = (problem, res)
    ctx.last_args, ctx.last_problem, ctx.last_result = args, problem, res
    if not res.found_solution and args.get("avoid_terrain"):
        soft = _soft_avoid_plan(ctx, args, algorithm, twists)
        if soft: return soft
    if not res.found_solution:
        return {"found": False, "message": "no feasible route under these constraints"}
    state, order_seen = problem.get_start_state(), []
    for a in res.action_list:
        nxt = {x: st for x, st, _ in problem.get_successors(state)}[a]
        for cell in nxt[2] - state[2]: order_seen.append(stops_idx(ctx, cell))
        state = nxt
    return {"found": True, "cost": float(res.solution_cost), "moves": len(res.action_list), "nodes_expanded": res.nodes_expanded,
            "delivery_order": order_seen, "algorithm": algorithm}


def _soft_avoid_plan(ctx, args, algorithm, twists, penalty=30.0):
    """'Avoid X' as a HARD ban can make a map impossible (here: every stop lies behind mud). Then plan again with X made very expensive (x30) instead of forbidden,
    so the route uses as little of X as possible, and tell the LLM plainly that the hard ban is impossible. The reported cost is the REAL cost."""
    inst = ctx.instance; names = set(args.get("avoid_terrain") or []); codes = {TERRAIN_NAMES[n] for n in names if n in TERRAIN_NAMES}
    costs = {int(k): v for k, v in inst["terrain_costs"].items()}
    soft_inst = dict(inst, terrain_costs={k: (v * penalty if k in codes else v) for k, v in costs.items()})
    cons = _constraints(ctx, dict(args, avoid_terrain=[]))
    soft = DeliveryProblem(soft_inst, twists=twists or (), constraints=cons)
    res = run_algorithm(soft, ALGOS_MAP[args["algorithm"]], "ours") if args["algorithm"] in ("astar", "greedy") else run_algorithm(soft, ALGOS_MAP[args["algorithm"]])
    if not res.found_solution: return None
    real = DeliveryProblem(inst, twists=twists or (), constraints=cons); state = real.get_start_state(); cost = 0.0; avoided_cells = 0; order_seen = []
    grid = np.asarray(inst["terrain_grid"])
    for a in res.action_list:
        nxt = {x: (st, c) for x, st, c in real.get_successors(state)}[a]; cost += float(nxt[1])
        for cell in nxt[0][2] - state[2]: order_seen.append(stops_idx(ctx, cell))
        state = nxt[0]; avoided_cells += int(int(grid[state[0], state[1]]) in codes)
    res.solution_cost = cost                                  # the REAL cost, not the penalised one used for the search
    ctx.last_args, ctx.last_problem, ctx.last_result = dict(args, soft_avoid=True), real, res
    return {"found": True, "relaxed": True, "cost": cost, "moves": len(res.action_list), "nodes_expanded": res.nodes_expanded, "delivery_order": order_seen, "algorithm": args["algorithm"],
            "message": f"avoiding {sorted(names)} completely is impossible on this map (the stops cannot be reached without it). This route uses the least possible: {avoided_cells} cell(s) of it.",
            "cells_of_avoided_terrain": avoided_cells}


def tool_simulate(ctx, slip_probability=0.2):
    """Steps the world with slips and replans after every slip (fuel and rush hour apply when those twists are on)."""
    if ctx.last_result is None or not ctx.last_result.found_solution: raise RuntimeError("simulate needs a successful plan_route first")
    r = simulate_execution(ctx.instance, twists=tuple(ctx.last_problem.twists), constraints=_constraints(ctx, ctx.last_args), slip=slip_probability, rng=ctx.rng, algorithm=ALGOS_MAP[ctx.last_args["algorithm"]])
    if r is None: return {"completed": False, "cost": 0, "slips": 0, "replans": 0}
    return {k: r[k] for k in ("completed", "cost", "slips", "replans", "steps") if k in r}


def tool_fuel_check(ctx):
    """Twist tool (fuel limit with charging stations): replays the last plan and reports the fuel profile."""
    if ctx.last_result is None or not ctx.last_result.found_solution: raise RuntimeError("fuel_check needs a successful plan_route first")
    q = DeliveryProblem(ctx.instance, twists=set(ctx.last_problem.twists) | {"fuel"}, constraints=_constraints(ctx, ctx.last_args)); state = q.get_start_state()
    minimum, stations = state[3], 0
    for a in ctx.last_result.action_list:
        nxt = {x: (s, c) for x, s, c in q.get_successors(state)}
        if a not in nxt: return {"enough_fuel": False, "capacity": q.capacity, "failed_at_step": ctx.last_result.action_list.index(a)}
        state = nxt[a][0]; minimum = min(minimum, state[3]); stations += (state[0], state[1]) in q.stations
    return {"enough_fuel": True, "capacity": q.capacity, "minimum_fuel_left": minimum, "charging_stops": stations}


def tool_twist_check(ctx, twist="fuel"):
    """Custom tool tied to a twist: replays the last plan with that twist switched on and reports the twist-specific facts (fuel profile, headwind moves + extra cost, moves during rush hour, traffic paid)."""
    if twist == "fuel": return tool_fuel_check(ctx)
    if ctx.last_result is None or not ctx.last_result.found_solution: raise RuntimeError("twist_check needs a successful plan_route first")
    q = DeliveryProblem(ctx.instance, twists=set(ctx.last_problem.twists) | {twist}, constraints=_constraints(ctx, ctx.last_args)); state = q.get_start_state()
    rush_moves, traffic_paid, headwind, feasible = 0, 0, 0, True
    for a in ctx.last_result.action_list:
        nxt = {x: (st, c) for x, st, c in q.get_successors(state)}
        if a not in nxt: feasible = False; break
        cell = nxt[a][0][:2]; headwind += bool(q.wind_on and a == q.headwind_move)
        rush_moves += bool(q.rush_on and state[4] < q.rush_len and int(q.grid[state[0], state[1]]) == q.road_code)
        traffic_paid += q.traffic[cell[0]][cell[1]] if q.traffic_on else 0; state = nxt[a][0]
    out = {"twist": twist, "feasible": feasible}
    if twist == "wind_drift": out.update(headwind_moves=headwind, headwind_extra_cost=headwind * q.headwind_extra, wind=q.wind_dir, drift_prob=q.drift_prob)
    elif twist == "rush_hour": out["moves_during_rush"] = rush_moves
    elif twist == "traffic": out["traffic_cost_paid"] = traffic_paid
    else: out["note"] = f"'{twist}' is not one of our twists (fuel, wind_drift, rush_hour, traffic)"
    return out


def run_tool(ctx, action, args):
    if action == "plan_route": return tool_plan_route(ctx, **args)
    if action == "simulate": ctx.sim_done = True; return tool_simulate(ctx, **args)
    if action == "fuel_check": ctx.fuel_done = True; return tool_fuel_check(ctx, **args)
    if action == "twist_check":
        if args.get("twist", "fuel") == "fuel": ctx.fuel_done = True
        return tool_twist_check(ctx, **args)
    raise KeyError(f"unknown tool '{action}'")


# =====================================================================================================================
# 5. GRAPH - wire the nodes together and run one request
# =====================================================================================================================
def build_graph(llm, ctx, use_validation=True, max_steps=7):
    think, validate, act = make_nodes(llm, ctx, use_validation, max_steps)
    g = StateGraph(AgentState)
    g.add_node("think", think); g.add_node("validate", validate); g.add_node("act", act)
    g.add_edge(START, "think"); g.add_edge("think", "validate")
    g.add_conditional_edges("validate", lambda s: s["route"], {"act": "act", "think": "think", "abort": END})
    g.add_conditional_edges("act", lambda s: s["route"], {"think": "think", "end": END})
    return g.compile()


def run_request(instance, req, llm, use_validation, seed=0):
    rid, level, text, truth = req; ctx = Context(instance, seed); llm.start(level, text, ctx.n_stops)
    graph = build_graph(llm, ctx, use_validation)
    final = graph.invoke({"request": text, "level": level, "trace": [], "retries": 0, "step": 0, "tool_calls": 0, "invalid": [], "feedback": ""}, {"recursion_limit": 40})
    return ctx, final


# =====================================================================================================================
# 6. THE REAL GRAPH - what build_graph produced, read back from the compiled LangGraph object (shown on the LLM Agent page)
# =====================================================================================================================
BUILD_STEPS = [
    {"code": "g = StateGraph(AgentState)", "note": "an empty graph whose state is the AgentState dictionary"},
    {"code": 'g.add_node("think", think)', "note": "node: ask the LLM for the next tool call"},
    {"code": 'g.add_node("validate", validate)', "note": "node: check the call before it runs"},
    {"code": 'g.add_node("act", act)', "note": "node: run the real Python tool"},
    {"code": 'g.add_edge(START, "think")', "note": "the run starts at think"},
    {"code": 'g.add_edge("think", "validate")', "note": "every LLM call is checked"},
    {"code": 'g.add_conditional_edges("validate", route, {"act", "think", "abort": END})', "note": "valid: act. Rejected: back to think. Rejected 3 times: stop"},
    {"code": 'g.add_conditional_edges("act", route, {"think", "end": END})', "note": "after a tool: think again, or end on final_answer"},
    {"code": "graph = g.compile()", "note": "LangGraph checks the wiring and returns the runnable graph"},
]


def describe_graph(graph):
    """Nodes and edges of the compiled graph (graph.get_graph()), plus its Mermaid text. Conditional edges carry the route name as label."""
    g = graph.get_graph()
    nodes = [{"id": k, "name": getattr(v, "name", k)} for k, v in g.nodes.items()]
    edges = [{"from": e.source, "to": e.target, "conditional": bool(getattr(e, "conditional", False)), "label": (e.data if isinstance(getattr(e, "data", None), str) else None)} for e in g.edges]
    try: mermaid = g.draw_mermaid()
    except Exception: mermaid = None
    return {"nodes": nodes, "edges": edges, "mermaid": mermaid, "build": BUILD_STEPS, "state_fields": list(AgentState.__annotations__)}
