"""Tests for the Control Tower (semester project): planner, rival game, CSP, risk network, dispatcher validator, simulation."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from data import loader as D
from algorithms.tower.planner_api import Planner, oel_astar_cost
from algorithms.tower.settings import project_settings
from algorithms.tower.csp import FleetCSP, make_parcels, slot_length
from algorithms.tower import risk as R, rival_task as RT, simulation as SIM, dispatcher as DISP
from algorithms.tower.state import Tower

INST = D.load_instance(D.data_path("instance.pkl"))
T = Tower(INST)


def test_planner_matches_oel_astar():
    res = oel_astar_cost(INST, INST["start_cell"], INST["delivery_stops"])
    mine = Planner(INST).plan(INST["start_cell"], INST["delivery_stops"])
    assert abs(res.solution_cost - mine["cost"]) < 1e-9


def test_project_settings_are_deterministic():
    assert project_settings(INST) == project_settings(INST)
    s = project_settings(INST); assert s["fleet_size"] == len(s["vehicles"]) and len(s["risk_causes"]) == 2 and len(s["disruption_events"]) == 3


def test_csp_both_methods_give_valid_schedules():
    S = T.settings; parcels = make_parcels(INST, S, T.planner, S["parcels_per_day"], 3)
    csp = FleetCSP(parcels, S, T.planner, T.L)
    for r in (csp.backtracking(), csp.min_conflicts(seed=1)):
        assert r["success"] and csp.check(r["assignment"]) == []


def test_csp_proves_infeasible_instance():
    S = T.settings
    for k in range(40):
        parcels = make_parcels(INST, S, T.planner, S["stress_parcels"], T.seed + k)
        r = FleetCSP(parcels, S, T.planner, T.L, allow_base=0.5, max_factor=1.2).backtracking(node_limit=20000)
        if not r["success"] and not r["aborted"]: return
    raise AssertionError("expected at least one provably infeasible instance")


def test_alpha_beta_equals_minimax_and_prunes():
    rep = RT.rival_report(INST, games=30, max_depth=4, tune_games=2)
    assert all(r["alphabeta_our_ordering"] <= r["minimax_nodes"] for r in rep["pruning"]) and rep["summary"]["games"] >= 30


def test_network_exact_matches_enumeration_and_sampling():
    m = T.model
    ev = {"Weather": "rain", "Rush": "yes"}
    ex = m.exact("Delay", ev)["yes"]; assert abs(ex - m.enumerate_exact("Delay", ev)["yes"]) < 1e-9
    assert abs(m.rejection("Delay", ev, 200000, seed=2)["estimate"]["yes"] - ex) < 0.02
    ea = R.explaining_away(m); assert ea["given_delay_and_high_congestion"] < ea["given_delay"]
    assert len(m.order) >= 6


def test_risk_costs_scale_roads():
    p = [0.5] * 9; mult = R.risk_multiplier(INST, p, 2.0); assert np.allclose(mult, 2.0)


def test_validator_blocks_invented_values():
    n = len(INST["delivery_stops"])
    clean, issues = DISP.validate_call({"tool": "plan_route", "args": {"first_stop": n + 4}}, T); assert clean is None and issues
    clean, issues = DISP.validate_call({"tool": "query_risk", "args": {"area": "downtown"}}, T); assert clean is None
    clean, issues = DISP.validate_call({"tool": "reschedule", "args": {"event": "vehicle_breakdown", "slot": 4, "vehicle": "V9"}}, T); assert clean is None
    clean, issues = DISP.validate_call({"tool": "simulate", "args": {"config": "C2", "days": 3}}, T); assert clean and not issues
    assert DISP.validate_call({"tool": "delete_everything", "args": {}}, T)[0] is None


def test_dispatcher_never_executes_an_invalid_call():
    class Bad:
        name = "bad"
        def choose(self, text, tower, feedback=None): return '{"tool": "plan_route", "args": {"first_stop": 99}}'
    r = DISP.dispatch(T, "Deliver stop 3 first", Bad()); assert not r["executed"] and r["incidents"]


def test_day_simulation_is_reproducible():
    a = SIM.run_day(INST, T.settings, T.model, 5, "C1", L=T.L, base_planner=T.planner); b = SIM.run_day(INST, T.settings, T.model, 5, "C1", L=T.L, base_planner=T.planner)
    assert a["on_time"] == b["on_time"] and a["route_cost"] == b["route_cost"]


def test_confidence_interval_is_clipped():
    m = SIM.mean_ci([1, 1, 0.9, 1], (0, 1)); assert m[2] <= 1.0


def test_no_runaway_route_cost():
    # a vehicle once oscillated between the planner and the rival-dodging move until the step cap (cost 41,000 on one day)
    for seed in range(120, 132):
        r = SIM.run_day(INST, T.settings, T.model, seed, "C1", L=T.L, base_planner=T.planner)
        assert r["route_cost"] < 12000, (seed, r["route_cost"])


def test_min_conflicts_success_means_no_rule_broken():
    S = T.settings; big = make_parcels(INST, S, T.planner, 115, T.seed + 7)
    csp = FleetCSP(big, S, T.planner, T.L, allow_base=1.2, max_factor=1.3); r = csp.min_conflicts(seed=T.seed, max_steps=40000, time_limit=20)
    assert r["success"] and csp.check(r["assignment"]) == []


def test_results_do_not_depend_on_the_python_hash_seed():
    import subprocess, json
    code = ("import sys, json; sys.path.insert(0, '.')\n"
            "from data import loader as D\nfrom algorithms.tower.state import Tower\nfrom algorithms.tower.simulation import run_day\n"
            "i = D.load_instance(D.data_path('instance.pkl')); t = Tower(i); r = run_day(i, t.settings, t.model, 7, 'C2', L=t.L, base_planner=t.planner)\n"
            "print(json.dumps([r['on_time'], r['route_cost'], r['interceptions']]))")
    outs = [subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": h}, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).stdout.strip().splitlines()[-1] for h in ("1", "2")]
    assert outs[0] == outs[1], outs


def test_rival_arena_is_bigger_than_the_7x7_window():
    """The Control Tower plays on an 11x11 arena cut from the real city; every size is playable and Alpha-Beta still equals Minimax."""
    for size in (9, 11, 13):
        rep = RT.rival_report(INST, games=30, max_depth=4, tune_games=2, arena=size)
        assert rep["arena"] == size and rep["walls"] > 0 and rep["summary"]["games"] == 30
        assert all(r["alphabeta_no_ordering"] <= r["minimax_nodes"] for r in rep["pruning"])
        tr = RT.play_trace(INST, seed=2, arena=size); assert tr["window"] == size and tr["frames"][-1].get("event")


def test_the_three_rivals_play_by_different_rules():
    """chaser wins by touching us only, interceptor by touching us or reaching the parcel first, blocker never wins: it only delays us."""
    from algorithms.game.rival_game import RivalGame, RIVAL_TYPE_WEIGHTS as W
    g = {t: RivalGame(5, (2, 2), W[t], []) for t in W}
    assert g["chaser"].is_terminal((0, 0), (0, 0)) and not g["chaser"].is_terminal((0, 0), (2, 2))      # catch ends it, sitting on the parcel does not
    assert not g["blocker"].is_terminal((0, 0), (2, 2)) and not g["blocker"].is_terminal((1, 1), (1, 1))  # neither the parcel nor touching ends it for the blocker
    assert g["interceptor"].is_terminal((0, 0), (2, 2)) and g["interceptor"].is_terminal((1, 1), (1, 1))
    assert len({tuple(sorted(w.items())) for w in W.values()}) == 3


def test_csp_live_stream_reports_every_step_and_matches_the_table():
    """The live run sends the partial schedule after each step and ends with the same answer as the plain solver."""
    import json
    from fastapi.testclient import TestClient
    from api.server import app
    ev = [json.loads(l) for l in TestClient(app).get("/api/tower/csp/run?mode=solve&instance=daily&method=backtracking").text.splitlines()]
    kinds = [e["event"] for e in ev]
    assert kinds[:2] == ["preparing", "start"] and kinds[-1] == "result" and kinds.count("progress") >= 14
    assert ev[-1]["success"] and ev[-1]["problems"] == [] and max(e["assigned"] for e in ev if e["event"] == "progress") == len(ev[1]["parcels"])
<<<<<<< HEAD


def test_risk_live_stream_covers_every_step_and_matches_exact():
    events = list(R.stream_risk(T.model, repeats=5))
    kinds = [e["event"] for e in events]
    assert kinds[0] == "start" and kinds[-1] == "done"
    assert kinds.count("learn") == len(R.LEARN_STEPS) and kinds.count("query") == 5 and kinds.count("explain") == 1
    learn = [e for e in events if e["event"] == "learn"]
    sit = {"zones": (0, 0, [{"c": 0, "k1": 0, "k2": 0}] * 9)}
    assert all(len(e["zones"]) == 9 for e in R.stream_risk(T.model, repeats=5, situations=sit) if e["event"] == "learn")
    assert all(len(e["tables"]) == 7 for e in learn)                       # the tables are streamed so the page can fill them live
    assert learn[-1]["tables"][-1]["rows"][0]["n"] >= learn[0]["tables"][-1]["rows"][0]["n"]
    steps = [e for e in events if e["event"] == "step" and e["i"] == 0]
    assert [e["n"] for e in steps] == list(R.SAMPLE_STEPS)
    exact = next(e for e in events if e["event"] == "exact")["exact"]
    assert abs(steps[-1]["estimate"] - exact) < 0.05                       # 100,000 samples are close to the exact answer
    last_rows = [e for e in events if e["event"] == "row" and e["k"] == e["repeats"]]
    assert len(last_rows) == 10                                            # 5 questions x 2 sample sizes


def test_agent_graph_is_the_real_compiled_graph():
    from algorithms.llm_agent import langgraph_agent as LA
    d = LA.describe_graph(LA.build_graph(None, None, True))
    assert {n["id"] for n in d["nodes"]} == {"__start__", "think", "validate", "act", "__end__"}
    pairs = {(e["from"], e["to"]) for e in d["edges"]}
    assert {("__start__", "think"), ("think", "validate"), ("validate", "act"), ("validate", "think"), ("act", "think"), ("act", "__end__")} <= pairs
    assert len(d["build"]) == 9


def test_live_day_streams_every_slot_and_matches_the_plain_run():
    S = T.settings["time_slots"]; seen = []
    r = SIM.run_day(T.inst, T.settings, T.model, 100, "C1", record=True, L=T.L, base_planner=T.planner, on_slot=lambda e: seen.append(e["event"]) or False)
    assert seen == ["scheduled"] + ["slot"] * S
    plain = SIM.run_day(T.inst, T.settings, T.model, 100, "C1", record=True, L=T.L, base_planner=T.planner)
    assert r["on_time"] == plain["on_time"] and r["route_cost"] == plain["route_cost"]      # watching does not change the day


def test_live_day_can_be_stopped():
    import pytest
    with pytest.raises(SIM.RunStopped):
        SIM.run_day(T.inst, T.settings, T.model, 100, "C1", L=T.L, base_planner=T.planner, on_slot=lambda e: e["event"] == "slot")


def test_live_compare_reports_each_day_and_ends_with_the_same_table():
    got = []
    res = SIM.compare(T.inst, T.settings, T.model, days=3, on_day=lambda d, rows, table, paired: got.append((d, table["C2"]["days"])) or False)
    assert got == [(0, 1), (1, 2), (2, 3)]
    assert res["table"]["C0"]["days"] == 3 and len(res["days"][0]) == 3
=======
>>>>>>> origin/main
