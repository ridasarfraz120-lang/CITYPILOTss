"""Quick correctness checks:  python -m pytest -q   (or: python tests/test_core.py)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import loader as D
from map import city_generator as M
from algorithms import search as S, game as G, llm_agent as L


def test_astar_equals_ucs_cost():
    inst = D.load_instance(); p = S.DeliveryProblem(inst)
    assert abs(S.a_star_search(p).solution_cost - S.uniform_cost_search(p).solution_cost) < 1e-9


def test_heuristics_admissible_on_city():
    city = M.generate_city_instance([("A", "1"), ("B", "2"), ("C", "3")], size=12, n_stops=4, seed=5); p = S.DeliveryProblem(city)
    opt = S.uniform_cost_search(p).solution_cost
    for h in (S.h_ours, S.h_mst_with_agent, S.h_nearest, S.h_farthest):
        assert h(p, p.get_start_state()) <= opt + 1e-9


def test_alphabeta_equals_minimax():
    g = G.RivalGame(7, (3, 3), {"race_lead": 3, "keep_away": 1, "progress": 1, "mobility": .5}, [(2, 2)])
    G.pruning_table(g, (0, 0), (6, 6), 4)          # asserts equality internally


def test_validation_rejects_invented_stop():
    ctx = L.Context(D.load_instance()); errs = L.validate_call(ctx, "plan_route", {"first_stop": 9}, "Deliver stop 9 first")
    assert errs


def test_every_twist_keeps_astar_optimal_and_simulates():
    import random
    city = M.generate_city_instance([("A", "1"), ("B", "2"), ("C", "3")], size=14, n_stops=4, seed=9)
    for tw in ("fuel", "wind_drift", "rush_hour", "traffic"):
        p = S.DeliveryProblem(city, twists=[tw]); a, u = S.a_star_search(p), S.uniform_cost_search(p)
        assert a.found_solution and abs(a.solution_cost - u.solution_cost) < 1e-9, tw                      # the admissible heuristic keeps A* optimal under every twist
        r = S.simulate_execution(city, [tw], slip=0.1, rng=random.Random(1)); assert r and r["completed"], tw
    assert S.simulate_execution(city, ["fuel", "wind_drift", "rush_hour", "traffic"], slip=0.1, rng=random.Random(2))["completed"]       # all four together


def test_llm_provider_layer_with_fake_server():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    import fake_llm_server as F
    F.start(8766)
    cfg = {"provider": "custom", "base_url": "http://127.0.0.1:8766/v1", "api_key": "test-key", "model": "fake-small"}
    c = L.resolve_config(cfg); assert L.test_connection(c)["ok"] and "fake-large" in L.list_models(c)
    ctx, final = L.run_request(D.load_instance(), L.REQUESTS[1], L.get_llm(config=cfg), True); assert final["done"] and not final.get("llm_error")
    ctx, final = L.run_request(D.load_instance(), L.REQUESTS[1], L.get_llm(config=dict(cfg, api_key="bad")), True); assert "rejected the API key" in final["llm_error"]
    for bad, msg in (({"provider": "higgsfield", "api_key": "x"}, "no text chat"), ({"provider": "groq"}, "no API key")):
        try: L.resolve_config(bad); assert False
        except L.LLMError as e: assert msg in str(e)
    assert "gsk_secret" not in str(L.public_config(L.resolve_config({"provider": "groq", "api_key": "gsk_secret"})))                     # keys are never echoed


# ------------------------------------------------------------------ official instance (oel_instance.py) + FORD + WIND DRIFT
MEMBERS = [("Asjid Siddique", "511847"), ("Ibrahim", "511473"), ("Third Member", "511001")]


def test_official_adapter_matches_instructor_script():
    import numpy as np
    from data import official as O
    mod = O.load_official_module(); off, grid = mod.make_instance([i for _, i in MEMBERS]); inst = O.build_official_instance(MEMBERS, calibrate=False)
    assert inst["official"]["instance_id"] == off["instance_id"] and tuple(inst["start_cell"]) == tuple(off["start"]) and [tuple(s) for s in inst["delivery_stops"]] == [tuple(s) for s in off["delivery_stops"]]
    assert inst["rival_type"] == off["adversary"] and inst["rival_depth_limit"] == off["adversary_search_depth"] and inst["slip_probability"] == off["slip_probability"]
    codes = np.asarray(inst["terrain_grid"]); assert ((codes == 3) == (grid == -1)).all() and ((codes == 4) == (grid == 3)).all()         # blocked -> 3, FORD -> 4
    assert inst["terrain_costs"][4] == off["terrain_cost"]["ford"] and inst["terrain_costs"][0] == off["terrain_cost"]["road"]
    assert set(inst["twists"]["enabled"]) == {"fuel", "wind_drift", "traffic"}                                                          # 2 assigned + our third
    assert inst["game_agent_start"] != inst["game_rival_start"] and tuple(inst["game_parcel_cell"]) not in inst["game_blocked_cells"]


def test_shipped_instance_is_the_official_one():
    from data import official as O
    inst = D.load_instance(); mod = O.load_official_module(); off, _ = mod.make_instance([i for _, i in inst["group_members"]])
    assert inst["official"]["instance_id"] == off["instance_id"], "data/instance.pkl does not match the saved group - run: python scripts/make_instance.py --mode official"


def test_ford_is_a_passable_expensive_terrain():
    import numpy as np
    from algorithms import world
    inst = D.load_instance(); grid = np.asarray(inst["terrain_grid"]); assert (grid == 4).any(), "the official grid must contain ford cells"
    cm = world.build_cost_map_vectorised(grid, inst["terrain_costs"], set(inst["blocked_terrain_codes"])); assert np.array_equal(cm, world.build_cost_map_loop(grid, inst["terrain_costs"], set(inst["blocked_terrain_codes"])))
    assert np.isfinite(cm[grid == 4]).all() and (cm[grid == 4] == inst["terrain_costs"][4]).all() and np.isinf(cm[grid == 3]).all()
    p = S.DeliveryProblem(inst); base = S.a_star_search(p).solution_cost
    avoid = S.a_star_search(S.DeliveryProblem(inst, constraints={"forbidden_codes": {4}}))
    if avoid.found_solution: assert avoid.solution_cost >= base - 1e-9                                                                # forbidding ford can never make the plan cheaper
    else:                                                                                                                             # on some maps a ford cell is a chokepoint: the agent tool then falls back to a least-ford route and says so
        r = L.langgraph_agent.tool_plan_route(L.Context(inst), algorithm="astar", avoid_terrain=["ford"]); assert r["found"] and r["relaxed"] and r["cells_of_avoided_terrain"] >= 1
    ctx = L.Context(inst); assert not L.validate_call(ctx, "plan_route", {"avoid_terrain": ["ford"]}, "Avoid ford.") and L.validate_call(ctx, "plan_route", {}, "Avoid ford.")


def test_wind_drift_changes_cost_and_transition():
    import random
    inst = D.load_instance(); p0, p1 = S.DeliveryProblem(inst), S.DeliveryProblem(inst, twists=["wind_drift"]); s = p1.get_start_state()
    c0 = {a: c for a, _, c in p0.get_successors(s)}; c1 = {a: c for a, _, c in p1.get_successors(s)}
    for a in c1:
        assert abs(c1[a] - c0[a] - (p1.headwind_extra if a == p1.headwind_move else 0)) < 1e-9          # ONLY the headwind move costs more
    a, u = S.a_star_search(p1), S.uniform_cost_search(p1); assert abs(a.solution_cost - u.solution_cost) < 1e-9 and a.solution_cost >= S.a_star_search(p0).solution_cost
    n, bad = S.count_consistency_violations(p1, S.h_ours, max_states=8000); assert bad == 0
    r = S.simulate_execution(inst, ["wind_drift"], slip=0.0, rng=random.Random(3)); assert r["completed"] and r["drifts"] > 0 and r["replans"] >= r["drifts"]   # the wind alone forces replans


def test_fuel_twist_binds_on_official_instance_and_dominance_keeps_optimality():
    inst = D.load_instance(); p = S.DeliveryProblem(inst, twists=["fuel"])
    a, u = S.a_star_search(p), S.uniform_cost_search(p); assert a.found_solution and abs(a.solution_cost - u.solution_cost) < 1e-9
    assert a.solution_cost >= S.a_star_search(S.DeliveryProblem(inst)).solution_cost - 1e-9    # the tank can only make the plan dearer (it detours to stations when the tank binds)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"): fn(); print("ok", name)
