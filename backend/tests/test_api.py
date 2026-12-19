"""API smoke tests:  python tests/test_api.py   (needs httpx)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from api.server import app
from data import loader as _D
_D.GROUP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_no_group.json")     # tests must not depend on the group file saved on this machine

c = TestClient(app)


def test_instance_and_plan():
    inst = c.get("/api/instance").json(); assert inst["stamp"] and inst["rows"] > 5
    p = c.post("/api/plan", json={"algorithm": "astar", "explore": True}).json()
    assert p["found"] and p["explored"] and p["nodes_expanded"] > 0


def test_replan_with_fuel_and_tick():
    p = c.post("/api/plan", json={"twists": ["fuel", "rush_hour"]}).json(); mid = p["cells"][len(p["cells"]) // 2]
    q = c.post("/api/plan", json={"twists": ["fuel", "rush_hour"], "start": mid, "fuel": 25, "tick": 2}).json(); assert q["found"]


def test_game_play_and_dispatch():
    g = c.post("/api/game/play", json={"slip": 0.2, "seed": 3}).json(); assert g["frames"] and g["outcome"] in ("win", "loss", "draw")
    d = c.post("/api/dispatch", json={"request": "Use A* to plan the delivery route.", "validation": True}).json(); assert d["trace"]


def test_plan_has_deliveries_and_explored_order():
    p = c.post("/api/plan", json={"explore": True}).json(); n = len(c.get("/api/instance").json()["stops"])
    assert len(p["deliveries"]) == n and p["deliveries"][-1]["cost"] == p["cost"] and p["explored_unique"] > 0


def test_order_constraint_is_enforced():
    p = c.post("/api/plan", json={"order": [3]}).json(); assert p["found"] and p["deliveries"][0]["stop"] == 3


def test_heuristics_table_flags_inadmissible():
    rows = {r["heuristic"]: r for r in c.post("/api/heuristics", json={}).json()["rows"]}
    assert rows["ours"]["admissible_at_start"] and rows["ours"]["violations"] == 0 and not rows["inadmissible_x3"]["admissible_at_start"]


def test_montecarlo_cost_rises_with_slip():
    r = c.post("/api/montecarlo", json={"runs": 6, "slips": [0, 0.4]}).json()["rows"]; assert r[0]["mean_cost"] <= r[1]["mean_cost"] and r[0]["mean_replans"] == 0


def test_game_sweep_weights_and_restore_and_move():
    sw = c.post("/api/game/sweep", json={"games": 4, "slips": [0, 0.5]}).json()["rows"]; assert len(sw) == 2
    g = c.post("/api/game/play", json={"weights": {"race_lead": 1, "keep_away": 2, "progress": 1, "mobility": 0}}).json(); assert g["frames"]
    i = c.get("/api/instance").json(); assert c.post("/api/instance/restore", json={"style": i["style"], "start": i["start"], "stops": i["stops"]}).json()["ok"]
    assert not c.post("/api/instance/move", json={"kind": "stop", "index": 0, "cell": i["start"]}).json()["ok"]


def test_dispatch_eval_validation_helps():
    s = c.post("/api/dispatch/eval", json={"repeats": 2}).json()["summary"]; assert s["llm_validated"]["success_rate"] >= s["llm_raw"]["success_rate"]


def test_world_memory_lab_scenarios_visits_health():
    w = c.get("/api/world").json(); assert w["benchmark"]["speedup"] > 1 and len(w["env"]) == 6
    m = c.post("/api/memory_lab", json={}).json()["rows"]; assert m[1]["aborted"] and m[2]["found"] and m[2]["stored"] < m[0]["stored"]
    sc = c.post("/api/scenarios", json={"n": 4}).json(); rows = {r["configuration"]: r for r in sc["rows"]}; assert rows["A* ours"]["nodes"] < rows["UCS"]["nodes"]
    mc = c.post("/api/montecarlo", json={"runs": 3, "slips": [0.3]}).json()["rows"][0]; assert sum(mc["visits"]) > 0
    assert c.get("/api/health").json()["ok"]


def test_group_edit_add_remove_validate():
    from data import loader as D
    ok3 = [{"name": "Ali Khan", "cms": "123456"}, {"name": "Sara Ahmed", "cms": "234567"}, {"name": "Omar Raza", "cms": "345678"}]
    assert c.get("/api/group").json()["configured"] is False                                  # names that only sit in the pickle are not "configured" -> the UI asks for them
    one = c.put("/api/group", json={"members": ok3[:1], "persist": False, "regenerate": False}); assert one.status_code == 200          # one member is enough now
    bad = c.put("/api/group", json={"members": ok3 + ok3[:2], "persist": False, "regenerate": False}); assert bad.status_code == 422 and "1 to 4" in bad.json()["detail"][0]
    bad2 = c.put("/api/group", json={"members": [{"name": "A", "cms": "x"}] * 3, "persist": False, "regenerate": False}); assert bad2.status_code == 422
    r = c.put("/api/group", json={"members": ok3, "persist": False, "regenerate": False}).json(); assert r["source"] == "runtime" and "Ali Khan (123456)" in r["stamp"] and r["configured"] is True
    assert "Ali Khan (123456)" in c.get("/api/instance").json()["stamp"]                       # every output follows the edit
    r4 = c.put("/api/group", json={"members": ok3 + [{"name": "Hina Malik", "cms": "456789"}], "persist": False, "regenerate": True, "save_city": False}).json(); assert len(r4["members"]) == 4 and "Hina Malik (456789)" in c.get("/api/instance").json()["stamp"]
    D._RUNTIME_GROUP["members"] = None; c.post("/api/instance/use", json={"which": "city"})   # cleanup


def test_group_admin_token():
    os.environ["OEL_ADMIN_TOKEN"] = "secret"
    try:
        body = {"members": [{"name": "Ali Khan", "cms": "123456"}, {"name": "Sara Ahmed", "cms": "234567"}, {"name": "Omar Raza", "cms": "345678"}], "persist": False, "regenerate": False}
        assert c.put("/api/group", json=body).status_code == 401 and c.put("/api/group", json=body, headers={"x-admin-token": "secret"}).status_code == 200
    finally:
        del os.environ["OEL_ADMIN_TOKEN"]
        from data import loader as D; D._RUNTIME_GROUP["members"] = None; c.post("/api/instance/use", json={"which": "city"})


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)


def test_heuristic_field_is_json_safe_and_agent_stream_works():
    """True-distance heuristic can be infinite for a cell that cannot reach a stop: the overlay must carry null, not inf (JSON); and the LLM agent streams its steps."""
    r = c.post("/api/heuristic_field", json={"algorithm": "astar", "heuristic": "ours", "twists": ["fuel"]}); assert r.status_code == 200
    v = r.json()["values"]; assert any(x is not None for row in v for x in row) and r.json()["max"] > 0
    t = c.get("/api/agent/tools").json(); assert {x["name"] for x in t["tools"]} == {"plan_route", "simulate", "fuel_check", "twist_check", "final_answer"} and "plan_route(" in t["system_prompt"]
    s = c.post("/api/agent/stream", json={"request": "Use A* to plan the delivery route.", "level": 1, "validation": True, "seed": 3})
    ev = [__import__("json").loads(l)["event"] for l in s.text.strip().split("\n")]; assert ev[0] in ("compile", "start") and "llm_wait" in ev and "llm_reply" in ev and ev[-1] == "done"


def test_instance_params_follow_the_map():
    """The sliders / header read these: generated city -> its generator settings; official instance -> measured from the map."""
    g = c.post("/api/instance/generate", json={"size": 20, "stops": 4, "water": 0.35, "density": 0.13, "names": ["A B"], "ids": ["1000"]}).json()
    assert g["params"]["size"] == 20 and g["params"]["stops"] == 4 and g["params"]["water"] == 35 and g["params"]["density"] == 13 and g["params"]["seed"] == 1000
    c.post("/api/instance/use", json={"which": "official"})
    o = c.get("/api/instance").json()["params"]
    assert o["from"] == "map" and o["size"] == c.get("/api/instance").json()["rows"] and 0 <= o["water"] <= 100 and o["id_sum"] > 0


def test_tower_graphs_render_and_are_cached():
    """Seaborn pictures for Tasks 1-4: list, PNG/GIF bytes with the right signature, ETag answers 304."""
    lst = c.get("/api/tower/graphs").json()["graphs"]; assert len(lst) >= 6 and {g["task"] for g in lst} == {1, 2, 3, 4}
    for name, sig in (("t1_pruning.png", b"\x89PNG"), ("t3_risk.png", b"\x89PNG"), ("t1_game.gif", b"GIF8")):
        r = c.get(f"/api/tower/graph/{name}"); assert r.status_code == 200 and r.content[:4] == sig
    r = c.get("/api/tower/graph/t3_risk.png"); assert c.get("/api/tower/graph/t3_risk.png", headers={"if-none-match": r.headers["etag"]}).status_code == 304
    assert c.get("/api/tower/graph/nope.png").status_code == 404


def test_dispatcher_streams_every_step_live():
    """Task 4 dispatcher: one request streams prompt, reply, check, tool, observation, then done (the page shows them as they happen)."""
    import json
    from fastapi.testclient import TestClient
    from api.server import app
    c = TestClient(app); r = c.post("/api/tower/dispatch/run", json={"text": "is the east corridor risky now?", "llm": None})
    ev = [json.loads(l)["event"] for l in r.text.splitlines() if l.strip()]
    assert ev[0] == "prompt" and "reply" in ev and "check" in ev and "tool" in ev and "observation" in ev and ev[-1] == "done"
