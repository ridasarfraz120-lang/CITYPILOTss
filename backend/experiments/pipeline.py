"""Part E – every number, table and figure of the report. Called by run_all.py. Every output carries the names + CMS-ID stamp."""
import json, os, random, time, math
import numpy as np
import pandas as pd
from scipy import stats

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import loader as D
from map import city_generator as M
from algorithms import world, search as S, game as Gm, llm_agent as L

ROOT = D.ROOT; RES = os.path.join(ROOT, "results"); FIG = os.path.join(RES, "figures")


def ci95(values):
    v = np.asarray(values, float); n = len(v)
    if n < 2: return float(v.mean()), 0.0
    return float(v.mean()), float(stats.t.ppf(.975, n - 1) * v.std(ddof=1) / math.sqrt(n))


def save_table(df, name, stamp_line):
    df.to_csv(os.path.join(RES, name + ".csv"), index=False)
    with open(os.path.join(RES, name + ".md"), "w") as fh:
        fh.write(f"<!-- {stamp_line} -->\n**{stamp_line}**\n\n" + df.to_markdown(index=False) + "\n")


def fmt(res):
    return {"algorithm": res.algorithm_name, "solved": res.found_solution, "cost": res.solution_cost, "moves": len(res.action_list),
            "nodes_expanded": res.nodes_expanded, "stored_states": res.states_stored, "largest_frontier": res.largest_frontier_size,
            "runtime_ms": round(res.runtime_seconds * 1000, 2), "peak_memory_KB": round(res.peak_memory_kilobytes, 1)}


# ------------------------------------------------------------------ figures
PALETTE = {0: "#3b4048", 1: "#8b6b43", 2: "#5aa34c", 3: "#e3cf94", 4: "#7a5538", 5: "#2f78c4", 6: "#b5543f", 7: "#6cc3de"}


def draw_city(inst, route_cells, path, stamp_line, title, twists_note=""):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    grid = np.asarray(inst["terrain_grid"]); style = inst.get("style_grid")
    if style is None: style = np.vectorize({0: 0, 1: 2, 2: 4, 3: 6, 4: 7}.get)(grid)
    rgb = np.array([[matplotlib.colors.to_rgb(PALETTE[int(v)]) for v in row] for row in style])
    fig, ax = plt.subplots(figsize=(6.4, 6.6)); ax.imshow(rgb, interpolation="nearest")
    if route_cells:
        ys, xs = zip(*route_cells); ax.plot(xs, ys, color="#fbbf24", lw=2.2, label="planned route")
    for i, (r, c) in enumerate(inst["delivery_stops"], 1):
        ax.scatter([c], [r], s=190, c="#ef4444", edgecolors="white", zorder=5); ax.text(c, r, str(i), color="white", ha="center", va="center", fontsize=8, weight="bold", zorder=6)
    r0, c0 = inst["start_cell"]; ax.scatter([c0], [r0], s=210, c="white", edgecolors="black", marker="s", zorder=5); ax.text(c0, r0, "D", ha="center", va="center", fontsize=8, weight="bold", zorder=6)
    for (r, c) in (inst.get("twists", {}).get("fuel", {}).get("stations", []) if "fuel" in inst.get("twists", {}).get("enabled", []) else []):
        ax.scatter([c], [r], s=70, c="#22c55e", marker="P", edgecolors="black", zorder=4)
    ax.set_title(title + (f"\n{twists_note}" if twists_note else ""), fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    fig.text(.5, .01, stamp_line, ha="center", fontsize=6.5); fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(path, dpi=170); plt.close(fig)


def bar_figure(path, labels, means, errs, title, ylabel, stamp_line, log=False, colors=None):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6)); ax.bar(range(len(labels)), means, yerr=errs, capsize=3, color=colors or "#2563eb")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=9)
    if log: ax.set_yscale("log")
    fig.text(.5, .01, stamp_line, ha="center", fontsize=6.5); fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(path, dpi=170); plt.close(fig)


# ------------------------------------------------------------------ main experiment driver
def run_everything(quick=False, use_real_llm=False, log=print, llm_config=None):
    os.makedirs(FIG, exist_ok=True)
    t_start = time.time(); main = D.load_instance(); stamp = D.stamp(main); seed0 = D.seed_from_ids(main); R = {"stamp": stamp, "seed": seed0}
    city = main            # the OFFICIAL instance (data/instance.pkl, built from oel_instance.py + the CMS IDs) is THE instance of every table and figure
    off = main.get("official", {}); R["official"] = {k: off.get(k) for k in ("instance_id", "grid_size", "terrain_cost", "obstacle_density", "assigned_twists", "unsupported_twists", "third_twist")}
    R["twists_enabled"] = main.get("twists", {}).get("enabled", [])
    log(f"[{stamp}]  main grid {np.asarray(main['terrain_grid']).shape}, city grid {np.asarray(city['terrain_grid']).shape}")

    # ---------------- Part A
    R["A"] = {"benchmark": world.benchmark_cost_map(city, repeats=60 if quick else 300), "peas": L.peas(city),
              "env": L.environment_classification(city), "agent_type": L.AGENT_TYPE}
    log(f"A: vectorised cost map speed-up x{R['A']['benchmark']['speedup']:.1f}")

    # ---------------- Part B : small instance, every algorithm
    cells = np.asarray(main["terrain_grid"]).size
    small = main if cells <= 100 and len(main["delivery_stops"]) <= 4 else M.generate_city_instance(main["group_members"], size=8, n_stops=3, water=.1)
    R["B"] = {"small_is_main": small is main}
    ps = S.DeliveryProblem(small); rows = []
    for name in ("bfs", "dfs", "ucs"): rows.append(fmt(S.run_algorithm(ps, name)))
    rows.append(fmt(S.measure(S.depth_limited_search, ps, "DLS (limit 25)", depth_limit=25))); rows.append(fmt(S.measure(S.iterative_deepening_search, ps, "IDS", maximum_depth=30)))
    for hname in ("ours", "nearest_stop", "farthest_stop"):
        r = S.measure(S.greedy_best_first_search, ps, f"Greedy [{hname}]", heuristic_function=S.HEURISTICS[hname]); rows.append(fmt(r))
        r = S.measure(S.a_star_search, ps, f"A* [{hname}]", heuristic_function=S.HEURISTICS[hname]); rows.append(fmt(r))
    df = pd.DataFrame(rows); save_table(df, "B1_small_all_algorithms", stamp); R["B"]["small_table"] = rows
    # IDS vs A* under a memory limit
    a_full = S.a_star_search(ps, "A*"); limit = max(4, a_full.states_stored // 2)
    a_lim = S.measure(S.a_star_search, ps, "A* (memory limit)", heuristic_function=S.h_ours, max_stored_states=limit)
    ids = S.measure(S.iterative_deepening_search, ps, "IDS", maximum_depth=30)
    R["B"]["memory_limit"] = {"limit_states": limit, "astar_states_needed": a_full.states_stored, "astar_aborted": a_lim.aborted_memory,
                              "ids_found": ids.found_solution, "ids_cost": ids.solution_cost, "ids_states_stored": ids.states_stored,
                              "ids_nodes": ids.nodes_expanded, "astar_nodes": a_full.nodes_expanded, "ids_peak_kb": round(ids.peak_memory_kilobytes, 1),
                              "astar_peak_kb": round(S.measure(S.a_star_search, ps, "A*").peak_memory_kilobytes, 1)}
    # memory-limit sweep: the same limit for A*, UCS and IDS, from plenty down to very tight; IDS stores only the current path
    sweep_rows = []; need = a_full.states_stored
    for frac in (1.0, 0.75, 0.5, 0.25, 0.1):
        lim = max(3, int(round(need * frac))); row = {"memory_limit_states": lim, "pct_of_A*_need": int(frac * 100)}
        a = S.measure(S.a_star_search, ps, "A*", heuristic_function=S.h_ours, max_stored_states=lim)
        row.update({"A*_result": "ABORTED (memory)" if a.aborted_memory else f"solved, cost {a.solution_cost:g}", "A*_states_stored": a.states_stored})
        u = S.measure(S.uniform_cost_search, ps, "UCS"); row.update({"UCS_result": "ABORTED (memory)" if u.states_stored > lim else f"solved, cost {u.solution_cost:g}", "UCS_states_needed": u.states_stored})
        i_ = S.measure(S.iterative_deepening_search, ps, "IDS", maximum_depth=30)
        row.update({"IDS_result": ("solved, cost %g" % i_.solution_cost) if i_.found_solution and i_.states_stored <= lim else "ABORTED (memory)", "IDS_states_stored": i_.states_stored, "IDS_nodes": i_.nodes_expanded, "optimal_cost": a_full.solution_cost}); sweep_rows.append(row)
    save_table(pd.DataFrame(sweep_rows), "B5_memory_sweep", stamp); R["B"]["memory_sweep"] = sweep_rows
    # consistency + admissibility
    cons = []
    for label, inst_ in (("instance", small), ("city", city)):
        p = S.DeliveryProblem(inst_)
        for hn in ("ours", "mst_with_agent", "nearest_stop", "farthest_stop", "inadmissible_x3"):
            checked, bad = S.count_consistency_violations(p, S.HEURISTICS[hn], max_states=15_000 if quick else 40_000)
            cons.append({"instance": label, "heuristic": hn, "transitions_checked": checked, "violations": bad})
    save_table(pd.DataFrame(cons), "B3_consistency", stamp); R["B"]["consistency"] = cons

    log(f'B1-B3 done {time.time()-t_start:.0f}s')
    # ---------------- Part B : city instance with twists
    enabled_sets = {"no twists": [], "fuel (assigned)": ["fuel"], "wind_drift (assigned)": ["wind_drift"], "traffic (3rd twist)": ["traffic"], "rush_hour (optional)": ["rush_hour"], "fuel+wind+traffic": ["fuel", "wind_drift", "traffic"]}
    city_rows = []; best_route = None
    for tname, tw in enabled_sets.items():
        p = S.DeliveryProblem(city, twists=tw)
        for label, fn, kw in (("UCS", S.uniform_cost_search, {}), ("A* ours", S.a_star_search, {"heuristic_function": S.h_ours}),
                              ("A* farthest", S.a_star_search, {"heuristic_function": S.h_farthest}), ("A* nearest", S.a_star_search, {"heuristic_function": S.h_nearest}),
                              ("Greedy ours", S.greedy_best_first_search, {"heuristic_function": S.h_ours})):
            if tname == "fuel+wind+traffic" and label != "A* ours": continue
            if "fuel" in tw and label in ("UCS", "A* nearest"): continue          # too many states with fuel in the state
            r = S.measure(fn, p, label, **kw); row = fmt(r); row["twists"] = tname; city_rows.append(row)
            if label == "A* ours" and tname == "no twists": best_route = (p, r)
            if label == "A* ours" and tname == "fuel+wind+traffic": R["B"]["combined_route_cost"] = r.solution_cost
    save_table(pd.DataFrame(city_rows), "B2_city_twists", stamp); R["B"]["city_table"] = city_rows
    pb, rb = best_route; route_cells = S.cells_visited_by_plan(pb, rb.action_list)
    R["B"]["city_route"] = {"cost": rb.solution_cost, "moves": len(rb.action_list), "cells": [list(c) for c in route_cells]}
    city_vis = dict(city); city_vis["twists"] = dict(city["twists"], enabled=["fuel"])
    draw_city(city_vis, route_cells, os.path.join(FIG, "fig_city_route.png"), stamp, f"A* route on generated city (cost {rb.solution_cost:.0f})", "green + = charging stations (fuel twist)")
    bar_figure(os.path.join(FIG, "fig_city_nodes.png"), [r["algorithm"] for r in city_rows if r["twists"] == "no twists"], [r["nodes_expanded"] for r in city_rows if r["twists"] == "no twists"],
               None, "Nodes expanded on the city instance (no twists)", "nodes (log)", stamp, log=True)

    log(f'B city twists done {time.time()-t_start:.0f}s')
    # ---------------- our three twists on the city: optimality check (A* == UCS) + execution under slip with replanning
    n_sim = 8 if quick else 20; tw_rows = []
    for tname in ("none", "fuel", "wind_drift", "traffic", "fuel+wind_drift+traffic"):
        tw = [] if tname == "none" else tname.split("+"); p_ = S.DeliveryProblem(city, twists=tw); a_ = S.measure(S.a_star_search, p_, "A*", heuristic_function=S.h_ours)
        u_ = S.uniform_cost_search(p_) if "fuel" not in tw else None
        runs = (2 if quick else 5) if len(tw) > 1 else ((3 if quick else 10) if "fuel" in tw else n_sim)             # fuel multiplies the state space, so fewer (still seeded) executions
        sims = [S.simulate_execution(city, tw, slip=main["slip_probability"], rng=random.Random(seed0 + i)) for i in range(runs)]; sims = [x for x in sims if x]; cm, ch = ci95([x["cost"] for x in sims])
        tw_rows.append({"twist": tname, "A*_cost": a_.solution_cost, "UCS_cost": u_.solution_cost if u_ else "-", "A*_optimal": (u_ is None or abs(a_.solution_cost - u_.solution_cost) < 1e-9), "A*_nodes": a_.nodes_expanded,
                        "runs": runs, "sim_cost_mean": round(cm, 1), "sim_cost_ci95": round(ch, 1), "replans": round(float(np.mean([x["replans"] for x in sims])), 1),
                        "slips": round(float(np.mean([x["slips"] for x in sims])), 1), "wind_pushes": round(float(np.mean([x.get("drifts", 0) for x in sims])), 1),
                        "refuel_detours": round(float(np.mean([x.get("refuel_detours", 0) for x in sims])), 1), "completed_pct": round(100 * float(np.mean([x["completed"] for x in sims])))})
    save_table(pd.DataFrame(tw_rows), "B4_twists", stamp); R["B"]["twist_table"] = tw_rows
    bar_figure(os.path.join(FIG, "fig_twists.png"), [r["twist"] for r in tw_rows], [r["A*_cost"] for r in tw_rows], None, "A* plan cost with each twist on (city)", "plan cost", stamp)
    rp_rows, base_cost = [], None
    for sl in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        sims = [S.simulate_execution(city, [], slip=sl, rng=random.Random(seed0 + 100 + i)) for i in range(n_sim)]; cm, ch = ci95([x["cost"] for x in sims]); base_cost = cm if base_cost is None else base_cost
        rp_rows.append({"slip": sl, "runs": n_sim, "cost_mean": round(cm, 1), "cost_ci95": round(ch, 1), "extra_cost_vs_no_slip": round(cm - base_cost, 1), "replans": round(float(np.mean([x["replans"] for x in sims])), 1), "slips": round(float(np.mean([x["slips"] for x in sims])), 1)})
    save_table(pd.DataFrame(rp_rows), "C4_replanning_cost", stamp); R["C_replan"] = rp_rows
    bar_figure(os.path.join(FIG, "fig_replanning.png"), [str(r["slip"]) for r in rp_rows], [r["cost_mean"] for r in rp_rows], [r["cost_ci95"] for r in rp_rows], "Delivery cost vs slip (mean ± 95% CI, replanning after every slip)", "cost", stamp)
    log(f'twist lab + replanning done {time.time()-t_start:.0f}s')

    # ---------------- Part B : 30 scenarios per configuration, ablation, inadmissible gap
    n_scn = 12 if quick else 30; scen = []
    for i in range(n_scn):
        sc = M.generate_city_instance(main["group_members"], size=14, n_stops=4, water=.15, seed=seed0 + i); scen.append(sc)
    configs = {"UCS": (S.uniform_cost_search, {}, []), "A* ours": (S.a_star_search, {"heuristic_function": S.h_ours}, []),
               "A* mst+agent": (S.a_star_search, {"heuristic_function": S.h_mst_with_agent}, []),
               "A* farthest": (S.a_star_search, {"heuristic_function": S.h_farthest}, []), "A* nearest": (S.a_star_search, {"heuristic_function": S.h_nearest}, []),
               "Greedy ours": (S.greedy_best_first_search, {"heuristic_function": S.h_ours}, []),
               "A* ours + fuel": (S.a_star_search, {"heuristic_function": S.h_ours}, ["fuel"]),
               "A* ours + wind drift": (S.a_star_search, {"heuristic_function": S.h_ours}, ["wind_drift"]),
               "A* ours + rush hour": (S.a_star_search, {"heuristic_function": S.h_ours}, ["rush_hour"])}
    per = {k: {"nodes": [], "ms": [], "cost": [], "kb": [], "solved": 0} for k in configs}
    for sc in scen:
        for k, (fn, kw, tw) in configs.items():
            sc2 = dict(sc); sc2["twists"] = dict(sc["twists"]); r = S.measure(fn, S.DeliveryProblem(sc2, twists=tw), k, **kw)
            per[k]["solved"] += r.found_solution
            if r.found_solution:
                per[k]["nodes"].append(r.nodes_expanded); per[k]["ms"].append(r.runtime_seconds * 1000); per[k]["cost"].append(r.solution_cost); per[k]["kb"].append(r.peak_memory_kilobytes)
    scen_rows = []
    for k, d in per.items():
        row = {"configuration": k, "scenarios": n_scn, "solved": d["solved"]}
        for m, lab in (("nodes", "nodes"), ("ms", "runtime_ms"), ("kb", "peak_KB"), ("cost", "cost")):
            mu, hw = ci95(d[m]); row[lab] = f"{mu:.1f} ± {hw:.1f}"; row[lab + "_mean"] = mu; row[lab + "_hw"] = hw
        scen_rows.append(row)
    save_table(pd.DataFrame(scen_rows).drop(columns=[c for c in pd.DataFrame(scen_rows).columns if c.endswith(("_mean", "_hw"))]), "E1_scenarios_mean_ci95", stamp)
    R["E"] = {"scenario_table": scen_rows, "n_scenarios": n_scn}
    ab = [r for r in scen_rows if r["configuration"] in ("A* ours", "A* mst+agent", "A* farthest", "A* nearest", "UCS")]
    bar_figure(os.path.join(FIG, "fig_ablation_nodes.png"), [r["configuration"] for r in ab], [r["nodes_mean"] for r in ab], [r["nodes_hw"] for r in ab],
               f"Nodes expanded, mean ± 95% CI over {n_scn} generated scenarios", "nodes expanded", stamp, log=True)
    log(f'scenarios done {time.time()-t_start:.0f}s')
    # ablation of OUR heuristic components
    abl = []
    for hn, lab in (("ours", "full (MST + entry leg + min-cost scale)"), ("ours_no_entry_term", "w/o entry leg (MST of stops only)"), ("farthest_stop", "w/o tree term (farthest stop only)")):
        nodes = [S.a_star_search(S.DeliveryProblem(sc), "A*", heuristic_function=S.HEURISTICS[hn]).nodes_expanded for sc in scen]; mu, hw = ci95(nodes)
        abl.append({"variant": lab, "nodes_mean": mu, "ci95": hw})
    base = abl[0]["nodes_mean"]
    for a in abl: a["vs_full_pct"] = round(100 * (a["nodes_mean"] / base - 1), 1)
    save_table(pd.DataFrame(abl), "E2_ablation", stamp); R["E"]["ablation"] = abl
    # inadmissible gap: find the scenario with the largest cost gap
    gaps = []
    for sc in scen:
        p = S.DeliveryProblem(sc); a = S.a_star_search(p, "A*"); b = S.a_star_search(p, "A* x3", heuristic_function=S.h_inadmissible)
        gaps.append((b.solution_cost - a.solution_cost, a.solution_cost, b.solution_cost, a.nodes_expanded, b.nodes_expanded))
    worst = max(gaps)
    R["B"]["inadmissible"] = {"worst_gap": worst[0], "optimal_cost": worst[1], "inadmissible_cost": worst[2], "optimal_nodes": worst[3], "inadm_nodes": worst[4],
                              "scenarios_with_gap": sum(1 for g in gaps if g[0] > 0), "of": len(gaps), "mean_nodes_saved_pct": round(100 * (1 - np.mean([g[4] for g in gaps]) / np.mean([g[3] for g in gaps])), 1)}
    # failure analysis
    g_sub = [per["Greedy ours"]["cost"][i] - per["A* ours"]["cost"][i] for i in range(min(len(per["Greedy ours"]["cost"]), len(per["A* ours"]["cost"])))]
    R["E"]["failures"] = {"greedy_suboptimal": f"{sum(1 for g in g_sub if g > 1e-9)}/{len(g_sub)}", "greedy_mean_gap": round(float(np.mean(g_sub)), 2),
                          "fuel_infeasible": n_scn - per["A* ours + fuel"]["solved"], "rush_infeasible": n_scn - per["A* ours + rush hour"]["solved"], "wind_infeasible": n_scn - per["A* ours + wind drift"]["solved"],
                          "astar_memory_abort_small": bool(R["B"]["memory_limit"]["astar_aborted"])}

    log(f'ablation/gap done {time.time()-t_start:.0f}s')
    # ---------------- Part C
    g = Gm.RivalGame(main.get("game_window_size", 7), main.get("game_parcel_cell", (3, 3)), main["evaluation_weights"], main.get("game_blocked_cells", []))
    a0, r0 = tuple(main.get("game_agent_start", (0, 0))), tuple(main.get("game_rival_start", (g.window_size - 1, g.window_size - 1)))
    depth, slip, rtype = main.get("rival_depth_limit", 4), main.get("slip_probability", .2), main.get("rival_type", "chaser")
    rg = Gm.RivalGame(g.window_size, g.parcel_cell, Gm.RIVAL_TYPE_WEIGHTS[rtype], g.blocked_cells)
    prune = Gm.pruning_table(g, a0, r0, max(depth, 3)); save_table(pd.DataFrame(prune), "C1_pruning", stamp)
    # pruning on a deeper, larger window as well (shows the effect more clearly)
    big = Gm.RivalGame(9, (4, 4), main["evaluation_weights"], []); prune_big = Gm.pruning_table(big, (0, 0), (8, 8), 5); save_table(pd.DataFrame(prune_big), "C1b_pruning_9x9", stamp)
    mm = Gm.minimax_best_agent_move(g, a0, r0, depth); ab_ = Gm.alpha_beta_best_agent_move(g, a0, r0, depth)
    R["C"] = {"pruning": prune, "pruning_9x9": prune_big, "rival_type": rtype, "rival_depth": depth, "slip": slip, "window": g.window_size,
              "minimax_move": list(mm[0]), "alphabeta_move": list(ab_[0]), "minimax_nodes": mm[2], "alphabeta_nodes": ab_[2]}
    n_games = 30; games = []
    for lab, s in (("no slip (deterministic)", 0.0), (f"slip = {slip}", slip), ("slip = 0.5 (viva)", 0.5)):
        o, t, sl = Gm.play_many(g, rg, a0, r0, n_games, s, seed0, 3, depth); games.append(Gm.summarise(lab, o, t, sl))
    rv = []
    for tname, wts in Gm.RIVAL_TYPE_WEIGHTS.items():
        rgi = Gm.RivalGame(g.window_size, g.parcel_cell, wts, g.blocked_cells); o, t, sl = Gm.play_many(g, rgi, a0, r0, n_games, slip, seed0 + 5, 3, depth); rv.append(Gm.summarise(f"rival = {tname}", o, t, sl))
    save_table(pd.DataFrame([{k: (str(v) if isinstance(v, list) else v) for k, v in row.items()} for row in games + rv]), "C2_games", stamp)
    sweep = []
    for s in (0.0, .1, .2, .3, .4, .5):
        o, t, sl = Gm.play_many(g, rg, a0, r0, n_games, s, seed0 + 9, 3, depth); row = Gm.summarise(f"{s}", o, t, sl); row["slip"] = s; sweep.append(row)
    R["C"]["games"], R["C"]["rival_types"], R["C"]["sweep"] = games, rv, sweep
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.4)); xs = [r["slip"] for r in sweep]; ys = [r["win_rate"] for r in sweep]
    ax.errorbar(xs, ys, yerr=[[r["win_rate"] - r["win_ci"][0] for r in sweep], [r["win_ci"][1] - r["win_rate"] for r in sweep]], marker="o", capsize=3, color="#2563eb", label="win rate (95% Wilson CI)")
    ax.plot(xs, [r["loss_rate"] for r in sweep], marker="s", color="#dc2626", label="loss rate"); ax.set_xlabel("slip probability"); ax.set_ylabel("rate"); ax.legend(fontsize=7); ax.set_title("Deterministic Alpha-Beta under slip (30 games each)", fontsize=9)
    fig.text(.5, .01, stamp, ha="center", fontsize=6.5); fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(os.path.join(FIG, "fig_slip_sweep.png"), dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 3.4)); d9 = pd.DataFrame(prune_big); ax.plot(d9["depth"], d9["minimax_nodes"], "o-", label="Minimax"); ax.plot(d9["depth"], d9["alphabeta_no_ordering"], "s-", label="Alpha-Beta (no ordering)")
    ax.plot(d9["depth"], d9["alphabeta_our_ordering"], "^-", label="Alpha-Beta (our ordering)"); ax.set_yscale("log"); ax.set_xlabel("search depth"); ax.set_ylabel("nodes (log)"); ax.legend(fontsize=7); ax.set_title("Pruning on the 9x9 window", fontsize=9)
    fig.text(.5, .01, stamp, ha="center", fontsize=6.5); fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(os.path.join(FIG, "fig_pruning.png"), dpi=170); plt.close(fig)
    tune_slips = sorted({round(slip, 2), 0.4})
    tune_ar = __import__("algorithms.tower.rival_task", fromlist=["x"]).arena_instance(main, 11)      # bigger, harder board: the 7x7 window cannot tell weights apart
    tg = Gm.RivalGame(tune_ar["game_window_size"], tune_ar["game_parcel_cell"], tune_ar["evaluation_weights"], tune_ar["game_blocked_cells"])
    import random as _rnd
    _free = [(r_, c_) for r_ in range(tg.window_size) for c_ in range(tg.window_size) if (r_, c_) not in tg.blocked_cells and (r_, c_) != tg.parcel_cell]; _rr = _rnd.Random(seed0 + 5); tune_starts = [(tuple(tune_ar["game_agent_start"]), tuple(tune_ar["game_rival_start"]))]
    while len(tune_starts) < 6:
        a_, r_ = _rr.sample(_free, 2)
        if abs(a_[0] - r_[0]) + abs(a_[1] - r_[1]) >= 5 and abs(a_[0] - tg.parcel_cell[0]) + abs(a_[1] - tg.parcel_cell[1]) <= abs(r_[0] - tg.parcel_cell[0]) + abs(r_[1] - tg.parcel_cell[1]) + 2: tune_starts.append((a_, r_))
    R["C"]["tune_starts"] = [[list(a_), list(r_)] for a_, r_ in tune_starts]
    tune = Gm.tune_weights_suite(tg.window_size, tg.parcel_cell, tg.blocked_cells, list(Gm.RIVAL_TYPE_WEIGHTS), tuple(tune_ar["game_agent_start"]), tuple(tune_ar["game_rival_start"]), tune_slips, seed0 + 1, 2, depth, games=3 if quick else 4, starts=tune_starts)
    # stage 2: sets that tie for first place are played again with a deeper agent (depth 3), a deeper rival and more games, to break the tie
    keys = ("race_lead", "keep_away", "progress", "mobility"); top = [r for r in tune if r["suite_win_rate"] == tune[0]["suite_win_rate"]]; R["C"]["tuning_ties"] = len(top)
    if len(top) > 1:
        ref = Gm.tune_weights_suite(tg.window_size, tg.parcel_cell, tg.blocked_cells, list(Gm.RIVAL_TYPE_WEIGHTS), tuple(tune_ar["game_agent_start"]), tuple(tune_ar["game_rival_start"]), tune_slips, seed0 + 2, 3, depth, games=4 if quick else 8, starts=tune_starts, combos=[tuple(r[k] for k in keys) for r in top])
        save_table(pd.DataFrame(ref), "C3b_tie_break", stamp); R["C"]["tie_break"] = ref[:5]; tune = ref + [r for r in tune if r not in top]
    save_table(pd.DataFrame(tune), "C3_weight_tuning", stamp); best = {k: tune[0][k] for k in ("race_lead", "keep_away", "progress", "mobility")}
    gt = Gm.RivalGame(g.window_size, g.parcel_cell, best, g.blocked_cells); o, t, sl = Gm.play_many(gt, rg, a0, r0, n_games, slip, seed0, 3, depth)
    R["C"]["tune_slip"] = tune_slips[-1]; R["C"]["tune_suite"] = {"arena": tg.window_size, "slips": tune_slips, "agent_depth": 2, "rival_types": list(Gm.RIVAL_TYPE_WEIGHTS)}; R["C"]["tuning_top"], R["C"]["best_weights"], R["C"]["tuned_games"] = tune[:5], best, Gm.summarise("tuned weights", o, t, sl)
    log(f"C: pruning table done; tuned weights {best}")

    log(f'C done {time.time()-t_start:.0f}s')
    # ---------------- Part D
    disp = L.evaluate_dispatcher(main, repeats=5 if quick else 10, use_real=use_real_llm, llm_config=llm_config); R["D"] = disp
    if use_real_llm:
        with open(os.path.join(RES, "real_llm_eval.json"), "w") as fh: json.dump({k: disp[k] for k in ("summary", "rows", "incident_counts", "mode", "provider", "llm_errors")}, fh, indent=1, default=str)
    save_table(pd.DataFrame([{k: (", ".join(v) if isinstance(v, list) else v) for k, v in r.items()} for r in disp["rows"]]), "D1_dispatcher_requests", stamp)
    by_level = {}
    for r in disp["rows"]: by_level.setdefault(r["level"], []).append(r)
    lv = sorted(by_level); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.4)); w = .38
    ax.bar(np.arange(len(lv)) - w / 2, [np.mean([r["llm_raw_success"] for r in by_level[l]]) for l in lv], w, label="LLM (no validation)", color="#f59e0b")
    ax.bar(np.arange(len(lv)) + w / 2, [np.mean([r["llm_validated_success"] for r in by_level[l]]) for l in lv], w, label="LLM + validation layer", color="#16a34a")
    ax.set_xticks(range(len(lv))); ax.set_xticklabels([f"level {l}" for l in lv]); ax.set_ylim(0, 1.05); ax.set_ylabel("success rate"); ax.legend(fontsize=7); ax.set_title(f"Dispatcher success by difficulty ({disp['mode']})", fontsize=9)
    fig.text(.5, .01, stamp, ha="center", fontsize=6.5); fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(os.path.join(FIG, "fig_dispatcher.png"), dpi=170); plt.close(fig)
    R["runtime_seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(RES, "results.json"), "w") as fh: json.dump(R, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    log(f"done in {R['runtime_seconds']} s -> results/results.json")
    return R
