"""run_tower.py - one command that reproduces every result of the semester project.

    python run_tower.py            # all four tasks (about 1 minute)
    python run_tower.py --days 20  # more simulated days for tighter confidence intervals

Output goes to results/tower/ (tables as CSV/JSON, figures as PNG). Every file carries the group stamp.
"""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import loader as D
from algorithms.tower import risk as R, rival_task as RT, simulation as SIM, dispatcher as DISP, csp as C
from algorithms.tower.csp import FleetCSP, make_parcels
from algorithms.tower.state import Tower

OUT = os.path.join(D.ROOT, "results", "tower")


def write_csv(name, rows, stamp):
    if not rows: return
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        f.write(f"# {stamp}\n"); names = list(dict.fromkeys(k for r in rows for k in r)); w = csv.DictWriter(f, fieldnames=names, restval=""); w.writeheader(); w.writerows(rows)


def write_json(name, obj, stamp):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump({"stamp": stamp, "data": obj}, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def figure(name, stamp, draw, size=(7, 4)):
    fig, ax = plt.subplots(figsize=size); draw(ax); fig.text(0.01, 0.01, stamp, fontsize=6, color="#555"); fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(OUT, name), dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--days", type=int, default=20); ap.add_argument("--games", type=int, default=40); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); inst = D.load_instance(); stamp = D.stamp(inst); print(stamp); t0 = time.time()
    T = Tower(inst); S = T.settings; print(f"project settings ({S['source']}): fleet {S['fleet_size']}, slots {S['time_slots']}, bays {S['charging_bays']}, parcels/day {S['parcels_per_day']}, risk causes {S['risk_causes']}, lambda {S['risk_factor']}, events {S['disruption_events']}")
    write_json("project_settings.json", {**S, "slot_length": T.L, "max_per_vehicle": FleetCSP(make_parcels(inst, S, T.planner, S["parcels_per_day"], T.seed), S, T.planner, T.L).max_per}, stamp)

    print("\n== Task 1: rival agent =="); rep = RT.rival_report(inst, games=a.games, max_depth=6)
    write_csv("task1_pruning.csv", rep["pruning"], stamp); write_csv("task1_games.csv", [rep["summary"]] + rep["by_slip"] + rep["by_agent_depth"], stamp); write_csv("task1_weight_tuning.csv", rep["tuning"], stamp); write_json("task1_report.json", rep, stamp)
    s = rep["summary"]; print(f"{s['games']} games: win {s['win_rate']} {s['win_ci']}, draw {s['draw_rate']}, loss {s['loss_rate']} {s['loss_ci']}; replanned in {s['replan_rate']:.0%} of games")
    figure("task1_nodes.png", stamp, lambda ax: (ax.plot([r["depth"] for r in rep["pruning"]], [r["minimax_nodes"] for r in rep["pruning"]], "o-", label="Minimax"),
           ax.plot([r["depth"] for r in rep["pruning"]], [r["alphabeta_our_ordering"] for r in rep["pruning"]], "s-", label="Alpha-Beta"), ax.set_yscale("log"), ax.set_xlabel("depth"), ax.set_ylabel("nodes searched"), ax.legend(), ax.set_title("Task 1: nodes per depth")))

    print("\n== Task 2: fleet scheduling =="); rows = []
    stress_seed = T.seed
    for name, n, kw in (("daily", S["parcels_per_day"], {}), ("stress", S["stress_parcels"], {"allow_base": 0.9, "max_factor": 1.3})):
        parcels = make_parcels(inst, S, T.planner, n, T.seed)
        for method in ("backtracking", "min-conflicts"):
            csp = FleetCSP(parcels, S, T.planner, T.L, **kw); r = csp.backtracking(time_limit=20) if method == "backtracking" else csp.min_conflicts(seed=T.seed, time_limit=20)
            rows.append({"instance": name, "parcels": n, "method": method, "solved": r["success"], "assignments_tried": r["assignments_tried"], "seconds": r["seconds"], "rule_violations": len(csp.check(r["assignment"])) if r["success"] else "n/a"})
            print(rows[-1])
    for k in range(40):                                  # an over-constrained day: backtracking proves that no schedule exists
        tight = make_parcels(inst, S, T.planner, S["stress_parcels"], T.seed + k)
        if (lambda r: not r["success"] and not r["aborted"])(FleetCSP(tight, S, T.planner, T.L, allow_base=0.5, max_factor=1.2).backtracking(node_limit=20000, time_limit=5)): break
    big = make_parcels(inst, S, T.planner, 115, T.seed + 7)
    for name, parcels, kw, lim in (("over-constrained", tight, {"allow_base": 0.5, "max_factor": 1.2}, 10), ("scaling (115 parcels)", big, {"allow_base": 1.2, "max_factor": 1.3}, 10)):
        for method in ("backtracking", "min-conflicts"):
            csp = FleetCSP(parcels, S, T.planner, T.L, **kw); r = csp.backtracking(node_limit=400000, time_limit=lim) if method == "backtracking" else csp.min_conflicts(seed=T.seed, max_steps=40000 if name != "over-constrained" else 8000, time_limit=lim)
            rows.append({"instance": name, "parcels": len(parcels), "method": method, "solved": r["success"], "assignments_tried": r["assignments_tried"], "seconds": r["seconds"], "rule_violations": len(csp.check(r["assignment"])) if r["success"] else "n/a"}); print(rows[-1])
    write_csv("task2_csp.csv", rows, stamp); write_csv("task2_constraints.csv", C.constraint_table(S), stamp)
    sched = T.schedule(); write_json("task2_schedule.json", sched, stamp)

    print("\n== Task 3: delivery risk =="); m = T.model
    write_json("task3_tables.json", m.cpt_tables(), stamp); write_json("task3_graph.json", m.graph(), stamp)
    qrows = [{"query": lab, "exact": round(m.exact(q, ev)[st], 4)} for lab, q, ev, st in R.standard_queries(m)]; write_csv("task3_queries.csv", qrows, stamp)
    ea = R.explaining_away(m); print(ea["text"]); write_json("task3_explaining_away.json", ea, stamp)
    samp = R.sampling_vs_exact(m, repeats=30); write_csv("task3_sampling_vs_exact.csv", samp, stamp)
    for r in samp[:4]: print(f"  {r['query'][:44]:44s} n={r['n']:>6}  exact {r['exact']:.3f}  rejection {r['estimate']:.3f}  accepted {r['accepted']}")
    ex = T.route_change_example(); write_json("task3_route_change.json", ex, stamp)
    figure("task3_sampling_error.png", stamp, lambda ax: [ax.bar([i + (0.4 if n == 100000 else 0) for i in range(len(samp) // 2)], [r["mean_abs_error"] or 0 for r in samp if r["n"] == n], 0.4, label=f"{n} samples") for n in (1000, 100000)] + [ax.set_ylabel("mean |error| vs exact"), ax.set_xticks(range(len(samp) // 2)), ax.legend(), ax.set_title("Task 3: rejection sampling vs exact inference")])

    print("\n== Task 4: dispatcher =="); suite = DISP.run_suite(T, DISP.get_llm(None, seed=T.seed))
    write_csv("task4_dispatcher.csv", [{"request": r["request"], "expected_tool": r["expected_tool"], "final_tool": r["tool"], "args": json.dumps(r["args"]), "incidents": "; ".join(i["kind"] + ": " + i["text"] for i in r["incidents"]), "answer": r["answer"]} for r in suite["rows"]], stamp)
    print({k: v for k, v in suite.items() if k != "rows"})
    print(f"\n== Task 4: C0 / C1 / C2 over {a.days} days =="); cmp = SIM.compare(inst, S, T.model, days=a.days, seed=100)
    rows = [{"config": c, "label": v["label"], **{f"{k}_mean": v[k][0] for k in ("on_time_rate", "route_cost", "interceptions")}, **{f"{k}_ci95": f"[{v[k][1]}, {v[k][2]}]" for k in ("on_time_rate", "route_cost", "interceptions")}} for c, v in cmp["table"].items()]
    write_csv("task4_configurations.csv", rows, stamp); write_json("task4_compare.json", cmp, stamp)
    for r in rows: print(r)
    # lambda sweep: where does risk-aware routing (C2) start to help or hurt compared with C1? paired by day, 95% CI of the difference
    import numpy as np
    base_pl = SIM.Planner(inst); Lsl = SIM.slot_length(inst, base_pl); nd = max(a.days, 30); lam_rows = []
    c1 = [SIM.run_day(inst, S, T.model, 100 + d, "C1", L=Lsl, base_planner=base_pl) for d in range(nd)]
    for lam in (0.0, 0.5, S["risk_factor"], 2.5, 4.0, 6.0):
        S2 = dict(S, plan_lambda=lam); c2 = [SIM.run_day(inst, S2, T.model, 100 + d, "C2", L=Lsl, base_planner=base_pl) for d in range(nd)]
        row = {"lambda": lam, "days": nd}
        for key in ("on_time_rate", "route_cost", "late"):
            diff = np.array([b[key] - a_[key] for a_, b in zip(c1, c2)], float); m = diff.mean(); h = 1.96 * diff.std(ddof=1) / np.sqrt(nd)
            row[f"{key}_C2_minus_C1"] = round(float(m), 4); row[f"{key}_ci95"] = f"[{m - h:.4f}, {m + h:.4f}]"
        lam_rows.append(row); print(row)
    write_csv("task4_lambda_sweep.csv", lam_rows, stamp); write_json("task4_lambda_sweep.json", lam_rows, stamp)
    figure("task4_lambda_sweep.png", stamp, lambda ax: (ax.errorbar([r["lambda"] for r in lam_rows], [r["on_time_rate_C2_minus_C1"] for r in lam_rows], yerr=[1.96 * 0 + (float(r["on_time_rate_ci95"].strip("[]").split(",")[1]) - r["on_time_rate_C2_minus_C1"]) for r in lam_rows], marker="o", capsize=3), ax.axhline(0, color="gray", ls="--"), ax.set_xlabel("risk factor lambda"), ax.set_ylabel("on-time rate: C2 minus C1")))
    figure("task4_on_time.png", stamp, lambda ax: (ax.bar(list(cmp["table"]), [v["on_time_rate"][0] for v in cmp["table"].values()], yerr=[[v["on_time_rate"][0] - v["on_time_rate"][1] for v in cmp["table"].values()], [v["on_time_rate"][2] - v["on_time_rate"][0] for v in cmp["table"].values()]], capsize=6, color=["#999", "#1c6", "#c22"]), ax.set_ylim(0, 1), ax.set_ylabel("on-time rate (95% CI)"), ax.set_title(f"Task 4: configurations over {a.days} days")))
    print(f"\nDone in {time.time() - t0:.0f} s. Files are in {OUT}\n{stamp}")


if __name__ == "__main__":
    main()
