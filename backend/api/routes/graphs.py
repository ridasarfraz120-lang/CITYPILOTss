"""api/routes/graphs.py - seaborn / matplotlib pictures for Tasks 1-4 of the Control Tower (PNG, and animated GIF for the game and the cost race).
Every picture carries the full names and CMS IDs, and is built from the same results the tables show. Pictures are cached per city and sent with an ETag,
so a weak connection downloads each one once."""
import hashlib, io, threading
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation, patches
import numpy as np, pandas as pd, seaborn as sns
from fastapi import APIRouter, Request, Response
from data import loader as D
from algorithms.tower import rival_task as RT, simulation as SIM
from algorithms.tower.state import get_tower
from ..core import current
from . import tower as TW

router = APIRouter()
LOCK = threading.Lock()
PAL = {"a": "#6366f1", "b": "#14b8a6", "c": "#f97316", "d": "#ec4899", "ink": "#1e1b4b", "mu": "#64748b"}
CFG = {"C0": PAL["c"], "C1": PAL["a"], "C2": PAL["b"]}
LABEL = {"C0": "C0  planner only", "C1": "C1  + CSP schedule", "C2": "C2  + risk-aware routes"}

GRAPHS = [
    {"id": "t1_pruning.png", "task": 1, "title": "Nodes searched: Minimax vs Alpha-Beta", "line": "Shorter bars are better. The labels show how many nodes pruning saves with our move ordering."},
    {"id": "t1_game.gif", "task": 1, "title": "One game, animated", "line": "Blue is our truck, red is the rival, the star is the parcel. Grey blocks are houses and water.", "animated": True},
    {"id": "t1_slip.png", "task": 1, "title": "What slipping and search depth do to winning", "line": "The line is the win rate and the shaded band is its 95% confidence interval."},
    {"id": "t2_csp.png", "task": 2, "title": "Scheduling: backtracking vs min-conflicts", "line": "Fewer assignments tried is better. A cross means the method found no complete schedule."},
    {"id": "t3_risk.png", "task": 3, "title": "Explaining away in the risk network", "line": "A delay makes a festival more likely. Seeing heavy congestion explains the delay, so the festival becomes less likely again."},
    {"id": "t4_compare.png", "task": 4, "title": "C0 vs C1 vs C2 over the same days", "line": "Left: parcels on time (higher is better). Middle: route cost per day. Right: parcels late per day (lower is better). Whiskers are 95% intervals."},
    {"id": "t4_race.gif", "task": 4, "title": "The cost race, day by day (animated)", "line": "Each line adds up route cost over the days. The dots show how many parcels each plan delivered on time so far.", "animated": True},
]


def _setup():
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0, rc={"axes.edgecolor": "#cbd5e1", "grid.color": "#e2e8f0", "axes.titleweight": "bold", "axes.titlesize": 13})


def _foot(fig, text):
    fig.tight_layout(rect=(0, .06, 1, 1)); fig.text(0.5, 0.012, text, ha="center", va="bottom", fontsize=8, color=PAL["mu"])


def _png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=140, bbox_inches="tight", facecolor="white"); plt.close(fig); return b.getvalue()


def _gif(fig, update, frames, fps):
    import tempfile, os
    ani = animation.FuncAnimation(fig, update, frames=frames, interval=1000 / fps)
    f = tempfile.NamedTemporaryFile(suffix=".gif", delete=False); f.close()
    try:
        ani.save(f.name, writer=animation.PillowWriter(fps=fps), dpi=80, savefig_kwargs={"facecolor": "white"}); plt.close(fig)
        return open(f.name, "rb").read()
    finally:
        os.unlink(f.name)


def _compare(t):
    k = (TW.get_key(), "compare")
    if k in TW._CACHE and TW._CACHE[k].get("days"): return TW._CACHE[k]
    return TW.cached("compare_graph", lambda: SIM.compare(t.inst, t.settings, t.model, days=10, seed=100, events=True))


# ------------------------------------------------------------------ Task 1
def t1_pruning(inst, stamp, arena):
    rep = TW.cached(("rival", 40, arena), lambda: RT.rival_report(inst, games=40, max_depth=6, arena=arena))
    df = pd.DataFrame(rep["pruning"]); m = df.melt(id_vars="depth", value_vars=["minimax_nodes", "alphabeta_no_ordering", "alphabeta_our_ordering"], var_name="method", value_name="nodes")
    m["method"] = m["method"].map({"minimax_nodes": "Minimax", "alphabeta_no_ordering": "Alpha-Beta", "alphabeta_our_ordering": "Alpha-Beta + our move ordering"})
    fig, ax = plt.subplots(figsize=(9.5, 4.8)); _setup()
    sns.barplot(data=m, x="depth", y="nodes", hue="method", palette=[PAL["c"], PAL["a"], PAL["b"]], ax=ax, saturation=1, edgecolor="white")
    top = m.groupby("depth")["nodes"].max().to_dict()
    for i, r in df.iterrows(): ax.text(i, top[r["depth"]] * 1.03, f"saves {r['saved_pct_our_ordering']:.0f}%", ha="center", fontsize=9, fontweight="bold", color=PAL["b"])
    ax.margins(y=.14); ax.set_xlabel("search depth (plies)"); ax.set_ylabel("nodes searched"); ax.set_title(f"Pruning on the {rep['arena']}x{rep['arena']} arena ({rep['walls']} walls)"); ax.legend(title="", frameon=False, loc="upper left")
    _foot(fig, stamp); return _png(fig)


def t1_game(inst, stamp, arena):
    tr = RT.play_trace(inst, seed=1, arena=arena); N = tr["window"]; fr = tr["frames"]
    fig, ax = plt.subplots(figsize=(5.4, 5.6)); _setup(); ax.set_aspect("equal")

    def draw(i):
        ax.clear(); ax.set_xlim(-.5, N - .5); ax.set_ylim(N - .5, -.5); ax.set_xticks(range(N)); ax.set_yticks(range(N)); ax.tick_params(labelsize=6); ax.grid(True, color="#e2e8f0", lw=.6)
        for (r, c) in tr["blocked"]: ax.add_patch(patches.Rectangle((c - .5, r - .5), 1, 1, color="#94a3b8"))
        pr, pc = tr["parcel"]; ax.scatter([pc], [pr], marker="*", s=420, color="#facc15", edgecolor="#a16207", zorder=3)
        k = min(i, len(fr) - 1); f = fr[k]
        a = np.array([x["agent"] for x in fr[:k + 1]]); r_ = np.array([x["rival"] for x in fr[:k + 1]])
        ax.plot(a[:, 1], a[:, 0], color=PAL["a"], lw=2, alpha=.5); ax.plot(r_[:, 1], r_[:, 0], color=PAL["d"], lw=2, alpha=.5)
        ax.scatter([a[-1, 1]], [a[-1, 0]], s=330, color=PAL["a"], zorder=4); ax.text(a[-1, 1], a[-1, 0], "you", color="white", ha="center", va="center", fontsize=7, fontweight="bold", zorder=5)
        ax.scatter([r_[-1, 1]], [r_[-1, 0]], s=330, color=PAL["d"], zorder=4); ax.text(r_[-1, 1], r_[-1, 0], tr["rival_type"][0].upper(), color="white", ha="center", va="center", fontsize=8, fontweight="bold", zorder=5)
        end = f.get("event"); ax.set_title(f"turn {f['turn']}" + (f"  -  {end.upper()}" if end in ("win", "loss") else ""), color=(PAL["b"] if end == "win" else PAL["d"] if end == "loss" else PAL["ink"]))
        fig.text(0.5, 0.01, stamp, ha="center", fontsize=6, color=PAL["mu"])
    frames = list(range(len(fr))) + [len(fr) - 1] * 4
    return _gif(fig, draw, frames, 2)


def t1_slip(inst, stamp, arena):
    rep = TW.cached(("rival", 40, arena), lambda: RT.rival_report(inst, games=40, max_depth=6, arena=arena))
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3)); _setup()
    for ax, rows, key, xl, col in ((axs[0], rep["by_slip"], "slip", "slip probability", PAL["d"]), (axs[1], rep["by_agent_depth"], "agent_depth", "our search depth", PAL["a"])):
        d = pd.DataFrame(rows); x = d[key].astype(float).values; y = d["win_rate"].values * 100
        lo = np.array([c[0] for c in d["win_ci"]]) * 100; hi = np.array([c[1] for c in d["win_ci"]]) * 100
        ax.fill_between(x, lo, hi, color=col, alpha=.18); sns.lineplot(x=x, y=y, marker="o", color=col, ax=ax, lw=2.4, markersize=8)
        for xi, yi in zip(x, y): ax.text(xi, yi + 4, f"{yi:.0f}%", ha="center", fontsize=8, color=PAL["ink"])
        ax.set_ylim(0, 112); ax.set_xlabel(xl); ax.set_ylabel("win rate (%)"); ax.set_xticks(x)
    axs[0].set_title("Effect of slipping"); axs[1].set_title("Effect of our search depth")
    _foot(fig, stamp); return _png(fig)


# ------------------------------------------------------------------ Task 2, 3
def t2_csp(inst, stamp, arena):
    rows = TW.csp_compare()["rows"]; d = pd.DataFrame(rows)
    d["instance"] = d["instance"].str.replace(" (no solution)", "", regex=False).str.replace("scaling test ", "scaling ", regex=False)
    d["tried"] = d["assignments_tried"].clip(lower=1)
    fig, ax = plt.subplots(figsize=(10, 4.6)); _setup()
    sns.barplot(data=d, x="instance", y="tried", hue="method", palette=[PAL["a"], PAL["c"]], ax=ax, saturation=1, edgecolor="white"); ax.set_yscale("log")
    hues = [h.get_text() for h in ax.get_legend().get_texts()]
    for j, bar in enumerate(ax.patches[:len(d)]):
        r = d[(d["method"] == hues[j // d["instance"].nunique()]) & (d["instance"] == d["instance"].unique()[j % d["instance"].nunique()])].iloc[0]
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.12, "ok" if r["success"] else "x", ha="center", fontsize=11, fontweight="bold", color=PAL["b"] if r["success"] else PAL["d"])
    ax.set_xlabel(""); ax.set_ylabel("assignments tried (log scale)"); ax.set_title("Same schedules, two methods"); ax.legend(title="", frameon=False); plt.setp(ax.get_xticklabels(), rotation=10)
    _foot(fig, stamp); return _png(fig)


def t3_risk(inst, stamp, arena):
    ea = TW.risk_model()["explaining_away"]
    labs = ["before we see anything", "we see a delay", "delay + heavy congestion", "delay + light congestion"]
    vals = [ea["prior"], ea["given_delay"], ea["given_delay_and_high_congestion"], ea["given_delay_and_low_congestion"]]
    fig, ax = plt.subplots(figsize=(9.5, 4.2)); _setup()
    sns.barplot(x=[v * 100 for v in vals], y=labs, hue=labs, palette=[PAL["mu"], PAL["d"], PAL["b"], PAL["a"]], legend=False, ax=ax, saturation=1, orient="h")
    for i, v in enumerate(vals): ax.text(v * 100 + .4, i, f"{v * 100:.1f}%", va="center", fontweight="bold", color=PAL["ink"])
    ax.set_xlim(0, max(vals) * 100 * 1.25); ax.set_xlabel(f"probability of: {ea['cause']}"); ax.set_title(f"How likely is a {ea['cause'].lower()}?")
    _foot(fig, stamp); return _png(fig)


# ------------------------------------------------------------------ Task 4
def t4_compare(inst, stamp, arena):
    res = _compare(get_tower(inst)); tb = res["table"]; cfgs = [c for c in ("C0", "C1", "C2") if c in tb]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2)); _setup()
    for ax, key, title, scale in ((axs[0], "on_time_rate", "Parcels on time (%)", 100), (axs[1], "route_cost", "Route cost per day", 1), (axs[2], "late", "Parcels late per day", 1)):
        mean = np.array([tb[c][key][0] for c in cfgs]) * scale; lo = np.array([tb[c][key][1] for c in cfgs]) * scale; hi = np.array([tb[c][key][2] for c in cfgs]) * scale
        ax.bar(range(len(cfgs)), mean, color=[CFG[c] for c in cfgs], edgecolor="white", width=.62); ax.set_xticks(range(len(cfgs))); ax.set_xticklabels([c + "\n" + {"C0": "planner only", "C1": "+ CSP schedule", "C2": "+ risk-aware"}[c] for c in cfgs], fontsize=8.5); ax.errorbar(range(len(cfgs)), mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=PAL["ink"], capsize=6, lw=1.6)
        for i, v in enumerate(mean): ax.text(i, hi[i] + (hi.max() * .02), f"{v:.0f}" if scale == 1 and v > 20 else f"{v:.1f}" if scale == 1 else f"{v:.0f}%", ha="center", fontsize=9, fontweight="bold")
        ax.set_title(title); ax.set_ylim(0, hi.max() * 1.15)
    fig.suptitle(f"{tb[cfgs[0]]['days']} simulated days, same disruptions for every plan", fontsize=11, color=PAL["mu"], y=1.02)
    _foot(fig, stamp); return _png(fig)


def t4_race(inst, stamp, arena):
    res = _compare(get_tower(inst)); cfgs = ["C0", "C1", "C2"]
    per = {c: [x for grp in res["days"] for x in (grp if isinstance(grp, list) else [grp]) if x["config"] == c] for c in cfgs}; n = len(per["C0"])     # the result holds one list of days per plan
    cost = {c: np.cumsum([x["route_cost"] for x in per[c]]) for c in cfgs}
    ontime = {c: np.cumsum([x["on_time_rate"] for x in per[c]]) / np.arange(1, n + 1) * 100 for c in cfgs}
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3)); _setup(); x = np.arange(1, n + 1)

    def draw(i):
        k = min(i, n - 1)
        for ax in axs: ax.clear()
        for c in cfgs:
            axs[0].plot(x[:k + 1], cost[c][:k + 1], color=CFG[c], lw=2.6, label=LABEL[c]); axs[0].scatter([x[k]], [cost[c][k]], color=CFG[c], s=60, zorder=3)
            axs[1].plot(x[:k + 1], ontime[c][:k + 1], color=CFG[c], lw=2.6); axs[1].scatter([x[k]], [ontime[c][k]], color=CFG[c], s=60, zorder=3)
        axs[0].set_xlim(1, n); axs[0].set_ylim(0, max(v.max() for v in cost.values()) * 1.08); axs[0].set_title(f"Route cost added up (day {k + 1})"); axs[0].set_xlabel("day"); axs[0].legend(frameon=False, loc="upper left", fontsize=8)
        axs[1].set_xlim(1, n); axs[1].set_ylim(0, 100); axs[1].set_title("Share of parcels on time so far (%)"); axs[1].set_xlabel("day")
        fig.text(0.5, 0.005, stamp, ha="center", fontsize=6, color=PAL["mu"])
    return _gif(fig, draw, list(range(n)) + [n - 1] * 4, 3)


MAKERS = {"t1_pruning.png": t1_pruning, "t1_game.gif": t1_game, "t1_slip.png": t1_slip, "t2_csp.png": t2_csp, "t3_risk.png": t3_risk, "t4_compare.png": t4_compare, "t4_race.gif": t4_race}


@router.get("/api/tower/graphs")
def graph_list():
    return {"graphs": [{**g, "url": f"/api/tower/graph/{g['id']}"} for g in GRAPHS], "stamp": D.stamp(current())}


@router.get("/api/tower/graph/{name}")
def graph(name: str, request: Request, arena: int = RT.DEFAULT_ARENA):
    if name not in MAKERS: return Response(status_code=404)
    inst = current(); key = (TW.get_key(), "graph", name, arena)
    if key not in TW._CACHE:
        with LOCK: TW._CACHE[key] = MAKERS[name](inst, D.stamp(inst), arena)
    data = TW._CACHE[key]; etag = '"' + hashlib.md5(data).hexdigest()[:16] + '"'
    if request.headers.get("if-none-match") == etag: return Response(status_code=304, headers={"ETag": etag})
    return Response(content=data, media_type="image/gif" if name.endswith(".gif") else "image/png", headers={"ETag": etag, "Cache-Control": "public, max-age=300"})
