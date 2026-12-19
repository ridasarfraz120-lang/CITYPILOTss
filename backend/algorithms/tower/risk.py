"""tower/risk.py - Task 3: delivery risk with a Bayesian network.

The simulator below is the "real world". The network never sees these formulas: its tables are estimated by counting
simulated deliveries. Exact inference uses pgmpy; rejection sampling is our own numpy code.
"""
import math, time
import numpy as np
from .settings import ZONES, CORRIDORS, zone_grid

W_STATES, R_STATES, C_STATES, B_STATES, D_STATES = ["clear", "rain"], ["no", "yes"], ["low", "medium", "high"], ["no", "yes"], ["no", "yes"]
ZONE_CONGESTION = np.array([-0.4, -0.8, 0.5, -0.3, 1.7, 0.0, -0.1, -0.7, 0.6])      # the centre jams most
ZONE_CAUSE1 = np.array([0.05, 0.05, 0.30, 0.05, 0.30, 0.40, 0.05, 0.05, 0.25])
ZONE_CAUSE2 = np.array([0.05, 0.10, 0.10, 0.20, 0.25, 0.10, 0.20, 0.10, 0.05])
DELAY_EXTRA = 1.0                                                               # default only; the simulation uses the instance risk factor


def _sig(x):
    return 1 / (1 + np.exp(-x))


def true_congestion_probs(w, r, z):
    """P(low, medium, high) for arrays w (0/1), r (0/1), z (zone index)."""
    off = ZONE_CONGESTION[z]
    lm = -0.2 + 0.9 * r + 0.5 * w + off; lh = -1.4 + 1.6 * r + 0.7 * w + off
    e = np.stack([np.ones_like(lm), np.exp(lm), np.exp(lh)], axis=-1)   # 'low' is the reference state (weight 1)
    return e / e.sum(axis=-1, keepdims=True)


def true_p_delay(w, c, k1, k2):
    return _sig(-3.3 + 0.9 * w + 1.7 * c + 1.4 * k1 + 1.1 * k2)


def simulate_records(n, seed):
    """n simulated deliveries: weather, rush hour, congestion, the two risk causes and whether the stretch was delayed."""
    rng = np.random.default_rng(seed)
    w = (rng.random(n) < 0.30).astype(int); r = (rng.random(n) < 0.35).astype(int); z = rng.integers(0, 9, n)
    p = true_congestion_probs(w, r, z); u = rng.random(n)[:, None]; c = (u > np.cumsum(p, axis=1)).sum(axis=1)
    k1 = (rng.random(n) < ZONE_CAUSE1[z]).astype(int); k2 = (rng.random(n) < ZONE_CAUSE2[z]).astype(int)
    d = (rng.random(n) < true_p_delay(w, c, k1, k2)).astype(int)
    return {"Weather": w, "Rush": r, "Zone": z, "Congestion": c, "Cause1": k1, "Cause2": k2, "Delay": d}


def camel(s):
    return "".join(x.title() for x in s.split("_"))


class RiskModel:
    def __init__(self, causes):
        self.causes = list(causes)
        self.names = {"Weather": "Weather", "Rush": "RushHour", "Zone": "Zone", "Congestion": "Congestion", "Cause1": camel(causes[0]), "Cause2": camel(causes[1]), "Delay": "Delay"}
        self.keys = {v: k for k, v in self.names.items()}
        self.states = {"Zone": ZONES, "Weather": W_STATES, "Rush": R_STATES, "Congestion": C_STATES, "Cause1": B_STATES, "Cause2": B_STATES, "Delay": D_STATES}
        self.parents = {"Weather": [], "Rush": [], "Zone": [], "Cause1": ["Zone"], "Cause2": ["Zone"], "Congestion": ["Weather", "Rush", "Zone"], "Delay": ["Weather", "Congestion", "Cause1", "Cause2"]}
        self.order = ["Weather", "Rush", "Zone", "Cause1", "Cause2", "Congestion", "Delay"]
        self.cpt = {}; self.counts = {}; self.n_records = 0; self._cache = {}; self._pg = None

    def key(self, name):
        return name if name in self.states else self.keys[name]

    # ---- learning by counting (back-off smoothing) ----
    def learn(self, n=20000, seed=7, strength=2.0):
        rec = simulate_records(n, seed); self.n_records = n
        for v in self.order:
            ps = self.parents[v]; shape = [len(self.states[p]) for p in ps] + [len(self.states[v])]
            cnt = np.zeros(shape)
            idx = tuple(rec[p] for p in ps) + (rec[v],)
            np.add.at(cnt, idx, 1)
            self.counts[v] = cnt
            # back-off smoothing, not a flat +1: a rarely seen parent combination falls back on the node's overall distribution (no meaningless 0.5 rows)
            marg = cnt.reshape(-1, cnt.shape[-1]).sum(axis=0) + 1.0; marg = marg / marg.sum()
            self.cpt[v] = (cnt + strength * marg) / (cnt.sum(axis=-1, keepdims=True) + strength)
        self._cache.clear(); self._pg = None
        return self

    def cpt_tables(self):
        out = []
        for v in self.order:
            ps = self.parents[v]; arr = self.cpt[v]; rows = []
            if not ps: rows.append({"given": {}, "p": {s: round(float(arr[i]), 4) for i, s in enumerate(self.states[v])}, "n": int(self.counts[v].sum())})
            else:
                for combo in np.ndindex(*arr.shape[:-1]):
                    rows.append({"given": {self.names[p]: self.states[p][i] for p, i in zip(ps, combo)},
                                 "p": {s: round(float(arr[combo][i]), 4) for i, s in enumerate(self.states[v])}, "n": int(self.counts[v][combo].sum())})
            out.append({"node": self.names[v], "parents": [self.names[p] for p in ps], "states": self.states[v], "rows": rows})
        return out

    def graph(self):
        return {"nodes": [{"id": self.names[v], "states": self.states[v]} for v in self.order],
                "edges": [{"from": self.names[p], "to": self.names[v]} for v in self.order for p in self.parents[v]]}

    # ---- exact inference with pgmpy (own enumerator as a cross-check) ----
    def pgmpy_model(self):
        if self._pg is not None: return self._pg
        try:
            from pgmpy.models import DiscreteBayesianNetwork as BN
        except ImportError:
            from pgmpy.models import BayesianNetwork as BN
        from pgmpy.factors.discrete import TabularCPD
        m = BN([(self.names[p], self.names[v]) for v in self.order for p in self.parents[v]])
        for v in self.order:
            ps = self.parents[v]; arr = self.cpt[v]; k = len(self.states[v])
            vals = arr.reshape(-1, k).T if ps else arr.reshape(k, 1)
            m.add_cpds(TabularCPD(self.names[v], k, vals, evidence=[self.names[p] for p in ps] or None,
                                  evidence_card=[len(self.states[p]) for p in ps] or None,
                                  state_names={self.names[x]: self.states[x] for x in [v] + ps}))
        m.check_model(); self._pg = m
        return m

    def exact(self, query, evidence=None):
        """P(query | evidence) as {state: prob}. query/evidence use node names or internal keys."""
        q = self.key(query); ev = {self.key(k): v for k, v in (evidence or {}).items()}
        ck = (q, tuple(sorted(ev.items())))
        if ck in self._cache: return self._cache[ck]
        try:
            from pgmpy.inference import VariableElimination
            f = VariableElimination(self.pgmpy_model()).query([self.names[q]], evidence={self.names[k]: v for k, v in ev.items()}, show_progress=False)
            res = {s: round(float(f.values[i]), 10) for i, s in enumerate(f.state_names[self.names[q]])}      # rounded: pgmpy picks its elimination order from string sets, which differs per run at 1e-16
        except Exception:
            res = self.enumerate_exact(q, ev)
        self._cache[ck] = res
        return res

    def enumerate_exact(self, q, ev):
        tot = {s: 0.0 for s in self.states[q]}
        for combo in np.ndindex(*[len(self.states[v]) for v in self.order]):
            asg = {v: self.states[v][i] for v, i in zip(self.order, combo)}
            if any(asg[k] != s for k, s in ev.items()): continue
            p = 1.0
            for v in self.order:
                idx = tuple(self.states[pp].index(asg[pp]) for pp in self.parents[v]) + (self.states[v].index(asg[v]),)
                p *= self.cpt[v][idx]
            tot[asg[q]] += float(p)
        z = sum(tot.values())
        return {s: round(x / z, 10) for s, x in tot.items()}

    # ---- rejection sampling, written by us ----
    def sample(self, n, rng):
        out = {}
        for v in self.order:
            ps = self.parents[v]; arr = self.cpt[v]
            probs = arr[tuple(out[p] for p in ps)] if ps else np.broadcast_to(arr, (n, len(arr)))
            u = rng.random(n)[:, None]
            out[v] = np.minimum((u > np.cumsum(probs, axis=1)).sum(axis=1), len(self.states[v]) - 1)
        return out

    def rejection(self, query, evidence, n, seed=0):
        q = self.key(query); ev = {self.key(k): v for k, v in (evidence or {}).items()}
        rng = np.random.default_rng(seed); s = self.sample(n, rng)
        keep = np.ones(n, bool)
        for k, v in ev.items(): keep &= s[k] == self.states[k].index(v)
        acc = int(keep.sum())
        if acc == 0: return {"estimate": None, "accepted": 0, "n": n}
        cnt = np.bincount(s[q][keep], minlength=len(self.states[q]))
        return {"estimate": {st: float(cnt[i] / acc) for i, st in enumerate(self.states[q])}, "accepted": acc, "n": n}

    # ---- risk for planning ----
    def p_delay(self, evidence):
        return self.exact("Delay", evidence)["yes"]

    def zone_risk(self, weather, rush, zones_state, observe_cause2=False):
        """P(delay) for each of the 9 zones. Observed: weather, rush, congestion, cause 1. Cause 2 stays hidden unless observed."""
        out = []
        for z in range(9):
            st = zones_state[z]
            ev = {"Zone": ZONES[z], "Weather": W_STATES[weather], "Rush": R_STATES[rush], "Congestion": C_STATES[st["c"]], "Cause1": B_STATES[st["k1"]]}
            if observe_cause2: ev["Cause2"] = B_STATES[st["k2"]]
            out.append(self.p_delay(ev))
        return out


def risk_multiplier(inst, zone_p, lam):
    zg = zone_grid(*np.asarray(inst["terrain_grid"]).shape)
    return 1.0 + lam * np.asarray(zone_p)[zg]


def sample_zone_state(rng, weather, rush):
    """The hidden state of every zone at some moment (what the real world looks like)."""
    out = []
    for z in range(9):
        p = true_congestion_probs(np.array([weather]), np.array([rush]), np.array([z]))[0]
        c = int((rng.random() > np.cumsum(p)).sum()); c = min(c, 2)
        out.append({"c": c, "k1": int(rng.random() < ZONE_CAUSE1[z]), "k2": int(rng.random() < ZONE_CAUSE2[z])})
    return out


def true_zone_delay(weather, zone_state):
    return [float(true_p_delay(weather, s["c"], s["k1"], s["k2"])) for s in zone_state]


def standard_queries(model):
    c1, c2 = model.names["Cause1"], model.names["Cause2"]
    qs = [
        ("P(Delay=yes | Weather=rain, RushHour=yes)", "Delay", {"Weather": "rain", "Rush": "yes"}, "yes"),
        ("P(Delay=yes | Weather=clear, RushHour=no)", "Delay", {"Weather": "clear", "Rush": "no"}, "yes"),
        (f"P(Delay=yes | Congestion=high, {c1}=yes)", "Delay", {"Congestion": "high", "Cause1": "yes"}, "yes"),
        ("P(Congestion=high | Delay=yes)", "Congestion", {"Delay": "yes"}, "high"),
        ("P(Delay=yes | Zone=centre, Weather=rain, RushHour=yes)", "Delay", {"Zone": "centre", "Weather": "rain", "Rush": "yes"}, "yes"),
    ]
    return qs


def explaining_away(model):
    c = model.names["Cause1"]
    prior = model.exact("Cause1")["yes"]
    given_delay = model.exact("Cause1", {"Delay": "yes"})["yes"]
    given_delay_cong = model.exact("Cause1", {"Delay": "yes", "Congestion": "high"})["yes"]
    given_delay_low = model.exact("Cause1", {"Delay": "yes", "Congestion": "low"})["yes"]
    return {"cause": c, "prior": prior, "given_delay": given_delay, "given_delay_and_high_congestion": given_delay_cong, "given_delay_and_low_congestion": given_delay_low,
            "text": f"A delay makes {c} more likely ({prior:.2f} to {given_delay:.2f}). Once we also see heavy congestion, congestion explains the delay and {c} falls to {given_delay_cong:.2f}."}


def sampling_vs_exact(model, sizes=(1000, 100000), repeats=30, seed=11):
    rows = []
    for label, q, ev, state in standard_queries(model):
        ex = model.exact(q, ev)[state]
        for n in sizes:
            one = model.rejection(q, ev, n, seed=seed)
            est = one["estimate"][state] if one["estimate"] else None
            errs = []
            for k in range(repeats):
                r = model.rejection(q, ev, n, seed=seed + 1 + k)
                if r["estimate"]: errs.append(abs(r["estimate"][state] - ex))
            rows.append({"query": label, "n": n, "exact": ex, "estimate": est, "abs_error": None if est is None else abs(est - ex), "accepted": one["accepted"],
                         "mean_abs_error": float(np.mean(errs)) if errs else None})
    return rows


# ---------------------------------------------------------------- live run (streamed, one event per step) ----
SAMPLE_STEPS = (100, 300, 1000, 3000, 10000, 30000, 100000)
LEARN_STEPS = (500, 2000, 5000, 10000, 20000)


def stream_query(model, query, evidence, state, sizes=SAMPLE_STEPS, seed=3):
    """Rejection sampling with a growing number of samples. Yields the running estimate next to the exact answer, so the page can show it settle."""
    ex = model.exact(query, evidence)[state]
    yield {"event": "exact", "exact": ex, "state": state}
    for n in sizes:
        r = model.rejection(query, evidence, n, seed=seed)
        est = r["estimate"][state] if r["estimate"] else None
        yield {"event": "step", "n": n, "estimate": est, "accepted": r["accepted"], "exact": ex, "error": None if est is None else abs(est - ex)}
    yield {"event": "query_done"}


def _zone_updates(m, situations):
    """Per-zone delay risk from the model learned so far, for the situation of the map and for the route example, so both maps change while the tables are counted."""
    if not situations: return {}
    out = {}
    for key, (w, r, zs) in situations.items(): out[key] = [round(float(x), 3) for x in m.zone_risk(w, r, zs)]
    return out


def stream_risk(model, repeats=30, seed=11, situations=None, records=None):
    """The whole Task 3 run, streamed: learn the tables by counting, answer the questions exactly, check every one by rejection sampling, explaining away, then the repeated-sampling table row by row."""
    t0 = time.time(); causes = model.causes
    yield {"event": "start", "records": model.n_records, "nodes": len(model.order), "queries": len(standard_queries(model)), "repeats": repeats}
    # 1. learning by counting: the same tables, learned from more and more simulated deliveries
    probe = ("P(Delay=yes | Weather=rain, RushHour=yes)", "Delay", {"Weather": "rain", "Rush": "yes"}, "yes")
    steps = LEARN_STEPS if not records else tuple(sorted({max(100, int(records * f)) for f in (0.025, 0.1, 0.25, 0.5, 1.0)}))     # the page can choose how many simulated deliveries the tables are learned from
    for n in steps:
        m = RiskModel(causes).learn(n=n, seed=7)
        yield {"event": "learn", "n": n, "total": steps[-1], "label": probe[0], "tables": m.cpt_tables(), **_zone_updates(m, situations), "p": m.exact(probe[1], probe[2])[probe[3]], "delay_rate": float(m.counts["Delay"].sum(axis=tuple(range(m.counts["Delay"].ndim - 1)))[1] / n) if m.counts["Delay"].ndim else None}
    # 2. every standard question: exact first, then the sampling estimate settling towards it
    for qi, (label, q, ev, st) in enumerate(standard_queries(model)):
        yield {"event": "query", "i": qi, "label": label}
        for e in stream_query(model, q, ev, st):
            yield {**e, "i": qi, "label": label} if e["event"] != "query_done" else {"event": "query_done", "i": qi}
    # 3. explaining away
    ea = explaining_away(model)
    yield {"event": "explain", "ea": ea}
    # 4. repeated sampling: one row per (query, sample size), filled repeat by repeat
    for label, q, ev, state in standard_queries(model):
        ex = model.exact(q, ev)[state]
        for n in (1000, 100000):
            one = model.rejection(q, ev, n, seed=seed); est = one["estimate"][state] if one["estimate"] else None
            errs = []
            for k in range(repeats):
                r = model.rejection(q, ev, n, seed=seed + 1 + k)
                if r["estimate"]: errs.append(abs(r["estimate"][state] - ex))
                if k % 5 == 4 or k == repeats - 1:
                    yield {"event": "row", "query": label, "n": n, "exact": ex, "estimate": est, "abs_error": None if est is None else abs(est - ex), "accepted": one["accepted"],
                           "mean_abs_error": float(np.mean(errs)) if errs else None, "k": k + 1, "repeats": repeats}
    yield {"event": "done", "ms": int((time.time() - t0) * 1000)}
