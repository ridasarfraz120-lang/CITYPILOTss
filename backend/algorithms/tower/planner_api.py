"""tower/planner_api.py - the two functions every project task calls: plan(start, goals) and cost(a, b).

Costs are the OEL step costs (terrain cost of the cell you move into). A risk map multiplies them by (1 + lambda * P(delay)).
oel_astar_cost() runs the real OEL A* on the same question, so the tests can prove both give the same answer.
"""
import heapq, itertools, math
import numpy as np
from algorithms.world.one_way import legal, one_way_map

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


class Planner:
    def __init__(self, inst, risk_mult=None, closed=(), forbidden_codes=(), allow_cells=(), one_way=False):
        self.dirs = one_way_map(inst) if one_way else {}
        grid = np.asarray(inst["terrain_grid"]); self.rows, self.cols = grid.shape
        costs = {int(k): float(v) for k, v in inst["terrain_costs"].items()}
        blocked = set(inst.get("blocked_terrain_codes", [3]))
        base = np.full(grid.shape, np.inf)
        for code, c in costs.items():
            if code not in blocked: base[grid == code] = c
        keep = {tuple(c): base[tuple(c)] for c in allow_cells}
        for code in forbidden_codes: base[grid == code] = np.inf
        for c, v in keep.items(): base[c] = v                       # a stop on forbidden terrain can still be reached
        self.base = base
        self.risk_mult = None if risk_mult is None else np.asarray(risk_mult, dtype=float)
        self.closed = set(map(tuple, closed))
        self.grid = base * (self.risk_mult if self.risk_mult is not None else 1.0)
        for r, c in self.closed: self.grid[r, c] = np.inf
        self._cache = {}

    def with_risk(self, risk_mult):
        return Planner_from(self, risk_mult, self.closed)

    def with_closed(self, cells):
        return Planner_from(self, self.risk_mult, set(self.closed) | set(map(tuple, cells)))

    def _field(self, src):
        src = tuple(src)
        if src in self._cache: return self._cache[src]
        dist = np.full((self.rows, self.cols), np.inf); par = {}
        dist[src] = 0.0; heap = [(0.0, src)]
        while heap:
            d, (r, c) = heapq.heappop(heap)
            if d > dist[r, c]: continue
            for dr, dc in MOVES:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    w = self.grid[nr, nc]
                    if w != math.inf and d + w < dist[nr, nc] and legal(self.dirs, (r, c), (nr, nc)):
                        dist[nr, nc] = d + w; par[(nr, nc)] = (r, c); heapq.heappush(heap, (d + w, (nr, nc)))
        self._cache[src] = (dist, par)
        return self._cache[src]

    def to_field(self, target):
        """Cost to reach `target` from every cell (reverse Dijkstra), so a vehicle can walk downhill without re-planning each step."""
        target = tuple(target); key = ("to", target)
        if key in self._cache: return self._cache[key]
        dist = np.full((self.rows, self.cols), np.inf); dist[target] = 0.0; heap = [(0.0, target)]
        while heap:
            d, (r, c) = heapq.heappop(heap)
            if d > dist[r, c]: continue
            w = self.grid[r, c]                      # moving into (r, c) costs w
            for dr, dc in MOVES:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols and self.grid[nr, nc] != math.inf and d + w < dist[nr, nc] and legal(self.dirs, (nr, nc), (r, c)):
                    dist[nr, nc] = d + w; heapq.heappush(heap, (d + w, (nr, nc)))
        self._cache[key] = dist
        return dist

    def next_step(self, pos, target):
        pos = tuple(pos)
        if pos == tuple(target): return pos
        dist = self.to_field(target); best, bv = None, math.inf
        for dr, dc in MOVES:
            n = (pos[0] + dr, pos[1] + dc)
            if 0 <= n[0] < self.rows and 0 <= n[1] < self.cols and self.grid[n] != math.inf and legal(self.dirs, pos, n):
                v = self.grid[n] + dist[n]
                if v < bv: best, bv = n, v
        return best

    def neighbours(self, pos):
        return [(pos[0] + dr, pos[1] + dc) for dr, dc in MOVES if 0 <= pos[0] + dr < self.rows and 0 <= pos[1] + dc < self.cols and legal(self.dirs, tuple(pos), (pos[0] + dr, pos[1] + dc)) and self.grid[pos[0] + dr, pos[1] + dc] != math.inf]

    def cost(self, a, b):
        return float(self._field(a)[0][tuple(b)])

    def path(self, a, b):
        a, b = tuple(a), tuple(b); dist, par = self._field(a)
        if dist[b] == math.inf: return None
        out = [b]
        while out[-1] != a: out.append(par[out[-1]])
        return out[::-1]

    def plan(self, start, goals, first=None, order=None, return_to=None):
        """Cheapest tour: start -> every goal -> (optionally back to return_to). `first` / `order` force the opening stops."""
        start = tuple(start); goals = [tuple(g) for g in goals]
        prefix = [tuple(g) for g in (order or ([first] if first else [])) if tuple(g) in goals]
        rest = [g for g in goals if g not in prefix]
        cur = prefix[-1] if prefix else start
        tail = self._best_order(cur, rest, return_to)
        seq = prefix + tail
        legs, total, pos, cells = [], 0.0, start, [start]
        for g in seq + ([tuple(return_to)] if return_to else []):
            c = self.cost(pos, g)
            if c == math.inf: return {"found": False, "order": seq, "cost": math.inf, "path": [], "legs": []}
            p = self.path(pos, g); legs.append({"from": list(pos), "to": list(g), "cost": c}); cells += p[1:]; total += c; pos = g
        return {"found": True, "order": seq, "cost": total, "path": cells, "legs": legs}

    def _best_order(self, cur, goals, return_to):
        n = len(goals)
        if n <= 1: return list(goals)
        d0 = [self.cost(cur, g) for g in goals]
        dm = [[self.cost(a, b) for b in goals] for a in goals]
        dr = [self.cost(g, return_to) if return_to else 0.0 for g in goals]
        if n <= 9:                                                       # exact Held-Karp
            full = (1 << n) - 1; best = {}
            for i in range(n): best[(1 << i, i)] = (d0[i], None)
            for mask in range(1, full + 1):
                for last in range(n):
                    if (mask, last) not in best: continue
                    base = best[(mask, last)][0]
                    for nxt in range(n):
                        if mask & (1 << nxt): continue
                        key = (mask | (1 << nxt), nxt); v = base + dm[last][nxt]
                        if key not in best or v < best[key][0]: best[key] = (v, last)
            end = min(range(n), key=lambda i: best.get((full, i), (math.inf,))[0] + dr[i])
            seq, mask, last = [], full, end
            while last is not None:
                seq.append(last); prev = best[(mask, last)][1]; mask ^= (1 << last); last = prev
            return [goals[i] for i in reversed(seq)]
        order, left, pos = [], set(range(n)), None                     # long runs: nearest neighbour, then 2-opt
        while left:
            i = min(left, key=lambda k: d0[k] if pos is None else dm[pos][k]); order.append(i); left.discard(i); pos = i
        improved = True
        while improved:
            improved = False
            for i, j in itertools.combinations(range(len(order)), 2):
                new = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                if self._tour_len(d0, dm, dr, new) < self._tour_len(d0, dm, dr, order) - 1e-9: order, improved = new, True
        return [goals[i] for i in order]

    @staticmethod
    def _tour_len(d0, dm, dr, o):
        return d0[o[0]] + sum(dm[a][b] for a, b in zip(o, o[1:])) + dr[o[-1]]


def Planner_from(p, risk_mult, closed):
    q = Planner.__new__(Planner)
    q.rows, q.cols, q.base, q.dirs = p.rows, p.cols, p.base, p.dirs
    q.risk_mult = None if risk_mult is None else np.asarray(risk_mult, dtype=float); q.closed = set(closed)
    q.grid = q.base * (q.risk_mult if q.risk_mult is not None else 1.0)
    for r, c in q.closed: q.grid[r, c] = np.inf
    q._cache = {}
    return q


def plan(inst, start, goals, **kw):
    return Planner(inst).plan(start, goals, **kw)


def cost(inst, a, b):
    return Planner(inst).cost(a, b)


def oel_astar_cost(inst, start, goals):
    """The OEL planner (A* with our heuristic) on the same question: used to check that Planner.plan is equally cheap."""
    from algorithms.search.problem import DeliveryProblem
    from algorithms.search.runner import run_algorithm
    sub = dict(inst); sub["start_cell"] = tuple(start); sub["delivery_stops"] = [tuple(g) for g in goals]
    res = run_algorithm(DeliveryProblem(sub, twists=()), "astar", "ours")
    return res
