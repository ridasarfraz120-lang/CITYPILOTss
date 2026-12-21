"""search/problem.py - The delivery task as ONE search problem: state = (row, col, delivered stops, fuel, tick), actions, step cost, goal test, twists (fuel, rush hour, traffic). Also nodes, results and the measuring harness (nodes expanded, runtime, peak memory)."""
import math
import numpy as np
import time
import tracemalloc
from algorithms.world.one_way import legal, one_way_map


CUTOFF = "cutoff"
_TABLE_CACHE = {}          # distance tables shared by every problem with the same map (replans, repeated requests)


class DeliveryProblem:
    """The whole delivery task as ONE search problem.
    state  = (row, col, delivered stops, fuel left, tick)      fuel / tick are only used when the fuel / rush-hour twist is on
    action = UP, DOWN, LEFT, RIGHT                              step cost = terrain cost (+ twists)
    goal   = every delivery stop has been delivered."""
    MOVES = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}

    def __init__(self, instance, twists=None, constraints=None, start=None, delivered=None, start_state=None):
        """twists: iterable of twist names ('fuel', 'wind_drift', 'rush_hour', 'traffic'); constraints (dispatcher):
        {'forbidden_codes': set, 'order': [stop cells that must be delivered first, in order], 'extra_blocked': set, 'fuel_capacity': int, 'fuel_reserve': int}"""
        grid = np.array(instance["terrain_grid"]); self.rows, self.cols = grid.shape
        costs = {int(k): v for k, v in instance["terrain_costs"].items()}
        blocked = set(instance.get("blocked_terrain_codes", [3]))
        cons = constraints or {}
        self.forbidden = set(cons.get("forbidden_codes", ())) | blocked
        self.extra_blocked = set(map(tuple, cons.get("extra_blocked", ())))
        self.grid = grid
        stop_cells = set(map(tuple, instance["delivery_stops"]))           # "avoid mud / ford" cannot forbid a DESTINATION: a parcel that lies on mud must still be delivered
        self.cost_grid = [[float(costs[int(grid[r, c])]) if (int(grid[r, c]) not in self.forbidden or ((r, c) in stop_cells and int(grid[r, c]) not in blocked)) and (r, c) not in self.extra_blocked
                           and int(grid[r, c]) in costs else math.inf for c in range(self.cols)] for r in range(self.rows)]
        self.start_cell = tuple(start or instance["start_cell"]); self._start_state = start_state   # start_state lets a replan continue with the real fuel / time
        self.delivery_stops = frozenset(map(tuple, instance["delivery_stops"]))
        self.preset_delivered = frozenset(map(tuple, delivered or ())) & self.delivery_stops
        self.order = [tuple(c) for c in cons.get("order", ())]
        self.order_index = {c: i for i, c in enumerate(self.order)}
        self.twists = set(twists or ())
        tw = instance.get("twists", {})
        self.dirs = one_way_map(instance) if "one_way" in self.twists else {}
        self.fuel_on, self.rush_on, self.traffic_on = "fuel" in self.twists, "rush_hour" in self.twists, "traffic" in self.twists
        self.wind_on = "wind_drift" in self.twists
        if self.wind_on:                                      # twist 2 (assigned): wind drift = cost + transition change (see get_successors and drift_state)
            w = tw["wind_drift"]; self.wind_dir, self.headwind_extra, self.drift_prob = w["direction"], w["headwind_extra"], w["drift_prob"]
            self.headwind_move = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}[self.wind_dir]     # moving this way = against the wind
        if self.fuel_on:                                      # twist 1: fuel limit + charging stations
            self.capacity = cons.get("fuel_capacity", tw["fuel"]["capacity"]); self.stations = set(map(tuple, tw["fuel"]["stations"]))
            self.reserve = int(cons.get("fuel_reserve", 0))   # safety margin used while DRIVING (see fuel_safe): extra fuel kept on top of the distance to the nearest station
            self.slack = float(cons.get("fuel_slack", 0.0))   # risk-aware margin: slips and wind pushes waste moves, so the farther from a station, the more spare fuel
            self.safe_dist = self._station_burn_distance() if cons.get("fuel_safe") else None
        if self.rush_on:                                      # twist 2: rush hour = time-varying cost on roads
            r = tw["rush_hour"]; self.period, self.rush_len, self.road_mult = r["period"], r["rush_length"], r["road_multiplier"]
            self.road_code = 0
        self.traffic = tw["traffic"]["extra_cost"] if self.traffic_on else None      # twist 3 (our own): extra cost on busy cells
        finite = [v for row in self.cost_grid for v in row if v != math.inf]
        self.min_cost = min(finite) if finite else 1.0        # heuristics scale by this -> admissible (traffic and rush hour only ADD cost)

    def _station_burn_distance(self):
        """Fuel needed to drive from every cell to the NEAREST charging station (multi-source Dijkstra backwards from the stations; headwind moves burn more)."""
        import heapq
        dist = [[math.inf] * self.cols for _ in range(self.rows)]; heap = []
        for (r, c) in self.stations: dist[r][c] = 0; heap.append((0, r, c))
        heapq.heapify(heap)
        while heap:
            d, r, c = heapq.heappop(heap)
            if d > dist[r][c]: continue
            for name, (dr, dc) in self.MOVES.items():                    # predecessor (r-dr, c-dc) moves by `name` INTO (r, c)
                pr, pc = r - dr, c - dc
                if not (0 <= pr < self.rows and 0 <= pc < self.cols) or self.cost_grid[pr][pc] == math.inf or not legal(self.dirs, (pr, pc), (r, c)): continue
                nd = d + self.cost_grid[r][c]
                if nd < dist[pr][pc]: dist[pr][pc] = nd; heapq.heappush(heap, (nd, pr, pc))
        return dist

    def _distances_to_stops(self):
        """True cheapest costs to / between the delivery stops (Dijkstra on the terrain costs; walls and forbidden terrain respected, static traffic cost included).
        Two tables per stop, both valid lower bounds (headwind and rush hour only ADD cost, fuel / order only RESTRICT moves):
          directed   cost of driving FROM any cell TO the stop (exact: used for 'agent -> nearest stop');
          symmetric  edge weight = the cheaper of the two neighbours' entry costs, so it is a real metric (used for the MST between stops: this keeps h consistent)."""
        import heapq
        inf = math.inf
        w = [[(self.cost_grid[r][c] + (self.traffic[r][c] if self.traffic_on else 0)) if self.cost_grid[r][c] != inf else inf for c in range(self.cols)] for r in range(self.rows)]
        directed, sym = {}, {}
        for stop in self.delivery_stops:
            dd = [[inf] * self.cols for _ in range(self.rows)]; ds = [[inf] * self.cols for _ in range(self.rows)]
            dd[stop[0]][stop[1]] = 0.0; ds[stop[0]][stop[1]] = 0.0; h1 = [(0.0, stop[0], stop[1])]; h2 = [(0.0, stop[0], stop[1])]
            while h1:                                                       # backward Dijkstra: cost of entering every cell on the way to the stop
                d, r, c = heapq.heappop(h1)
                if d > dd[r][c]: continue
                for dr, dc in self.MOVES.values():
                    pr, pc = r - dr, c - dc                                 # predecessor that moves INTO (r, c)
                    if 0 <= pr < self.rows and 0 <= pc < self.cols and w[pr][pc] != inf and legal(self.dirs, (pr, pc), (r, c)):
                        nd = d + w[r][c]
                        if nd < dd[pr][pc]: dd[pr][pc] = nd; heapq.heappush(h1, (nd, pr, pc))
            while h2:
                d, r, c = heapq.heappop(h2)
                if d > ds[r][c]: continue
                for dr, dc in self.MOVES.values():
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols and w[nr][nc] != inf:
                        nd = d + min(w[r][c], w[nr][nc])
                        if nd < ds[nr][nc]: ds[nr][nc] = nd; heapq.heappush(h2, (nd, nr, nc))
            directed[stop], sym[stop] = dd, ds
        return directed, sym

    def _tables(self):
        t = self.__dict__.get("_stop_tables")
        if t is None:
            key = (tuple(map(tuple, self.cost_grid)), tuple(map(tuple, self.traffic)) if self.traffic_on else None, self.delivery_stops, tuple(sorted(self.dirs.items())))     # a replan after a slip has the same map: reuse the tables
            t = _TABLE_CACHE.get(key)
            if t is None:
                if len(_TABLE_CACHE) >= 12: _TABLE_CACHE.pop(next(iter(_TABLE_CACHE)))
                t = _TABLE_CACHE[key] = self._distances_to_stops()
            self._stop_tables = t
        return t

    def lb(self, a, b):
        """Symmetric lower bound between two cells (used by the MST between stops): cheapest terrain cost x Manhattan is the floor; when a or b is a stop the shortest-path metric is used."""
        base = self.min_cost * (abs(a[0] - b[0]) + abs(a[1] - b[1])); sym = self._tables()[1]
        t = sym.get(b)
        d = t[a[0]][a[1]] if t is not None else (sym[a][b[0]][b[1]] if a in sym else base)
        return d if d > base else base

    def lb_to_stop(self, cell, stop):
        """Lower bound on the cost of driving from `cell` to the delivery stop `stop`: the exact directed shortest-path cost (sees walls, water, expensive terrain, traffic)."""
        base = self.min_cost * (abs(cell[0] - stop[0]) + abs(cell[1] - stop[1])); d = self._tables()[0][stop][cell[0]][cell[1]]
        return d if d > base else base

    # -- search-problem interface
    def get_start_state(self):
        if self._start_state is not None: return self._start_state
        r, c = self.start_cell
        delivered = self.preset_delivered | (frozenset([self.start_cell]) & self.delivery_stops if self._deliverable(self.start_cell, self.preset_delivered) else frozenset())
        return (r, c, delivered, self.capacity if self.fuel_on else -1, 0)

    def is_goal(self, state):
        return state[2] == self.delivery_stops

    def _deliverable(self, cell, delivered):
        if cell not in self.delivery_stops:
            return False
        if cell in self.order_index:
            return all(p in delivered for p in self.order[:self.order_index[cell]])
        return all(p in delivered for p in self.order)       # stops outside the order list wait until it is complete

    def get_successors(self, state):
        row, column, delivered, fuel, tick = state
        out = []
        for name, (dr, dc) in self.MOVES.items():
            nr, nc = row + dr, column + dc
            if not (0 <= nr < self.rows and 0 <= nc < self.cols):
                continue
            base = self.cost_grid[nr][nc]
            if base == math.inf or not legal(self.dirs, (row, column), (nr, nc)):
                continue
            head = self.headwind_extra if (self.wind_on and name == self.headwind_move) else 0       # wind drift: a headwind move costs more time
            step = base + head + (self.traffic[nr][nc] if self.traffic_on else 0)
            if self.rush_on and int(self.grid[row, column]) == self.road_code and tick < self.rush_len:
                step = math.ceil(step * self.road_mult)       # rush hour: roads are slower during the first rush_len ticks
            nfuel = fuel
            if self.fuel_on:
                nfuel = fuel - base                           # fuel burnt = terrain cost (mud burns more); the headwind costs TIME (step cost), not fuel
                if nfuel < 0:
                    continue
                at_station = (nr, nc) in self.stations
                if self.safe_dist is not None and not at_station and nfuel < self.safe_dist[nr][nc] * (1 + self.slack) + self.reserve and not (delivered | ({(nr, nc)} if self._deliverable((nr, nc), delivered) else set())) == self.delivery_stops:
                    continue                                  # SAFE DRIVING (simulator replans only): never move to a cell from which no charging station is in fuel reach
                if at_station:
                    nfuel = self.capacity                     # charging station refills
            ntick = (tick + 1) % self.period if self.rush_on else 0
            ndel = delivered | {(nr, nc)} if self._deliverable((nr, nc), delivered) else delivered
            out.append((name, (nr, nc, ndel, nfuel, ntick), step))
        return out


    def drift_state(self, state):
        """TRANSITION-MODEL part of the wind-drift twist (used by the simulator, never by the planner): after a move the wind pushes the truck ONE extra cell
        towards the wind direction.  The push is free (the wind does the work: no cost, no fuel), the damage is the lost position - the plan is now wrong and the
        agent must replan.  Returns (new_state, 0.0), or None if the cell downwind is outside the map or blocked.
        Being pushed onto a delivery stop delivers that parcel; being pushed onto a charging station refuels."""
        if not self.wind_on: return None
        row, column, delivered, fuel, tick = state; dr, dc = self.MOVES[self.wind_dir]; nr, nc = row + dr, column + dc
        if not (0 <= nr < self.rows and 0 <= nc < self.cols) or self.cost_grid[nr][nc] == math.inf or not legal(self.dirs, (row, column), (nr, nc)): return None
        nfuel = self.capacity if (self.fuel_on and (nr, nc) in self.stations) else fuel
        ndel = delivered | {(nr, nc)} if self._deliverable((nr, nc), delivered) else delivered
        return (nr, nc, ndel, nfuel, tick), 0.0


# ------------------------------------------------------------------ shared building blocks
class SearchNode:
    __slots__ = ("state", "parent_node", "action_taken", "path_cost_so_far", "depth")

    def __init__(self, state, parent_node=None, action_taken=None, path_cost_so_far=0, depth=0):
        self.state, self.parent_node, self.action_taken = state, parent_node, action_taken
        self.path_cost_so_far, self.depth = path_cost_so_far, depth


def rebuild_action_list(goal_node):
    actions, node = [], goal_node
    while node.parent_node is not None:
        actions.append(node.action_taken); node = node.parent_node
    return list(reversed(actions))


def expand_node(problem, node):
    return [SearchNode(s, node, a, node.path_cost_so_far + c, node.depth + 1) for a, s, c in problem.get_successors(node.state)]


class SearchResult:
    def __init__(self, name):
        self.algorithm_name, self.found_solution, self.action_list, self.solution_cost = name, False, [], None
        self.nodes_expanded, self.largest_frontier_size, self.runtime_seconds, self.peak_memory_kilobytes = 0, 0, 0.0, 0.0
        self.states_stored, self.aborted_memory = 0, False


def measure(search_function, problem, name, **options):
    tracemalloc.start(); t0 = time.perf_counter()
    result = search_function(problem, name, **options)
    result.runtime_seconds = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    result.peak_memory_kilobytes = peak / 1024
    return result


def cells_visited_by_plan(problem, actions):
    r, c = problem.start_cell; cells = [(r, c)]
    for a in actions:
        dr, dc = DeliveryProblem.MOVES[a]; r, c = r + dr, c + dc
        cells.append((r, c))
    return cells


def fuel_dominated(done, node):
    """FUEL DOMINANCE.  Two states with the same cell, delivered set and time tick differ only in the fuel level.  If one that was ALREADY EXPANDED has at least as
    much fuel and at most the same cost g, then everything reachable from this node was reachable from it at no more cost: skip it (it cannot lead to a cheaper plan).
    Without this the fuel twist multiplies the state space by the tank size.  Returns True if the node is dominated, else records it as expanded."""
    s = node.state; key = (s[0], s[1], s[2], s[4]); g = node.path_cost_so_far; seen = done.setdefault(key, [])
    for fuel, g_prev in seen:
        if fuel >= s[3] and g_prev <= g: return True
    seen.append((s[3], g)); return False
