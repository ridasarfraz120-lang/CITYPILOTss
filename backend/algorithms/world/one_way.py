"""world/one_way.py - one-way streets (assigned twist). Rule: you may never drive AGAINST an arrow, i.e. a move is illegal if it is
opposite to the direction of the cell you leave or the cell you enter. Turning on or off a street is allowed."""
import random
from collections import deque

STEP = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def legal(dirs, a, b):
    """True if the single step a -> b does not go against an arrow at a or b."""
    against = (a[0] - b[0], a[1] - b[1])
    return all(STEP.get(dirs.get(c)) != against for c in (a, b))


def _reach(grid, blocked, dirs, src, backwards=False):
    seen, todo = {src}, deque([src])
    while todo:
        u = todo.popleft()
        for dr, dc in STEP.values():
            v = (u[0] + dr, u[1] + dc)
            if v in seen or not (0 <= v[0] < len(grid) and 0 <= v[1] < len(grid[0])) or int(grid[v[0]][v[1]]) in blocked: continue
            if legal(dirs, v, u) if backwards else legal(dirs, u, v): seen.add(v); todo.append(v)
    return seen


def one_way_map(instance, share=0.25, road_code=0):
    """{cell: 'U'|'D'|'L'|'R'} in straight runs on about `share` of the road cells, seeded by the generated grid.
    A run is kept only if the start and all reachable stops can still drive to each other."""
    grid = [[int(x) for x in row] for row in instance["terrain_grid"]]
    blocked = set(instance.get("blocked_terrain_codes", [3]))
    rng = random.Random(str(grid))
    roads = [(r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if v == road_code]
    start = tuple(instance["start_cell"])
    must = {tuple(s) for s in instance["delivery_stops"]} & _reach(grid, blocked, {}, start)
    dirs, order = {}, roads[:]
    rng.shuffle(order)
    for cell in order:
        if len(dirs) >= share * len(roads): break
        name = rng.choice("UDLR"); dr, dc = STEP[name]; trial = dict(dirs)
        for i in range(rng.randint(2, 4)):
            c = (cell[0] + dr * i, cell[1] + dc * i)
            if c not in roads or c in trial: break
            trial[c] = name
        if must <= _reach(grid, blocked, trial, start) and must <= _reach(grid, blocked, trial, start, True): dirs = trial
    return dirs
