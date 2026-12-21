"""One-way streets: legality, optimality and agreement between the two planners."""
import random
import pytest
from algorithms.search.problem import DeliveryProblem, cells_visited_by_plan
from algorithms.search.runner import run_algorithm
from algorithms.tower.planner_api import Planner
from algorithms.world.one_way import legal


def make(seed):
    rng = random.Random(seed)
    grid = [[rng.choice([0, 0, 0, 0, 1]) for _ in range(7)] for _ in range(7)]
    grid[0][0] = grid[6][6] = grid[0][6] = 0
    return {"terrain_grid": grid, "terrain_costs": {0: 1, 1: 3}, "blocked_terrain_codes": [9],
            "start_cell": (0, 0), "delivery_stops": [(6, 6), (0, 6)], "twists": {}}


def test_cannot_drive_against_an_arrow():
    dirs = {(0, 1): "R"}
    assert legal(dirs, (0, 0), (0, 1)) and legal(dirs, (0, 1), (1, 1))
    assert not legal(dirs, (0, 1), (0, 0)) and not legal(dirs, (0, 2), (0, 1))


@pytest.mark.parametrize("seed", range(30))
def test_astar_is_optimal_legal_and_matches_planner(seed):
    inst = make(seed)
    problem = DeliveryProblem(inst, twists={"one_way"})
    a, u = run_algorithm(problem, "astar", "ours"), run_algorithm(problem, "ucs")
    assert a.found_solution and a.solution_cost == u.solution_cost
    cells = cells_visited_by_plan(problem, a.action_list)
    assert all(legal(problem.dirs, x, y) for x, y in zip(cells, cells[1:]))
    assert Planner(inst, one_way=True).plan((0, 0), inst["delivery_stops"])["cost"] == a.solution_cost
