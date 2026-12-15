"""api/routes/instance.py - Instances (official / generated / painted / moved) and the group (names + CMS IDs).
"""
import os
import numpy as np
from fastapi import Request
from fastapi import APIRouter
from data import loader as D
from map import city_generator as M
from ..schemas import GenerateReq, GroupReq, InstanceUse, MoveReq, PaintReq, RestoreReq
from ..core import STATE, current, to_py

router = APIRouter()


def _admin_ok(request):
    """Optional protection of the editing endpoints on a public server: set OEL_ADMIN_TOKEN, the UI then asks for it."""
    tok = os.environ.get("OEL_ADMIN_TOKEN", "")
    return (not tok) or request.headers.get("x-admin-token", "") == tok


def twist_json(tw):
    """Twist settings as plain JSON for the UI (fuel, rush_hour, traffic need no conversion)."""
    return dict(tw)


def style_of(inst):
    grid = np.asarray(inst["terrain_grid"]); style = inst.get("style_grid")
    return np.vectorize({0: 0, 1: 2, 2: 4, 3: 6, 4: 7}.get)(grid) if style is None else np.asarray(style)


def _params(inst, grid, style):
    """The values the sliders / header show: the generator settings when the city was generated, otherwise measured from the map itself."""
    g = inst.get("generator") or {}; st = np.asarray(style); n = max(1, st.size)
    ids = sum(int("".join(ch for ch in str(i) if ch.isdigit()) or 0) for _, i in inst["group_members"])
    water = round(100 * float(g["water"])) if "water" in g else round(100 * float((st == 5).sum()) / n)
    dens = round(100 * float(g["density"])) if "density" in g else round(100 * float((st == 6).sum()) / n)
    return {"size": int(grid.shape[0]), "stops": len(inst["delivery_stops"]), "water": int(water), "density": int(dens),
            "seed": int(g.get("seed", ids)), "id_sum": int(ids), "from": "generator" if g else "map",
            "instance_id": (inst.get("official") or {}).get("instance_id"), "obstacle_pct": round(100 * float((inst.get("official") or {}).get("obstacle_density", 0)), 1) or None,
            "assigned_twists": (inst.get("official") or {}).get("assigned_twists", []), "third_twist": (inst.get("official") or {}).get("third_twist")}


@router.get("/api/instance")
def get_instance():
    inst = current(); grid = np.asarray(inst["terrain_grid"])
    return to_py({"name": STATE["name"], "params": _params(inst, grid, style_of(inst)), "rows": grid.shape[0], "cols": grid.shape[1], "terrain": grid, "style": style_of(inst),
                  "zone": inst.get("zone_grid", np.zeros_like(grid)), "road_class": inst.get("road_class_grid", np.zeros_like(grid)),
                  "costs": inst["terrain_costs"], "blocked_codes": inst["blocked_terrain_codes"], "start": inst["start_cell"], "stops": inst["delivery_stops"],
                  "rival_type": inst["rival_type"], "rival_depth": inst["rival_depth_limit"], "slip": inst["slip_probability"],
                  "members": inst["group_members"], "stamp": D.stamp(inst), "twists": twist_json(inst.get("twists", {})), "weights": inst["evaluation_weights"],
                  "game": {"window": inst["game_window_size"], "parcel": inst["game_parcel_cell"], "blocked": inst["game_blocked_cells"],
                           "agent_start": inst["game_agent_start"], "rival_start": inst["game_rival_start"]}})


@router.post("/api/instance/use")
def use_instance(req: InstanceUse):
    path = D.data_path("instance.pkl") if req.which == "official" else (D.data_path("instance_city.pkl") if os.path.exists(D.data_path("instance_city.pkl")) else D.data_path("instance.pkl"))
    STATE["inst"], STATE["name"] = D.load_instance(path), os.path.basename(path)
    return {"ok": True, "name": STATE["name"]}


@router.post("/api/instance/generate")
def generate(req: GenerateReq):
    base = current(); _src, _g = D.group_source()
    members = _g or (list(zip(req.names, req.ids)) if req.names and req.ids else base["group_members"])      # a saved group always wins over typed names
    inst = M.generate_city_instance(members, size=max(10, min(60, req.size)), blk=req.blk, water=req.water, density=req.density, n_stops=max(2, min(6, req.stops)), seed=req.seed)
    STATE["inst"], STATE["name"] = inst, "generated"
    return get_instance()


@router.post("/api/instance/paint")
def paint(req: PaintReq):
    """Live edit for the viva: change terrain cells; planners immediately see the new grid."""
    inst = current(); grid = np.asarray(inst["terrain_grid"]).copy(); style = style_of(inst).copy(); protected = {tuple(inst["start_cell"])} | {tuple(s) for s in inst["delivery_stops"]}
    for r, c, st in req.cells:
        if (r, c) in protected: continue
        style[r, c] = st; grid[r, c] = M.STYLE_TO_CODE[st]
    inst["terrain_grid"], inst["style_grid"] = grid, style
    return {"ok": True}


@router.post("/api/instance/move")
def move(req: MoveReq):
    """Move the depot or one delivery stop (viva: 'change a stop location')."""
    inst = current(); r, c = req.cell; grid = np.asarray(inst["terrain_grid"])
    if int(grid[r, c]) in inst["blocked_terrain_codes"]: return {"ok": False, "error": "that cell is blocked (water/house)"}
    taken = {tuple(inst["start_cell"])} | {tuple(s) for s in inst["delivery_stops"]}
    if (r, c) in taken: return {"ok": False, "error": "cell already used by the depot or a stop"}
    if req.kind == "start": inst["start_cell"] = (r, c)
    else: inst["delivery_stops"][req.index] = (r, c)
    return {"ok": True}


@router.post("/api/instance/restore")
def restore(req: RestoreReq):
    """Load a saved scenario (terrain styles + depot + stops) back into the current instance."""
    inst = current(); grid = np.asarray(inst["terrain_grid"])
    style = np.asarray(req.style)
    if style.shape != grid.shape: return {"ok": False, "error": f"saved scenario is {style.shape[0]}x{style.shape[1]}, current city is {grid.shape[0]}x{grid.shape[1]}"}
    inst["style_grid"] = style; inst["terrain_grid"] = np.vectorize(M.STYLE_TO_CODE.get)(style); inst["start_cell"] = tuple(req.start); inst["delivery_stops"] = [tuple(x) for x in req.stops]
    return {"ok": True}


def _group_json():
    src, g = D.group_source()
    cur = g or current()["group_members"]              # the saved group is the single source of truth
    placeholder = any(n.startswith("Member ") for n, _ in cur)
    return {"members": [{"name": n, "cms": i} for n, i in cur], "source": src, "configured": (not placeholder) and src != "pickle", "stamp": D.stamp(current()),
            "needs_token": bool(os.environ.get("OEL_ADMIN_TOKEN")), "persistent": src in ("env", "file"),
            "errors": D.validate_group([tuple(m) for m in cur])}


@router.get("/api/group")
def get_group():
    return _group_json()


@router.put("/api/group")
def put_group(req: GroupReq, request: Request):
    from fastapi.responses import JSONResponse
    if not _admin_ok(request): return JSONResponse({"detail": ["admin token required or wrong"]}, status_code=401)
    members = [(m.name.strip(), m.cms.strip()) for m in req.members]
    errs = D.validate_group(members)
    if errs: return JSONResponse({"detail": errs}, status_code=422)
    try: D.set_group(members, persist=req.persist)
    except OSError: D.set_group(members, persist=False)             # read-only disk: keep it in memory only
    if req.regenerate:
        from data.official import build_official_instance
        inst = build_official_instance(members)                         # official instance from the entered CMS ID(s) - one member is enough
        if req.save_city:                                               # persist it so a restart keeps the instance (tests pass save_city=False)
            try: D.save_instance(inst, D.data_path("instance.pkl"))
            except OSError: pass
        STATE["inst"], STATE["name"] = inst, "instance.pkl"
    else:
        D.apply_group(current())
    return _group_json()


@router.delete("/api/group")
def delete_group(request: Request):
    from fastapi.responses import JSONResponse
    if not _admin_ok(request): return JSONResponse({"detail": ["admin token required or wrong"]}, status_code=401)
    D.clear_group(); STATE["inst"] = None
    return _group_json()
