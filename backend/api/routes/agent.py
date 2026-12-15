"""api/routes/agent.py - The LLM dispatcher: tools, streaming run, evaluation, provider settings and background jobs.
"""
import json, os, time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
import threading, uuid
from fastapi import APIRouter
from data import loader as D
from algorithms import search as S, llm_agent as L
from ..schemas import DispatchReq, EvalReq, JobReq, LLMConfig
from ..core import current, to_py

router = APIRouter()
JOBS: dict = {}          # background evaluation jobs by id


POOL = ThreadPoolExecutor(max_workers=2)


@router.post("/api/dispatch")
def dispatch(req: DispatchReq):
    inst = current()
    try: llm = L.get_llm(seed=req.seed if req.seed is not None else abs(hash(req.request)) % 10_000, config=req.llm.model_dump() if req.llm else None)
    except L.LLMError as e: return {"error": str(e), "trace": [], "tool_calls": 0, "invalid": [], "route": [], "mode": req.llm.provider if req.llm else "mock"}
    fut = POOL.submit(L.run_request, inst, (0, req.level, req.request, {}), llm, req.validation)
    try: ctx, final = fut.result(timeout=40)               # e.g. UCS + fuel on a big city can take very long
    except FutTimeout: return {"error": "planning took longer than 40 s (try A* / fewer twists / a smaller city)", "trace": [], "tool_calls": 0, "invalid": [], "route": [], "mode": os.environ.get("OEL_LLM", "mock")}
    route = S.cells_visited_by_plan(ctx.last_problem, ctx.last_result.action_list) if ctx.last_result is not None and ctx.last_result.found_solution else []
    return to_py({"trace": final["trace"], "tool_calls": final["tool_calls"], "answer": final.get("answer"), "invalid": final.get("invalid", []), "route": route,
                  "last_args": ctx.last_args, "mode": (req.llm.provider if req.llm and req.llm.provider else os.environ.get("OEL_LLM", "mock")), "llm_error": final.get("llm_error"), "stamp": D.stamp(inst)})


@router.get("/api/agent/tools")
def agent_tools():
    """What is bound to the LLM: every tool (Pydantic model) + the exact system prompt."""
    tools = []
    for name, model in L.TOOL_MODELS.items():
        sch = model.model_json_schema(); defs = sch.get("$defs", {})
        tools.append({"name": name, "doc": (model.__doc__ or "").strip(), "args": [{"name": k, "type": L.langgraph_agent._type_text(v, defs), "required": k in sch.get("required", [])} for k, v in sch.get("properties", {}).items()]})
    return {"tools": tools, "system_prompt": L.system_prompt()}


<<<<<<< HEAD
@router.get("/api/agent/graph")
def agent_graph():
    """The real LangGraph graph: the build steps and the nodes/edges read back from the compiled graph."""
    import time as _t
    t0 = _t.time(); g = L.build_graph(None, None, True)
    return {**L.langgraph_agent.describe_graph(g), "compile_ms": round((_t.time() - t0) * 1000, 1)}


=======
>>>>>>> origin/main
@router.post("/api/agent/stream")
def agent_stream(req: DispatchReq):
    """Runs ONE request through the LangGraph agent and streams every step as it happens (NDJSON): llm_wait -> llm_reply -> validation -> tool -> ... -> done."""
    import queue, threading, time as _t
    from fastapi.responses import StreamingResponse
    inst = current()
    line = lambda **e: json.dumps(to_py(e)) + "\n"

    def gen():
        mode = req.llm.provider if req.llm and req.llm.provider else os.environ.get("OEL_LLM", "mock")
        try: llm = L.get_llm(seed=req.seed if req.seed is not None else abs(hash(req.request)) % 10_000, config=req.llm.model_dump() if req.llm else None)
        except L.LLMError as e: yield line(event="error", message=str(e)); return
        q = queue.Queue()

        def worker():
            try:
                ctx = L.Context(inst, 0); llm.start(req.level, req.request, ctx.n_stops)
<<<<<<< HEAD
                _c0 = _t.time(); graph = L.build_graph(llm, ctx, req.validation)
                q.put(line(event="compile", compile_ms=round((_t.time() - _c0) * 1000, 1), **L.langgraph_agent.describe_graph(graph)))
=======
                graph = L.build_graph(llm, ctx, req.validation)
>>>>>>> origin/main
                st = {"request": req.request, "level": req.level, "trace": [], "retries": 0, "step": 0, "tool_calls": 0, "invalid": [], "feedback": ""}
                q.put(line(event="start", request=req.request, n_stops=ctx.n_stops, validation=req.validation, mode=mode, model=(req.llm.model if req.llm else None)))
                clock = {"t": _t.time(), "t0": _t.time()}
                def wait(retry=False):
                    clock["t"] = _t.time()
                    q.put(line(event="llm_wait", step=st["step"] + 1, retry=retry, prompt=L.user_message(ctx.n_stops, req.request, st["trace"], st["feedback"])))
                wait()
                for chunk in graph.stream(st, {"recursion_limit": 40}, stream_mode="updates"):
                    for node, upd in chunk.items():
                        ms = int((_t.time() - clock["t"]) * 1000); st.update(upd); p = st.get("pending") or {}
                        if node == "think":
                            q.put(line(event="llm_reply", step=st["step"], ms=ms, raw=getattr(llm, "last_raw", None), thought=p.get("thought", ""), action=p.get("action"), args=p.get("args") or {}, llm_error=st.get("llm_error")))
                            clock["t"] = _t.time()
                        elif node == "validate":
                            ok = upd.get("route") == "act"; errs = [] if ok else (st["invalid"][-1]["errors"] if st["invalid"] else [])
                            q.put(line(event="validation", step=st["step"], ok=ok, skipped=not req.validation, errors=errs, aborted=upd.get("route") == "abort"))
                            if upd.get("route") == "think": wait(retry=True)
                            clock["t"] = _t.time()
                        elif node == "act":
                            t = st["trace"][-1]
                            q.put(line(event="tool", step=st["step"], ms=ms, action=t["action"], args=t["args"], observation=t["observation"], data=t.get("data"), final=t["action"] == "final_answer"))
                            if upd.get("route") == "think": wait()
                route = S.cells_visited_by_plan(ctx.last_problem, ctx.last_result.action_list) if ctx.last_result is not None and ctx.last_result.found_solution else []
                q.put(line(event="done", answer=st.get("answer"), tool_calls=st["tool_calls"], rejected=len(st["invalid"]), steps=st["step"], route=route, llm_error=st.get("llm_error"), total_ms=int((_t.time() - clock["t0"]) * 1000)))
            except Exception as e:
                q.put(line(event="error", message=f"{type(e).__name__}: {e}"))
            finally:
                q.put(None)

        threading.Thread(target=worker, daemon=True).start()
        while True:
            try: item = q.get(timeout=150)
            except queue.Empty: yield line(event="error", message="no answer for 150 s (planning or the LLM is too slow)"); return
            if item is None: return
            yield item

    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/api/requests")
def requests_list():
    return [{"id": r[0], "level": r[1], "text": r[2]} for r in L.REQUESTS]


@router.post("/api/dispatch/eval")
def dispatch_eval(req: EvalReq):
    inst = D.load_instance()                                  # always the OFFICIAL (small) instance: the 20 requests include UCS + fuel, far too slow on a big city
    ev = L.evaluate_dispatcher(inst, repeats=max(1, min(10, req.repeats)))
    return to_py({"summary": ev["summary"], "rows": ev["rows"], "incident_counts": ev["incident_counts"], "mode": ev["mode"], "stamp": D.stamp(inst)})


@router.get("/api/llm/providers")
def llm_providers():
    return [{"id": k, **{x: v[x] for x in ("label", "base_url", "key_url", "default_model", "needs_key", "note") if x in v}, "supported": v.get("supported", True), "rpm": v.get("rpm")} for k, v in L.PROVIDERS.items()]


def _cfg(c: "LLMConfig | None"):
    return L.resolve_config(c.model_dump() if c else None)


@router.post("/api/llm/models")
def llm_models(c: LLMConfig):
    try:
        cfg = _cfg(c); cfg["model"] = cfg["model"] or "x"; return {"models": L.list_models(cfg)}
    except L.LLMError as e: return {"error": str(e), "models": []}


@router.post("/api/llm/test")
def llm_test(c: LLMConfig):
    try: return L.test_connection(_cfg(c))
    except L.LLMError as e: return {"ok": False, "error": str(e)}


@router.post("/api/jobs/dispatch_eval")
def job_dispatch_eval(req: JobReq):
    """Evaluate all 20 requests (direct vs raw vs validated) with the configured provider in the background (a real model takes minutes)."""
    try: cfg_all = req.llm.model_dump() if req.llm else None; real = L.resolve_config(cfg_all)["provider"] != "mock"
    except L.LLMError as e: return {"error": str(e)}
    jid = uuid.uuid4().hex[:10]; JOBS[jid] = {"status": "running", "i": 0, "n": len(L.REQUESTS), "rid": None, "result": None, "cancel": False, "real": real, "started": time.time()}
    inst = D.load_instance()

    def work():
        j = JOBS[jid]
        try:
            ev = L.evaluate_dispatcher(inst, repeats=max(1, min(10, req.repeats)), use_real=real, llm_config=cfg_all, progress=lambda i, n, rid: j.update(i=i, n=n, rid=rid), stop=lambda: j["cancel"])
            j["result"] = {k: ev[k] for k in ("summary", "rows", "incident_counts", "mode", "provider", "aborted", "llm_errors")}; j["result"]["stamp"] = D.stamp(inst)
            if real and not ev["aborted"] and not os.environ.get("OEL_TEST"):          # tests use a fake provider: never save its numbers as results
                os.makedirs(os.path.join(D.ROOT, "results"), exist_ok=True); json.dump({**j["result"], "traces": ev["traces"]}, open(os.path.join(D.ROOT, "results", "real_llm_eval.json"), "w"), indent=1, default=str)
            j["status"] = "cancelled" if ev["aborted"] else "done"
        except Exception as e:                                   # never leak the key: only our own messages
            j["status"] = "error"; j["error"] = str(e) if isinstance(e, L.LLMError) else type(e).__name__
    threading.Thread(target=work, daemon=True).start()
    return {"job": jid, "real": real}


@router.get("/api/jobs/{jid}")
def job_status(jid: str):
    j = JOBS.get(jid)
    return {"error": "unknown job"} if not j else {k: j.get(k) for k in ("status", "i", "n", "rid", "result", "error", "real")} | {"seconds": round(time.time() - j["started"], 1)}


@router.post("/api/jobs/{jid}/cancel")
def job_cancel(jid: str):
    if jid in JOBS: JOBS[jid]["cancel"] = True
    return {"ok": True}
