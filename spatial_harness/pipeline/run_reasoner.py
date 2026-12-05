"""The engine-grounded Spatial Harness Reasoner over a given map.

The policy-only counterpart of AlphaApollo's ``evolving_main`` (``run_problem``, without
verifier or evolving rounds). Single-agent, trainer-free: the
policy emits <mujoco_code>, the MuJoCo engine renders a viewpoint from the map, and the
rendered image re-enters the next turn; the answer is scored by the record's configured
LLM judge.

There is no command line here: the entries call :func:`run_reasoner` with the release
settings (``spatial_harness/common/native_route.py``). Rendering needs a headless
GL backend (``MUJOCO_GL=egl``).
"""

from __future__ import annotations

import collections
import json
import hashlib
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from alphaapollo.core.environments.spatial_reasoning.utils.path_resolver import image_root
from spatial_harness.pipeline.run_baselines import (
    close_agent,
    derive_final_answer_text,
    load_jsonl,
    run_one as run_independent_vlm,
)

from alphaapollo.core.environments.spatial_reasoning.reasoner.manager import SpatialReasoningEnvManager
from alphaapollo.core.environments.spatial_reasoning.reasoner.boundary import actual_image_delivery
from alphaapollo.core.environments.spatial_reasoning.utils.dataset_loader import load_spatial_problems
from alphaapollo.core.environments.spatial_reasoning.utils.llm_judge import apply_verdict
from alphaapollo.core.generation.multimodal_agent import MultimodalAgent
from spatial_harness.pipeline.final_answer import (
    INVALID_FORCED_ANSWER,
    INVALID_FORCED_CHOICE,
    _choice_task,
    _generation_trace,
    _re_has_tool,
    _recognized_final_choice,
    check_final_answer,
    final_answer_rule,
    has_answer,
    recognized_final_answer,
)

# MindCube categories in reporting order.
CATEGORIES = ("rotation", "among", "around")


def _trace_obs(obs: dict | None) -> dict:
    obs = obs or {}
    return {
        "text": obs.get("text"),
        "images": list(obs.get("images") or []),
        "engine_image_indices": sorted(obs.get("engine_image_indices") or []),
    }


def run_problem(manager: SpatialReasoningEnvManager, agent: MultimodalAgent, problem: dict, max_steps: int) -> dict:
    """One Reasoner rollout; every request carries the original images and the latest engine view."""
    obs, info = manager.reset(problem)
    actions_trace = []
    steps_trace = []
    n_tool_calls = 0
    n_env_steps = 0
    finalization_trace = None
    n_finalization_requests = 0
    forced_ok = False
    choice_task = _choice_task(problem)
    err = None
    try:
        for step_idx in range(max_steps):
            step_trace = {
                "step_idx": step_idx,
                "pre_obs": _trace_obs(obs),
                "model_request": None,
                "model_action_raw": None,
                "model_action": None,
                "forced_answer": False,
                "has_answer": False,
                "tool_tag_present": False,
                "tool_called": False,
                "tool_metadata": None,
                "tool_observation_text": None,
                "tool_image_path": None,
                "reward": None,
                "done": None,
                "won": None,
                "post_obs": None,
                "error": None,
            }
            agent.last_generation_result = None
            agent.last_request_trace = None
            action = agent.get_action_from_gpt(
                obs["text"], images=obs.get("images"), engine_image_indices=obs.get("engine_image_indices")
            )
            step_trace["model_request"] = getattr(agent, "last_request_trace", None)
            step_trace["model_action_raw"] = action
            step_trace["model_generation"] = _generation_trace(agent)
            step_trace["model_action"] = action
            step_trace["has_answer"] = (
                _recognized_final_choice(action, problem["question"]) if choice_task else has_answer(action)
            )
            step_trace["tool_tag_present"] = _re_has_tool(action)
            actions_trace.append(action)
            next_obs, reward, done, sinfo = manager.step(action)
            n_env_steps += 1
            step_trace["tool_metadata"] = sinfo.get("metadata")
            # Count the calls the environment actually parsed and executed (an unclosed or
            # unknown tag is not a call).
            infos = sinfo.get("metadata") if isinstance(sinfo.get("metadata"), list) else [sinfo.get("metadata")]
            step_trace["tool_called"] = any(isinstance(i, dict) and i.get("tool_calling") for i in infos)
            if step_trace["tool_called"]:
                n_tool_calls += 1
            step_trace["tool_observation_text"] = sinfo.get("text_obs")
            step_trace["tool_image_path"] = sinfo.get("image_obs")
            step_trace["reward"] = reward
            step_trace["done"] = done
            step_trace["won"] = bool(sinfo.get("won", False))
            step_trace["post_obs"] = _trace_obs(next_obs)
            steps_trace.append(step_trace)
            obs = next_obs
            if done:
                break
        last_action = actions_trace[-1] if actions_trace else ""
        needs_final = not recognized_final_answer(last_action, problem)
        if needs_final:
            finalization_trace = {
                "pre_obs": _trace_obs(obs),
                "model_request": None,
                "model_action_raw": None,
                "model_generation": None,
                "error": None,
            }
            agent.last_generation_result = None
            agent.last_request_trace = None
            final_obs = manager.final_observation(final_answer_rule(problem))
            finalization_trace["pre_obs"] = _trace_obs(final_obs)
            n_finalization_requests += 1
            action = agent.get_action_from_gpt(
                final_obs["text"],
                images=final_obs.get("images"),
                engine_image_indices=final_obs.get("engine_image_indices"),
            )
            finalization_trace["model_request"] = getattr(agent, "last_request_trace", None)
            finalization_trace["model_action_raw"] = action
            finalization_trace["model_generation"] = _generation_trace(agent)
            actions_trace.append(action)
            finalization_trace["answer_check"] = {}
            forced_ok = check_final_answer(agent, action, problem, finalization_trace["answer_check"])
            if not forced_ok:
                err = INVALID_FORCED_CHOICE if choice_task else INVALID_FORCED_ANSWER
                finalization_trace["error"] = err
    except Exception as e:  # noqa
        err = f"{type(e).__name__}: {e}"
        if finalization_trace is not None:
            if finalization_trace.get("model_request") is None:  # the forced request itself failed
                finalization_trace["model_request"] = getattr(agent, "last_request_trace", None)
                finalization_trace["model_generation"] = _generation_trace(agent)
            finalization_trace["error"] = err
        elif "step_trace" in locals():
            if step_trace.get("model_request") is None:
                step_trace["model_request"] = getattr(agent, "last_request_trace", None)
            step_trace["model_generation"] = _generation_trace(agent)
            step_trace["error"] = err
            if step_trace not in steps_trace:
                steps_trace.append(step_trace)

    solution_trace = "".join(actions_trace)
    final_action = actions_trace[-1] if actions_trace else ""
    final_answer_text = derive_final_answer_text(final_action or "")
    category = str(problem.get("category") or problem["id"].split("_")[0])
    data_source = str(problem.get("data_source") or "mindcube")
    # A self-given answer is read by the rule recognizer (a miss only costs the forced
    # request); a forced reply by the ground-truth-free answer check.
    valid_final = not choice_task or (
        forced_ok if n_finalization_requests else _recognized_final_choice(final_action, problem["question"])
    )
    requests = [step.get("model_request") for step in steps_trace]
    if finalization_trace is not None:
        requests.append(finalization_trace.get("model_request"))
    delivery = actual_image_delivery(requests)
    return {
        "trace_schema_version": 2,
        "reasoner_image_delivery": delivery,
        "id": problem["id"],
        "category": category,
        "data_source": data_source,
        "gt_answer": problem["ground_truth"],
        "question": problem["question"],
        "judge": problem.get("judge"),
        "judge_target": problem.get("judge_target"),
        "reset_info": info,
        "n_tool_calls": n_tool_calls,
        "n_steps": n_env_steps,
        "n_finalization_requests": n_finalization_requests,
        "finalization_trace": finalization_trace,
        "final_choice_valid": valid_final if choice_task else None,
        "actions_trace": actions_trace,
        "solution_trace": solution_trace,
        "steps_trace": steps_trace,
        "final_answer_text": final_answer_text,
        "error": err,
    }


def _error_record(problem: dict, err: str, latency: float = 0.0) -> dict:
    identifier = str(problem.get("id") or "unknown")
    return {
        "trace_schema_version": 2,
        "reasoner_image_delivery": actual_image_delivery([]),
        "id": problem.get("id"),
        "category": str(problem.get("category") or identifier.split("_")[0]),
        "data_source": str(problem.get("data_source") or "mindcube"),
        "gt_answer": problem.get("ground_truth"),
        "question": problem.get("question"),
        "judge": problem.get("judge"),
        "judge_target": problem.get("judge_target"),
        "n_tool_calls": 0,
        "n_steps": 0,
        "n_finalization_requests": 0,
        "finalization_trace": None,
        "final_choice_valid": False if problem.get("data_source") != "spatialrgpt" else None,
        "actions_trace": [],
        "steps_trace": [],
        "solution_trace": "",
        "reset_info": None,
        "final_answer_text": "",
        "error": err,
        "latency": round(latency, 2),
    }


def reasoner_failure_trigger(record: dict) -> str | None:
    """The fallback trigger, independent of the scored ground truth: the policy gave no
    usable answer (after the forced final request, where it has one). A technical error is
    not a trigger: it fails the case instead of being answered by the fallback VLM."""
    error = str(record.get("error") or "")
    if error.startswith("InvalidFinalChoice:"):
        return "invalid_final_choice"
    if error.startswith("InvalidFinalAnswer:"):
        return "invalid_final_answer"
    if not error and record.get("final_choice_valid") is False:
        return "invalid_final_choice"
    return None


def apply_vlm_fallback(record: dict, agent: MultimodalAgent, original_problem: dict, img_root: str) -> dict:
    """Answer from original images/question, retaining the entire Reasoner result."""
    trigger = reasoner_failure_trigger(record)
    if trigger is None:
        return record
    # A caller can supply the original dataset row, which retains its question
    # outside env_kwargs. Never copy engine observations or Reasoner actions.
    item = dict(original_problem)
    payload = item.get("env_kwargs") if isinstance(item.get("env_kwargs"), dict) else item
    candidates = (
        ("row.original_question", item.get("original_question")),
        ("env_kwargs.original_question", payload.get("original_question")),
        ("row.question", item.get("question")),
        ("env_kwargs.question", payload.get("question")),
    )
    question_source, question = next(
        ((source, value) for source, value in candidates if isinstance(value, str) and value.strip()), ("missing", None)
    )
    # Preserve the explicitly supplied original protocol; never silently add a
    # template or strip a map-bearing string to manufacture pristine provenance.
    protocol = {
        "version": "original-input-v1",
        "question_source": question_source,
        "question_format": "template" if question and "[Question]" in question else "raw",
        "question_sha256": hashlib.sha256((question or "").encode()).hexdigest(),
    }
    item = {
        "id": payload.get("id") or item.get("id"),
        "category": payload.get("category") or item.get("category") or record["category"],
        "data_source": payload.get("data_source") or item.get("data_source") or record["data_source"],
        "ground_truth": record["gt_answer"],
        "question": question,
        "input_prompt": question,
        "images": payload.get("images") or item.get("images"),
    }
    result = dict(
        record,
        reasoner_result=record,
        fallback_trigger=trigger,
        final_actor="independent_vlm",
        fallback_result=None,
        fallback_error=None,
        fallback_input_protocol=protocol,
    )
    try:
        if not item["question"] or re.search(
            r"\[(?:Grounded\s+)?Cognitive Map[^\]]*\]|\[Given Map\]", item["question"], re.IGNORECASE
        ):
            raise ValueError("Independent VLM requires the original question without appended map context")
        fallback = run_independent_vlm(agent, item, img_root)
    except Exception as exc:  # noqa
        err = f"{type(exc).__name__}: {exc}"
        result.update(error=err, fallback_error=err, final_answer_text="")
        return result
    result.update(
        fallback_result=fallback,
        fallback_error=fallback["error"],
        error=fallback["error"],
        final_answer_text=fallback["final_answer_text"],
        final_choice_valid=fallback["final_choice_valid"],
    )
    return result


def _persist_raw_record(out: str, stage: str, index: int, record: dict) -> None:
    """Atomically publish one durable raw record, refusing to replace evidence."""
    path = f"{out}.{stage}-{index}.json"
    temporary = path + ".tmp"
    with open(temporary, "x", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    # Linking the completed file gives atomic visibility and exclusive creation.
    # Keep the temporary evidence if publishing fails.
    os.link(temporary, path)
    os.unlink(temporary)


def aggregate(records, cats):
    """Summarize judge scores per category (records not yet judged count as unjudged)."""
    tot = collections.Counter()
    judge = collections.Counter()
    judged = collections.Counter()
    for r in records:
        c = r["category"]
        tot[c] += 1
        if "judge_score" in r:
            judge[c] += int(r["judge_score"])
            judged[c] += 1
    n = sum(tot.values())
    print(f"\n===== Spatial Harness : {n} items =====")
    if not n:
        return {"n": 0, "judge_avg": None, "by_cat": {}}
    pct = lambda hits, count: round(100.0 * hits / count, 2) if count else None
    hdr = f"{'category':<26} {'N':>5} {'judge%':>8}"
    print(hdr)
    print("-" * len(hdr))
    for c in cats:
        if tot[c]:
            score = pct(judge[c], judged[c])
            print(f"{c:<26} {tot[c]:>5} {score if score is not None else 'n/a':>8}")
    print("-" * len(hdr))
    average = pct(sum(judge.values()), sum(judged.values()))
    print(f"{'AVERAGE':<26} {n:>5} {average if average is not None else 'n/a':>8}")
    return {
        "n": n,
        "judge_avg": average,
        "by_cat": {c: {"n": tot[c], "judge": pct(judge[c], judged[c])} for c in cats if tot[c]},
    }


def run_reasoner(
    *,
    data_path: str,
    out: str,
    mujoco_out: str,
    base_url: str,
    model: str,
    max_workers: int,
    judge_workers: int,
    max_steps: int,
    history_length: int,
    temperature: float,
    max_tokens: int,
    enable_thinking: str,
    vlm_fallback: bool,
    request_timeout: float,
    judge,
    api_key: str | None = None,
    provider_extra_body: dict | None = None,
    request_controller,
) -> dict:
    """Run the Reasoner over every row of ``data_path``, judge it and return its summary.

    Every setting that defines the experiment is a required argument, so a caller cannot
    fall back to a default that differs from the release profile. The entries pass one
    case per call. Rendering needs a headless GL backend (``MUJOCO_GL=egl``).

    Args:
        data_path: Prepared JSONL whose rows carry a map in ``env_kwargs``.
        out: Output JSONL path (its summary goes next to it).
        mujoco_out: Directory for the MuJoCo captures.
        base_url: OpenAI-compatible endpoint for the policy model.
        model: Served model name.
        max_workers: Concurrency for the reasoner rollouts.
        judge_workers: Concurrency for the LLM-judge phase.
        max_steps: Max env steps per problem, plus at most one final-choice request.
        history_length: Observation history window passed to the env manager.
        temperature: Sampling temperature for the policy model.
        max_tokens: Max new tokens for the policy model.
        enable_thinking: One of ``"none"``/``"true"``/``"false"``.
        vlm_fallback: After Reasoner failure, answer independently from originals
            and the original question, with at most one direct VLM recovery.
        request_timeout: Timeout in seconds for policy and fallback calls.
        judge: Callable that scores one record and returns its verdict (``apply_verdict``).

    Returns:
        The aggregate summary dict augmented with run metadata (``model``,
        ``max_steps``, ``temperature``, ``max_tokens``, ``enable_thinking``,
        ``n_errors``, ``avg_tool_calls``).
    """
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    # Load the env-ready payload (env_kwargs) produced by alphaapollo/data_preprocess.
    items = load_spatial_problems(data_path)
    original_items = (
        {str(row.get("id") or (row.get("env_kwargs") or {}).get("id")): row for row in load_jsonl(data_path)}
        if vlm_fallback
        else {}
    )
    sources = {str(item.get("data_source") or "mindcube") for item in items}
    if len(sources) > 1:
        raise ValueError(f"reasoner input must contain one data source, got {sorted(sources)}")
    data_source = next(iter(sources), "mindcube")
    official_spatialrgpt = data_source == "spatialrgpt"
    if official_spatialrgpt:
        cats = list(dict.fromkeys(str(item.get("category") or "unknown") for item in items))
    else:
        cats = list(CATEGORIES)
    enable_thinking_flag = {"none": None, "true": True, "false": False}[enable_thinking]
    print(
        f"[reasoner] n={len(items)} source={data_source} model={model} max_steps={max_steps} temp={temperature} max_tokens={max_tokens} thinking={enable_thinking_flag}"
    )

    def make_agent():
        return MultimodalAgent(
            base_url=base_url,
            model_name=model,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking_flag,
            api_key=api_key,
            provider_extra_body=provider_extra_body,
            request_controller=request_controller,
            timeout=request_timeout,
        )

    def worker(index, problem):
        # each problem gets its own manager (own MuJoCo executor) for thread isolation
        t0 = time.time()
        mgr = None
        agent = None
        try:
            mgr = SpatialReasoningEnvManager(
                mujoco_cfg={"output_dir": mujoco_out, "exec_timeout": 30},
                data_source=str(problem.get("data_source") or data_source),
                max_steps=max_steps,
                history_length=history_length,
            )
            agent = make_agent()
            rec = run_problem(mgr, agent, problem, max_steps)
        except Exception as e:  # noqa
            rec = _error_record(problem, f"{type(e).__name__}: {e}", time.time() - t0)
        finally:
            if mgr is not None:
                try:
                    mgr.close()
                except Exception as exc:  # noqa
                    rec["cleanup_error"] = f"{type(exc).__name__}: {exc}"
            cleanup_error = close_agent(agent)
            if cleanup_error:
                rec["agent_cleanup_error"] = cleanup_error
        rec["latency"] = round(time.time() - t0, 2)
        if vlm_fallback and reasoner_failure_trigger(rec) is not None:
            _persist_raw_record(out, "primary-reasoner", index, rec)
            original_problem = original_items.get(str(problem["id"]), problem)
            try:
                fallback_agent = make_agent()
            except Exception as exc:  # noqa
                err = f"{type(exc).__name__}: {exc}"
                rec = dict(
                    rec,
                    reasoner_result=rec,
                    fallback_trigger=reasoner_failure_trigger(rec),
                    fallback_error=err,
                    error=err,
                    final_actor="independent_vlm",
                    fallback_result=None,
                    final_answer_text="",
                )
            else:
                try:
                    rec = apply_vlm_fallback(rec, fallback_agent, original_problem, image_root())
                finally:
                    cleanup_error = close_agent(fallback_agent)
                if cleanup_error:
                    rec["fallback_agent_cleanup_error"] = cleanup_error
        rec["latency"] = round(time.time() - t0, 2)
        return rec

    records = [None] * len(items)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(worker, i, it): i for i, it in enumerate(items)}
        done = 0
        for fut in as_completed(futs):
            i = futs[fut]
            records[i] = fut.result()
            _persist_raw_record(out, "rollout", i, records[i])
            done += 1
            if done % 10 == 0 or done == len(items):
                failed = sum(bool(r.get("error")) for r in records if r)
                print(f"  reasoner {done}/{len(items)}  errors={failed}  ({time.time() - t0:.0f}s)")
    errs = [r for r in records if r.get("error")]
    if errs:
        print(f"  WARN {len(errs)} errors; first: {errs[0]['error']}")

    judge_errs = []
    if records:

        def judge_rec(r):
            try:
                apply_verdict(r, judge(r))
            except Exception as e:  # noqa
                r["judge_verdict"] = "incorrect"
                r["judge_method"] = "error"
                r["judge_score"] = 0
                r["judge_error"] = f"{type(e).__name__}: {e}"
                judge_errs.append(r)
            return r

        with ThreadPoolExecutor(max_workers=judge_workers) as ex:
            list(ex.map(judge_rec, records))
        if judge_errs:
            print(f"  WARN {len(judge_errs)} judge errors; first: {judge_errs[0]['judge_error']}")

    summary = aggregate(records, cats)
    summary.update(
        {
            "model": model,
            "max_steps": max_steps,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "enable_thinking": str(enable_thinking_flag),
            "request_timeout": request_timeout,
            "vlm_fallback": vlm_fallback,
            "n_vlm_fallbacks": sum("fallback_trigger" in r for r in records),
            "n_primary_reasoner_errors": sum(bool(r.get("reasoner_result", r).get("error")) for r in records),
            "n_errors": len(errs) + len(judge_errs),
            "n_rollout_errors": len(errs),
            "n_judge_errors": len(judge_errs),
            "avg_tool_calls": round(sum(r["n_tool_calls"] for r in records) / len(records), 2) if records else 0,
        }
    )

    with open(out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {out}\n[saved] {out.replace('.jsonl', '_summary.json')}")
    return summary
