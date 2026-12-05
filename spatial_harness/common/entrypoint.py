"""The shared command line of every entry: flags (and ``--config FILE``) -> frozen config ->
one isolated worker process per case -> evaluation -> ``results.jsonl`` and ``summary.json``.

Run it with the experiment kind, as the scripts in ``spatial_harness/examples/`` do:
``python -m spatial_harness.common.entrypoint {baseline,reasoner,spatial_reasoning} [flags]``.
``Experiment`` holds what differs between entries (flags, per-row checks, the worker
module).

Run modes: a new run refuses an existing output directory. ``--resume`` re-judges cases
whose saved answer could not be evaluated. ``--retry-failed`` runs a fresh attempt for
every case without a completion receipt and keeps the failed attempt under
``cases/<n>/failed-attempts/``. A completed case is never rerun, so no case is rerun
because of its score.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading

from . import config as cfg

# Wall-clock limit of one case's worker process. Generous (a case normally takes minutes;
# each model request has its own 1800 s timeout): it only stops a worker that hangs, e.g. in
# native code a thread timeout cannot interrupt. A stopped case is a technical failure.
CASE_DEADLINE_S = 6 * 3600
# Held by a case's worker for its lifetime; continuing a run refuses a case still held.
CASE_LOCK = ".attempt.lock"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stop(proc, grace_s=10):
    """Terminate a worker process, then kill it if it does not exit within ``grace_s``."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


@contextlib.contextmanager
def case_lock(case):
    """Hold a case's attempt lock; fail if a worker (e.g. one left by a stopped launcher)
    still holds it, instead of archiving or rewriting files that worker is writing."""
    with (Path(case) / CASE_LOCK).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                f"{case}: a worker is still running this case (stop it, then continue the run)"
            ) from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def check_upright(path, identity):
    """Refuse an image whose EXIF orientation asks for a rotation: the VLM client and the
    vision services read raw pixels differently from viewers (a rotated scene changes every
    left/right answer), so inputs must be stored upright."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as image:
            orientation = image.getexif().get(0x0112, 1)
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError(f"{identity}: unreadable image {path}: {error}") from None
    if orientation not in (None, 1):
        raise ValueError(
            f"{identity}: {path} has EXIF orientation {orientation}; store the image "
            "upright (e.g. PIL.ImageOps.exif_transpose) and prepare the data again"
        )


def has_map(problem):
    """A given cognitive map, or a built continuous metric scene (not the request flag)."""
    scene = problem.get("metric_scene")
    return bool(problem.get("cognitive_map")) or (isinstance(scene, dict) and bool(scene))


def check_engine_input(problem):
    """Load the map the Reasoner's engine will load, as its reset does (a metric scene when
    one is present, otherwise the cognitive map), and compile its MuJoCo scene without
    rendering."""
    import tempfile
    from alphaapollo.core.tools.mujoco_spatial import MuJoCoSpatialExecutor

    if problem.get("metric_scene") is not None:
        what, scene = "metric scene", problem["metric_scene"]
    else:
        from alphaapollo.core.environments.spatial_reasoning.reasoner.env import SpatialReasoningEnv

        what, (scene, reason) = "map", SpatialReasoningEnv._normalize_cognitive_map(problem.get("cognitive_map"))
        if reason is not None:
            raise ValueError(f"The Reasoner cannot load the given map: {reason}")
    with tempfile.TemporaryDirectory() as captures:
        executor = MuJoCoSpatialExecutor({"output_dir": captures})
        try:
            if what == "metric scene":
                executor.set_metric_scene(scene)
            else:
                executor.set_cognitive_map(scene)
        except Exception as error:
            raise ValueError(f"The Reasoner cannot load the given {what}: {error}") from None
        finally:
            executor.disconnect()  # releases the compiled model (its atexit hook would keep it alive)


class Experiment:
    DESCRIPTIONS = {
        "baseline": "Baseline: the VLM alone answers from the prepared images and question.",
        "reasoner": "Spatial Harness Reasoner over a given map (for example the GT map).",
        "spatial_reasoning": "Spatial Harness: perception builds the map, routing, then the Reasoner.",
    }

    def __init__(self, kind):
        self.kind = kind

    def description(self):
        return self.DESCRIPTIONS[self.kind] + " Inference is followed by LLM-judge evaluation."

    # ------------------------------------------------------------- configuration
    def add_arguments(self, parser):
        if self.kind == "baseline":
            parser.add_argument(
                "--condition",
                choices=["raw_qa", "aug_cgmap_in"],
                help="raw_qa (default): images and question only; aug_cgmap_in: "
                "the prepared prompt also carries the given map (MindCube)",
            )
        elif self.kind == "spatial_reasoning":
            cfg.add_tool_arguments(parser)

    def build_config(self, args):
        config = cfg.common_config(args, self.kind)
        if self.kind == "baseline":
            config["condition"] = args.condition or "raw_qa"
        elif self.kind == "spatial_reasoning":
            config["tool_endpoints"] = cfg.tool_endpoints(args)
        return config

    def validate_config(self, config):
        def entry_checks(config):
            if self.kind == "baseline" and config.get("condition") not in {"raw_qa", "aug_cgmap_in"}:
                raise ValueError("Unsupported baseline condition")
            if self.kind == "spatial_reasoning" and "tool_endpoints" not in config:
                raise ValueError("Spatial Harness requires the five tool endpoints")

        return cfg.validate_config(config, self.kind, cfg.ENTRY_FIELDS[self.kind], entry_checks)

    # ------------------------------------------------------------- inputs
    def map_policy(self, config):
        """'none': raw images only; 'required': every row carries a map."""
        if self.kind == "baseline":
            return "required" if config["condition"] == "aug_cgmap_in" else "none"
        return "required" if self.kind == "reasoner" else "none"

    def validate_row(self, config, problem):
        policy = self.map_policy(config)
        if policy == "none" and has_map(problem):
            raise ValueError("Raw-image experiment cannot receive a GT/precomputed map")
        if policy == "required":
            if not has_map(problem):
                raise ValueError(
                    "This experiment requires a given map in env_kwargs.cognitive_map "
                    "(or a built env_kwargs.metric_scene)"
                )
            if self.kind != "baseline":
                check_engine_input(problem)
        if self.kind == "spatial_reasoning":
            from .perception import validate_profile

            validate_profile(problem)


def accuracy_summary(records):
    """Overall and per-category LLM-judge accuracy; categories in input order."""

    def block(rows):
        correct = sum(r["judge_score"] for r in rows)
        return {"count": len(rows), "correct": correct, "accuracy": 100 * correct / len(rows)}

    summary = block(records)
    categories = list(dict.fromkeys(str(r.get("category")) for r in records))
    summary["by_category"] = {c: block([r for r in records if str(r.get("category")) == c]) for c in categories}
    return summary


def validate_inputs(experiment, config):
    path = Path(config["data"])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    ids = []
    images = {}
    from alphaapollo.core.environments.spatial_reasoning.utils.dataset_loader import load_spatial_problems
    from alphaapollo.core.environments.spatial_reasoning.utils.llm_judge import judge_fields, validate_judge

    if not all(isinstance(row.get("env_kwargs"), dict) for row in rows):
        raise ValueError(
            "Spatial Harness requires prepared env_kwargs records; rerun alphaapollo/data_preprocess/prepare_*.py"
        )
    problems = load_spatial_problems(str(path))
    for row, problem in zip(rows, problems, strict=True):
        if config["kind"] == "baseline":
            problem = row["env_kwargs"]
        identity = problem.get("id")
        if identity is None or identity == "":
            raise ValueError("Each input requires an ID")
        try:
            validate_judge(*judge_fields(row))
            experiment.validate_row(config, problem)
        except ValueError as error:
            raise ValueError(f"{identity}: {error}") from None
        ids.append(str(identity))
        if config["kind"] == "baseline":
            from spatial_harness.pipeline.run_baselines import _normalize_item

            entries = _normalize_item(row, "")["images"]
        else:
            entries = list(problem.get("images") or [])
            if not entries or any(not isinstance(x, dict) or not x.get("image") for x in entries):
                raise ValueError("Prepared Spatial Harness requires structured original image records")
            entries += list(problem.get("perception_images") or [])
        for value in entries:
            image = value["image"] if isinstance(value, dict) else value
            p = Path(image)
            if config["kind"] != "baseline" and not p.is_absolute():
                raise ValueError("Prepared Spatial Harness image paths must be absolute")
            images[str(p.resolve())] = digest(p)
            check_upright(p, identity)
    if not rows or len(ids) != len(set(ids)):
        raise ValueError("Inputs must be nonempty with unique IDs")
    return rows, images


def source_digests(root):
    """Hashes of the released source a run executes: the files git tracks when ``root`` is a
    checkout, otherwise (an archive or a copied tree) every file under ``alphaapollo/`` and
    ``spatial_harness/``; every harness module either way."""
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
        if Path(top).resolve() != root.resolve():
            raise ValueError(f"{root} is inside another repository")
        tracked = (
            subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True)
            .stdout.decode()
            .split("\0")
        )
        paths = {name for name in tracked if name and (root / name).is_file()}
    except (OSError, ValueError, subprocess.CalledProcessError):
        paths = {
            str(p.relative_to(root))
            for package in ("alphaapollo", "spatial_harness")
            for p in (root / package).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }
    paths.update(str(p.relative_to(root)) for p in (root / "spatial_harness").rglob("*.py"))
    return {
        name: digest(root / name)
        for name in sorted(paths)
        if Path(name).suffix in {".py", ".yaml", ".txt", ".json", ".sh"}
    }


def archive_attempt(case, keep):
    """Move a failed attempt's files to ``failed-attempts/<n>``; the inputs stay.

    The attempt's traces record paths under ``cases/<n>/``, which the next attempt reuses,
    so ``ARCHIVED.json`` states where those files now are."""
    files = [p for p in case.iterdir() if p.name not in keep and p.name not in {"failed-attempts", CASE_LOCK}]
    if not files:
        return None
    attempts = case / "failed-attempts"
    attempts.mkdir(exist_ok=True)
    target = attempts / f"{len(list(attempts.iterdir())) + 1:03d}"
    target.mkdir()
    for path in files:
        shutil.move(str(path), str(target / path.name))
    (target / "ARCHIVED.json").write_text(
        json.dumps(
            {
                "recorded_under": str(case),
                "archived_under": str(target),
                "files": sorted(path.name for path in files),
                "note": "paths this attempt recorded as <recorded_under>/<name> are <archived_under>/<name>",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return target


def parse_args(experiment, argv):
    parser = argparse.ArgumentParser(prog=f"run_{experiment.kind}.sh", description=experiment.description())
    cfg.add_common_arguments(parser)
    experiment.add_arguments(parser)
    modes = parser.add_argument_group("run mode").add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="validate inputs without model or tool calls")
    modes.add_argument(
        "--resume",
        action="store_true",
        help="re-judge cases whose saved answer could not be evaluated (pass only --output)",
    )
    modes.add_argument(
        "--retry-failed",
        action="store_true",
        help="fresh attempt for every case without a completion receipt; the failed "
        "attempt is kept under cases/<n>/failed-attempts/ (pass only --output)",
    )
    args = parser.parse_args(argv)
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be a positive integer")
    continuing = args.resume or args.retry_failed
    given = [flag for flag in cfg.config_flags_given(args, parser) if flag != "--workers"]
    if continuing and given:
        parser.error(f"--resume/--retry-failed reuse <output>/config.json; do not pass {', '.join(given)}")
    return cfg.apply_config_file(parser, args)


def main(kind, argv=None):
    experiment = Experiment(kind)
    args = parse_args(experiment, argv)
    continuing = args.resume or args.retry_failed
    output = Path(args.output).expanduser().resolve()
    frozen = output / "config.json"
    if continuing:
        if not frozen.is_file():
            raise ValueError(f"No frozen configuration at {frozen}")
        config = experiment.validate_config(json.loads(frozen.read_text()))
        if Path(config["output"]) != output:
            raise ValueError("Frozen configuration belongs to another output directory")
    else:
        config = experiment.validate_config(experiment.build_config(args))
    workers = args.workers or config["workers"]
    rows, images = validate_inputs(experiment, config)
    if args.check:
        print(json.dumps({"valid": True, "items": len(rows), "images": len(images)}))
        return 0
    from .evaluation import backend_key

    backend_key(config["model"])
    backend_key(config["judge"])
    root = Path(__file__).resolve().parents[2]
    sources = source_digests(root)
    if continuing:
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest.get("config_sha256") != digest(frozen):
            raise ValueError("config.json changed since the run started; start a new output directory")
        if manifest["input_sha256"] != digest(config["data"]) or manifest["image_sha256"] != images:
            raise ValueError("Inputs changed since the run started")
        if manifest.get("source_sha256") != sources:
            raise ValueError("Source changed since the run started; start a new output directory")
    else:
        # Refuse overwrite, including partial or failed runs.
        try:
            output.mkdir(parents=True)
        except FileExistsError:
            raise ValueError(
                f"{output} already exists: choose a new --output, or continue that run with --resume / --retry-failed"
            ) from None
        frozen.write_text(json.dumps(config, indent=2), encoding="utf-8")
    run_lock = (output / ".run.lock").open("a")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        run_lock.close()
        raise RuntimeError("Another process is already operating on this output directory")
    if not continuing:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True)
        (output / "manifest.json").write_text(
            json.dumps(
                {
                    "input_sha256": digest(config["data"]),
                    "image_sha256": images,
                    "config_sha256": digest(frozen),
                    "commit": commit.stdout.strip(),
                    "extra_input_sha256": {},
                    "profile": "main-experiments",
                    "source_sha256": sources,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    keep = {"input.jsonl"}
    cases = []
    for index, row in enumerate(rows):
        case = output / "cases" / f"{index:06d}"
        case.mkdir(parents=True, exist_ok=continuing)
        if continuing and (case / "input.jsonl").read_text() != json.dumps(row, ensure_ascii=False) + "\n":
            raise ValueError("Saved case input changed")
        (case / "input.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        cases.append(case)

    live = set()  # worker processes of this launcher, stopped if the launcher is stopped
    live_lock = threading.Lock()
    stopping = threading.Event()  # set once the launcher stops: no new worker may run

    def execute(case):
        if stopping.is_set():
            return -2
        if continuing and (case / "COMPLETE.json").exists():
            receipt = json.loads((case / "COMPLETE.json").read_text())
            if receipt["result_sha256"] != digest(case / "result.jsonl"):
                raise ValueError(f"{case}: completed result hash mismatch")
            return 0
        evaluate_saved = False
        if continuing:
            with case_lock(case):  # no worker of an earlier launcher may still own this case
                if args.retry_failed:
                    archive_attempt(case, keep)
        if args.resume:
            if not (case / "result.jsonl").exists() and not (case / "policy.raw.json").exists():
                raise ValueError(f"{case}: no saved answer to re-judge; rerun failed cases with --retry-failed")
            evaluate_saved = True
        env = dict(os.environ, SPATIAL_HARNESS_IMAGE_MAX_PIXELS=str(config["image_max_pixels"]))
        env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
        with (case / ("evaluate-resume.log" if evaluate_saved else "worker.log")).open("a", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "spatial_harness.common.worker", str(frozen), str(case)]
                + (["--evaluate-saved"] if evaluate_saved else []),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            with live_lock:
                live.add(proc)
                late = stopping.is_set()  # started after stop_live took its snapshot
            try:
                if late:
                    stop(proc)
                return proc.wait(timeout=CASE_DEADLINE_S)
            except subprocess.TimeoutExpired:
                stop(proc)
                (case / "DEADLINE.json").write_text(json.dumps({"deadline_s": CASE_DEADLINE_S, "pid": proc.pid}))
                print(f"{case}: exceeded the {CASE_DEADLINE_S} s case deadline; stopped", file=log, flush=True)
                return -1
            finally:
                with live_lock:
                    live.discard(proc)

    def stop_live(signum=None, frame=None):
        with live_lock:
            stopping.set()
            procs = list(live)
        for proc in procs:  # signal every worker first, so the grace periods overlap
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            stop(proc)
        if signum is not None:
            raise KeyboardInterrupt(f"stopped by signal {signum}")

    previous = signal.signal(signal.SIGTERM, stop_live)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        codes = list(pool.map(execute, cases))
    except BaseException:
        stop_live()  # a stopped launcher leaves no worker writing into a case directory
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
    pool.shutdown()
    failed = [i for i, code in enumerate(codes) if code != 0]
    if failed:
        (output / "INCOMPLETE.json").write_text(json.dumps({"failed_indices": failed}))
        print(
            f"Incomplete run: {len(failed)} cases failed; outputs kept in {output}. Rerun them with --retry-failed.",
            file=sys.stderr,
        )
        return 1
    (output / "INCOMPLETE.json").unlink(missing_ok=True)
    records = [json.loads((case / "result.jsonl").read_text()) for case in cases]
    (output / "results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    summary = accuracy_summary(records)
    contracts = [case / "query_contracts.jsonl" for case in cases if (case / "query_contracts.jsonl").is_file()]
    if contracts:
        # The frozen query contracts (parsed questions) of the whole run.
        (output / "query_contracts.jsonl").write_text("".join(path.read_text() for path in contracts), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in Experiment.DESCRIPTIONS:
        sys.exit(f"usage: python -m spatial_harness.common.entrypoint {{{','.join(Experiment.DESCRIPTIONS)}}} [flags]")
    raise SystemExit(main(sys.argv[1], sys.argv[2:]))
