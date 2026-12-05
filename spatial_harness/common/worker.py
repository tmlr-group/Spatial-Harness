"""One item per process.

``Worker`` runs one case of the three entries: the VLM alone (``baseline``), the Reasoner
over a given map (``reasoner``) and the Reasoner over the Perceiver's map
(``spatial_reasoning``). Each stage is a method.
"""

import fcntl
import json
import hashlib
import os
import sys
from pathlib import Path


def write(path, obj):
    """Write JSON through a temporary sibling and a rename, so an interrupted write never
    leaves a truncated result or completion receipt."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class Worker:
    def __init__(self, config, case):
        self.config, self.case = config, Path(case)
        from .transport import capture_requests

        self.api_errors = capture_requests(self.case)
        from alphaapollo.core.generation.multimodal_agent import RequestController
        from alphaapollo.core.environments.spatial_reasoning.utils.dataset_loader import load_spatial_problems
        from .evaluation import backend_key, judge_override

        self.model = config["model"]
        self.key = backend_key(self.model)
        self.extra = self.model.get("extra_body")
        self.controller = RequestController()
        self.judge = judge_override(config["judge"], self.controller, self.case)
        self.input = self.case / "input.jsonl"
        self.row = json.loads(self.input.read_text())
        self.problem = load_spatial_problems(str(self.input))[0] if config["kind"] != "baseline" else None

    # ---------------------------------------------------------------- entry
    def run(self, evaluate_saved=False):
        return self.complete(self.evaluate_saved() if evaluate_saved else self.run_case())

    def run_case(self):
        """The VLM alone, the Reasoner over a given map, or over the Perceiver's map."""
        kind = self.config["kind"]
        if kind == "baseline":
            return self.run_baseline()
        routed = self.case / "routed.jsonl"
        if kind == "reasoner":
            self.given_map(routed)
        else:
            self.perceive(routed)
        return self.reason(routed)

    # ---------------------------------------------------------------- stages
    def perceive(self, routed):
        from .perception import perceive

        perceive(
            self.config,
            self.case,
            self.problem,
            routed=routed,
            query_contract_out=str(self.case / "query_contracts.jsonl"),
            base_url=self.model["base_url"],
            model=self.model["model"],
            api_key=self.key,
            provider_extra_body=self.extra,
            request_controller=self.controller,
            request_timeout=1800,
        )

    def given_map(self, routed):
        """A given map (e.g. the GT map) goes to the Reasoner without perception."""
        write(routed, dict(self.row, perceiver_debug={"route": {"use_perceiver": True, "layer": "given_map"}}))

    def reason(self, routed):
        from .native_route import run_routed_native

        return run_routed_native(
            routed,
            self.case,
            base_url=self.model["base_url"],
            model=self.model["model"],
            api_key=self.key,
            extra=self.extra,
            controller=self.controller,
            judge=self.judge,
        )

    def run_baseline(self):
        from alphaapollo.core.generation.multimodal_agent import MultimodalAgent
        from spatial_harness.pipeline import run_baselines as base
        from .evaluation import evaluate

        agent = MultimodalAgent(
            base_url=self.model["base_url"],
            model_name=self.model["model"],
            api_key=self.key,
            temperature=0,
            max_tokens=8192,
            enable_thinking=False,
            provider_extra_body=self.extra,
            request_controller=self.controller,
            timeout=1800,
        )
        try:
            result = base.run_one(agent, self.row, "")
        finally:
            cleanup = base.close_agent(agent)
        if cleanup:
            raise RuntimeError(cleanup)
        write(self.case / "policy.raw.json", result)
        return evaluate(result, self.config["judge"], self.controller, self.case)

    def evaluate_saved(self):
        from .evaluation import evaluate, validate

        for error_path in (self.case / "api").glob("*/error.json"):
            if json.loads(error_path.read_text()).get("role") != "judge":
                raise RuntimeError("Prior inference API failure needs explicit recovery")
        saved = self.case / "result.jsonl"
        if not saved.exists():
            saved = self.case / "policy.raw.json"
        result = json.loads(saved.read_text())
        if not (self.case / "PREDICTION.json").is_file():
            raise RuntimeError("Missing saved prediction identity; explicit audit required")
        # Never turn a transport/tool failure into a completed prediction.
        result.pop("judge_error", None)
        # Check technical validity before spending another judge request.
        probe = dict(result, judge_score=0)
        validate(probe)
        return evaluate(result, self.config["judge"], self.controller, self.case)

    def complete(self, result):
        from .evaluation import validate

        write(self.case / "result.jsonl", result)
        if self.api_errors:
            raise RuntimeError("API failures retained; this attempt is not complete")
        validate(result)
        write(
            self.case / "COMPLETE.json",
            {
                "id": result.get("id") or result["env_kwargs"]["id"],
                "completed": True,
                "result_sha256": hashlib.sha256((self.case / "result.jsonl").read_bytes()).hexdigest(),
            },
        )
        return result

    @classmethod
    def main(cls, argv=None):
        argv = sys.argv[1:] if argv is None else argv
        config_path, case_path = map(Path, argv[:2])
        from .entrypoint import CASE_LOCK

        # Held until this process exits: a later --retry-failed/--resume refuses the case
        # while this attempt can still write into it.
        lock = (case_path / CASE_LOCK).open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"{case_path}: another worker is running this case") from None
        cls(json.loads(config_path.read_text()), case_path).run("--evaluate-saved" in argv[2:])


if __name__ == "__main__":
    Worker.main()
