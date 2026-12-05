"""Experiment configuration from command-line flags and an optional YAML file.

``--config FILE`` (as in AlphaApollo's ``examples/configs``) supplies flag values: its keys
are the entry's flag names without the dashes (``base_url`` for ``--base-url``), and a flag
given on the command line overrides its key; ``spatial_harness/examples/configs/`` has one
file per prepared dataset. Every entry turns its flags into one configuration, validates
it and freezes it as ``<output>/config.json``; ``--resume`` and ``--retry-failed`` reuse that frozen file, so a
run never mixes settings. Entries (``kind``): ``baseline`` (the VLM alone), ``reasoner``
(the Reasoner over a given map), ``spatial_reasoning`` (perception, routing, Reasoner).
API keys are never stored: a configuration names the environment variable holding one.
"""

import json
from pathlib import Path

import yaml

DEFAULT_MODEL = "Qwen/Qwen3.5-27B-FP8"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
# vLLM chat-template switch. Whatever --extra-body says, every request also carries the
# provider's own thinking-off field (vLLM chat_template_kwargs or OpenRouter reasoning; see
# multimodal_agent.completion_request_options): this profile runs
# without thinking, so a provider that rejects all of them cannot run it.
DEFAULT_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
# (backend name, flag, default local port) of the five perception tool services.
TOOLS = (
    ("locate_anything", "--locate-anything-url", 19200),
    ("orient_any", "--orient-any-url", 19201),
    ("moge2", "--moge2-url", 19202),
    ("reloc3r_512", "--reloc3r-url", 19203),
    ("object_reranker", "--object-reranker-url", 19204),
)
TOOL_BACKENDS = frozenset(name for name, _, _ in TOOLS)
COMMON_FIELDS = {"kind", "data", "output", "model", "judge", "workers", "image_max_pixels"}
ENTRY_FIELDS = {"baseline": {"condition"}, "reasoner": set(), "spatial_reasoning": {"tool_endpoints"}}
IMAGE_MAX_PIXELS = 409600
# Flags a configuration file cannot set: the run's output and its mode.
COMMAND_LINE_ONLY = {"output", "config", "check", "resume", "retry_failed", "help"}
JSON_FLAGS = {"extra_body", "judge_extra_body"}


def add_common_arguments(parser):
    """Flags every entry shares. Defaults are applied by :func:`common_config`, so a
    resumed run can tell that no configuration flag was passed."""
    group = parser.add_argument_group("run")
    group.add_argument(
        "--config",
        help="YAML file of flag values (keys: flag names without the dashes, "
        "e.g. base_url); flags on the command line override it",
    )
    group.add_argument("--data", help="prepared JSONL from alphaapollo/data_preprocess/prepare_*.py")
    group.add_argument(
        "--output", required=True, help="new output directory; with --resume/--retry-failed, the existing run"
    )
    group.add_argument("--workers", type=int, help="cases run in parallel (default 1)")
    group = parser.add_argument_group("models")
    group.add_argument("--model", help=f"policy model (default {DEFAULT_MODEL})")
    group.add_argument("--base-url", help=f"OpenAI-compatible policy endpoint (default {DEFAULT_BASE_URL})")
    group.add_argument("--api-key-env", help="environment variable holding the policy API key (default: none)")
    group.add_argument(
        "--extra-body", help=f"JSON provider fields for every policy request (default {json.dumps(DEFAULT_EXTRA_BODY)})"
    )
    group.add_argument("--judge-model", help="LLM judge model (default: --model)")
    group.add_argument("--judge-base-url", help="judge endpoint (default: --base-url)")
    group.add_argument(
        "--judge-api-key-env", help="environment variable holding the judge API key (default: --api-key-env)"
    )
    group.add_argument("--judge-extra-body", help="JSON provider fields for judge requests (default: --extra-body)")


def add_tool_arguments(parser):
    group = parser.add_argument_group("perception tool services (spatial_harness/vision_servers/)")
    for name, flag, port in TOOLS:
        group.add_argument(flag, help=f"{name} MCP endpoint (default http://127.0.0.1:{port}/mcp)")


def tool_endpoints(args):
    return {
        name: getattr(args, flag[2:].replace("-", "_")) or f"http://127.0.0.1:{port}/mcp" for name, flag, port in TOOLS
    }


def config_flags_given(args, parser):
    """Configuration flags the user passed (every configuration flag defaults to None)."""
    run_modes = {"output", "check", "resume", "retry_failed"}
    return sorted(
        "--" + action.dest.replace("_", "-")
        for action in parser._actions
        if action.dest not in run_modes | {"help"} and getattr(args, action.dest, None) is not None
    )


def apply_config_file(parser, args):
    """Fill every flag not given on the command line from ``args.config``."""
    if not args.config:
        return args
    path = Path(args.config).expanduser()
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        parser.error(f"--config {path}: {error}")
    if not isinstance(values, dict):
        parser.error(f"--config {path}: expected a mapping of flag names to values")
    actions = {action.dest: action for action in parser._actions}
    for key, value in values.items():
        dest = str(key).replace("-", "_")
        if dest in COMMAND_LINE_ONLY:
            parser.error(f"--config {path}: {key!r} is given on the command line")
        if dest not in actions:
            parser.error(f"--config {path}: {key!r} is not a flag of this entry")
        if value is None or getattr(args, dest) is not None:
            continue  # null keeps the default; the command line wins
        action = actions[dest]
        if dest in JSON_FLAGS and isinstance(value, dict):
            value = json.dumps(value)
        elif action.type is int:
            if type(value) is not int:
                parser.error(f"--config {path}: {key!r} must be an integer")
        elif not isinstance(value, str):
            parser.error(f"--config {path}: {key!r} must be a string")
        if action.choices is not None and value not in action.choices:
            parser.error(f"--config {path}: {key!r} must be one of {', '.join(map(str, action.choices))}")
        setattr(args, dest, value)
    return args


def _json_flag(value, flag):
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError(f"{flag} must be a JSON object: {error}") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"{flag} must be a JSON object")
    return parsed


def common_config(args, kind):
    if not args.data:
        raise ValueError("--data is required for a new run")
    extra = _json_flag(args.extra_body, "--extra-body")
    extra = DEFAULT_EXTRA_BODY if extra is None else extra
    judge_extra = _json_flag(args.judge_extra_body, "--judge-extra-body")

    def backend(model, base_url, key_env, extra_body):
        out = {"base_url": base_url, "model": model}
        if key_env:
            out["api_key_env"] = key_env
        if extra_body:
            out["extra_body"] = extra_body
        return out

    model = args.model or DEFAULT_MODEL
    base_url = args.base_url or DEFAULT_BASE_URL
    config = {
        "kind": kind,
        "data": str(Path(args.data).expanduser().resolve()),
        "output": str(Path(args.output).expanduser().resolve()),
        "model": backend(model, base_url, args.api_key_env, extra),
        "judge": backend(
            args.judge_model or model,
            args.judge_base_url or base_url,
            args.judge_api_key_env or args.api_key_env,
            extra if judge_extra is None else judge_extra,
        ),
        "workers": 1 if args.workers is None else args.workers,
        "image_max_pixels": IMAGE_MAX_PIXELS,
    }
    return config


def validate_config(config, kind, fields, extra_validate=None):
    """Checks every entry shares, then the entry's own (``extra_validate``)."""
    unknown = set(config) - COMMON_FIELDS - set(fields)
    if unknown:
        raise ValueError(f"Unknown config fields for {kind}: {sorted(unknown)}")
    if config.get("kind") != kind:
        raise ValueError("Config kind must match the requested entry point")
    for field in ("data", "output", "model", "judge"):
        if not config.get(field):
            raise ValueError(f"Missing {field}")
    for field in ("model", "judge"):
        backend = config[field]
        if not isinstance(backend, dict) or set(backend) - {"base_url", "model", "api_key_env", "extra_body"}:
            raise ValueError(f"Invalid {field} configuration")
        if not backend.get("base_url") or not backend.get("model"):
            raise ValueError(f"{field} requires base_url and model")
        extra = backend.get("extra_body", {})
        if not isinstance(extra, dict):
            raise ValueError("extra_body must be a mapping")
        if set(extra) & {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "top_p", "seed"}:
            raise ValueError("Provider fields cannot override the published generation settings")
        if (
            extra.get("enable_thinking") is True
            or (extra.get("chat_template_kwargs") or {}).get("enable_thinking") is True
        ):
            raise ValueError("This profile disables thinking")
        if (extra.get("reasoning") or {}).get("enabled") is True:
            raise ValueError("This profile disables reasoning")
    if type(config.get("workers")) is not int or config["workers"] < 1:
        raise ValueError("workers must be a positive integer")
    if config.get("image_max_pixels") != IMAGE_MAX_PIXELS:
        raise ValueError(f"This published profile requires image_max_pixels={IMAGE_MAX_PIXELS}")
    if "tool_endpoints" in config and (
        not isinstance(config["tool_endpoints"], dict) or set(config["tool_endpoints"]) != TOOL_BACKENDS
    ):
        raise ValueError("Specify all five exact tool backend names; implicit endpoints are disabled")
    if extra_validate is not None:
        extra_validate(config)
    return config
