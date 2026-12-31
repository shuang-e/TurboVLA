#!/usr/bin/env python3
"""Run the published TurboVLA LIBERO protocol on one to eight Ascend NPUs."""

import argparse
from collections import deque
from contextlib import suppress
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
import signal
from statistics import median, quantiles
import subprocess
import sys
import time


ASSETS = Path("/public_data/numericbridge")
WORKER_TMP = ASSETS / "tmp"
REPO = Path(__file__).resolve().parents[2]
LIBERO = Path("/mnt/hqy/starVLA/LIBERO")
PYTHON = "/mnt/srli_shwang/env/starVLA/bin/python"
CANN = Path("/usr/local/Ascend/cann-8.5.2")
OSMESA = ASSETS / "mesa/lib/libOSMesa.so.8"
CHECKPOINT = ASSETS / "TurboVLA/checkpoints/libero/turbovla_libero.pth"
DINO = ASSETS / "models/dinov3-vitb"
BERT = ASSETS / "models/bert-base-uncased"
STATS = REPO / "experiments/libero/configs/libero_all4_stats.json"
EVALUATE = REPO / "experiments/libero/evaluate.py"
AGGREGATE = REPO / "scripts/libero/aggregate_results.py"
SUITES = ("libero_10", "libero_spatial", "libero_goal", "libero_object")
TASK_IDS = tuple(range(10))
TRIALS = 50
SEED = 7
CHUNK = 12
WARMUP = 3


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def timing(values):
    p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
    return {"count": len(values), "p50": median(values), "p95": p95}


def run_worker(attempt):
    import torch
    import torch_npu  # Registers the NPU backend in this interpreter.
    from turbovla.evaluation import suite_policy
    from vla_adapter import rollout

    if torch.npu.device_count() != 1:
        raise RuntimeError("Each worker requires exactly one visible Ascend NPU")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    print(f"Physical NPU {os.environ['ASCEND_RT_VISIBLE_DEVICES']} -> {device}", flush=True)

    calls, episodes, placement = [], [], {}
    original_episode = rollout._run_episode

    class TimedPolicy(suite_policy.TurboVLAPolicy):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, device=device, **kwargs)
            if {tensor.device for tensor in self.model.parameters()} != {device}:
                raise RuntimeError("TurboVLA parameters must all reside on the assigned NPU")
            if any(tensor.device != device for tensor in self.model.buffers()):
                raise RuntimeError("TurboVLA buffers must all reside on the assigned NPU")
            self.placement_hook = self.model.register_forward_hook(self.verify_forward)

        def verify_forward(self, _model, inputs, output):
            _, images, proprioception = inputs
            tensors = {"image": images["dinov3"], "proprioception": proprioception, "action": output}
            for name, tensor in tensors.items():
                if tensor.device != device or tensor.dtype != torch.bfloat16:
                    raise RuntimeError(f"Unexpected placement or dtype for {name}: {tensor.device} {tensor.dtype}")
                placement[name] = {"device": str(tensor.device), "dtype": str(tensor.dtype), "shape": list(tensor.shape)}
            if output.shape[-2:] != (CHUNK, 7):
                raise RuntimeError(f"Unexpected model action shape: {tuple(output.shape)}")
            self.placement_hook.remove()

        def predict_env_action_chunk(self, *args, **kwargs):
            torch.npu.synchronize(device)
            started = time.perf_counter()
            actions = super().predict_env_action_chunk(*args, **kwargs)
            torch.npu.synchronize(device)
            calls.append((time.perf_counter() - started) * 1000)
            if actions.shape != (CHUNK, 7):
                raise RuntimeError(f"Unexpected LIBERO action shape: {actions.shape}")
            return actions

    def timed_episode(*args, **kwargs):
        started = time.perf_counter()
        result = original_episode(*args, **kwargs)
        episodes.append({"success": bool(result[0]), "steps": len(result[2]), "seconds": time.perf_counter() - started})
        return result

    suite_policy.TurboVLAPolicy = TimedPolicy
    rollout._run_episode = timed_episode
    sys.argv = [str(EVALUATE), *sys.argv[3:]]
    runpy.run_path(str(EVALUATE), run_name="__main__")
    samples = calls[WARMUP:]
    if len(episodes) != TRIALS or not samples or not placement:
        raise RuntimeError("Incomplete episode, timing, or NPU placement evidence")
    write_json(attempt / "timing.json", {
        "npu_id": int(os.environ["ASCEND_RT_VISIBLE_DEVICES"]), "model_device": str(device),
        "tensors": placement, "action_chunk_length": CHUNK, "warmup_calls": WARMUP,
        "policy_ms": timing(samples), "policy_samples_ms": samples,
        "episode_seconds": timing([item["seconds"] for item in episodes]), "episodes": episodes,
        "versions": {
            "python": sys.version.split()[0], "torch": torch.__version__, "torch_npu": torch_npu.__version__,
            "cann": CANN.name.removeprefix("cann-"),
            **{pkg: version(pkg) for pkg in ("transformers", "tokenizers", "mujoco", "robosuite", "numpy", "numba")},
        },
    })


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7", help="Physical NPU IDs")
    parser.add_argument("--output-dir", type=Path, help="New directory, or existing run directory with --resume")
    parser.add_argument("--resume", action="store_true", help="Skip tasks with complete saved results")
    parser.add_argument("--dry-run", action="store_true", help="Check paths and print the task plan")
    args = parser.parse_args()
    try:
        args.devices = [int(value) for value in args.devices.split(",")]
    except ValueError:
        parser.error("--devices must be a comma-separated list of IDs from 0 through 7")
    if any(device not in range(8) for device in args.devices) or len(set(args.devices)) != len(args.devices):
        parser.error("--devices must contain distinct IDs from 0 through 7")
    if args.resume and not args.output_dir:
        parser.error("--resume requires --output-dir")
    return args


def worker_command(suite, task, attempt):
    return [
        "bash", "-c", 'source "$1" || exit; shift; exec "$@"', "bash", str(CANN / "set_env.sh"),
        PYTHON, "-B", "-u", str(Path(__file__).resolve()), "--worker", str(attempt),
        "--ckpt_path", str(CHECKPOINT), "--dinov3_path", str(DINO), "--bert_path", str(BERT),
        "--stats_path", str(STATS), "--stats_key", "libero_all4_no_noops", "--libero_root", str(LIBERO),
        "--task_suite_name", suite, "--task_ids", str(task), "--num_trials_per_task", str(TRIALS),
        "--num_steps_wait", "10", "--env_img_res", "256", "--chunk_size", str(CHUNK),
        "--num_open_loop_steps", str(CHUNK), "--seed", str(SEED), "--precision", "bf16",
        "--save_video", "false", "--video_out_path", str(attempt / "video"),
        "--result_json_path", str(attempt / "result.json"), "--log_path", str(attempt / "run.log"),
    ]


def worker_environment(device, attempt):
    return {
        "ASCEND_RT_VISIBLE_DEVICES": str(device),
        "PYTHONPATH": ":".join(map(str, [ASSETS / "site-packages", REPO, REPO / "third_party/vla_adapter",
                                        LIBERO, "/mnt/hqy/miniconda3/envs/libero/lib/python3.10/site-packages"])),
        "LD_LIBRARY_PATH": str(OSMESA.parent), "OSMESA_LIBRARY": str(OSMESA),
        "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "PYTHONNOUSERSITE": "1",
        "USE_TORCH": "1", "USE_TF": "0", "USE_FLAX": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "LP_NUM_THREADS": "4",
        # Python's multiprocessing Manager adds its own socket path under TMPDIR.
        "TMPDIR": str(WORKER_TMP), "ASCEND_WORK_PATH": str(attempt), "ASCEND_PROCESS_LOG_PATH": str(attempt),
    }


def read_result(path, suite, task):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["task_suite_name"], data["requested_task_ids"], data["seed"], data["num_trials_per_task"],
        data["precision"], data["num_open_loop_steps"], data["ckpt_path"]) != (
        suite, [task], SEED, TRIALS, "bf16", CHUNK, str(CHECKPOINT)
    ):
        raise ValueError(f"Unexpected evaluation protocol in {path}")
    row, = data["tasks"]
    if row["task_id"] != task or row["episodes"] != TRIALS or not 0 <= row["successes"] <= TRIALS:
        raise ValueError(f"Incomplete task result in {path}")


def task_directory(root, suite, task):
    return root / suite / f"task-{task:02d}"


def completed(task_dir, suite, task):
    marker = task_dir / "complete.json"
    if not marker.is_file():
        return None
    attempt = task_dir / json.loads(marker.read_text(encoding="utf-8"))["attempt"]
    read_result(attempt / "result.json", suite, task)
    if not (attempt / "timing.json").is_file():
        raise ValueError(f"Missing timing evidence in {attempt}")
    return attempt


def stop_workers(active):
    for child, *_ in active.values():
        if child.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
    for child, *_ in active.values():
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def dispatch(root, devices, pending):
    active = {}
    failures = []
    try:
        while pending or active:
            for device in devices:
                if device in active or not pending:
                    continue
                suite, task = pending.popleft()
                task_dir = task_directory(root, suite, task)
                attempt = task_dir / datetime.now(timezone.utc).strftime("attempt-%Y%m%dT%H%M%S%fZ")
                attempt.mkdir(parents=True)
                argv = worker_command(suite, task, attempt)
                overrides = worker_environment(device, attempt)
                write_json(attempt / "command.json", {"argv": argv, "cwd": str(attempt), "env": overrides})
                env = {**os.environ, **overrides}
                for inherited in ("ASCEND_VISIBLE_DEVICES", "RANK", "RANK_ID", "LOCAL_RANK", "WORLD_SIZE", "RANK_SIZE"):
                    env.pop(inherited, None)
                with (attempt / "stdout.log").open("wb") as log:
                    child = subprocess.Popen(argv, cwd=attempt, env=env, stdout=log, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, start_new_session=True)
                active[device] = child, suite, task, attempt
                print(f"START NPU {device} {suite}/{task:02d}", flush=True)

            for device, (child, suite, task, attempt) in list(active.items()):
                status = child.poll()
                if status is None:
                    continue
                del active[device]
                if status:
                    failures.append((suite, task))
                    print(f"FAIL NPU {device} {suite}/{task:02d} exit={status} log={attempt / 'stdout.log'}", flush=True)
                    continue
                try:
                    read_result(attempt / "result.json", suite, task)
                    if not (attempt / "timing.json").is_file():
                        raise ValueError(f"Missing timing evidence in {attempt}")
                except (ValueError, OSError, KeyError) as error:
                    failures.append((suite, task))
                    print(f"FAIL NPU {device} {suite}/{task:02d}: {error}", flush=True)
                    continue
                write_json(attempt.parent / "complete.json", {"attempt": attempt.name})
                print(f"DONE NPU {device} {suite}/{task:02d}", flush=True)
            if active:
                time.sleep(1)
    finally:
        stop_workers(active)
    return failures


def aggregate(root):
    suite_results = {}
    for suite in SUITES:
        attempts = [completed(task_directory(root, suite, task), suite, task) for task in TASK_IDS]
        suite_output = root / suite / "summary.json"
        if not suite_output.is_file():
            # The upstream aggregator requires a new output path.
            temporary = suite_output.with_name(f"summary-{time.time_ns()}.tmp")
            subprocess.run([sys.executable, str(AGGREGATE), *[str(p / "result.json") for p in attempts],
                            "--output", str(temporary)], check=True)
            temporary.replace(suite_output)
        data = json.loads(suite_output.read_text(encoding="utf-8"))
        if data["total_episodes"] != len(TASK_IDS) * TRIALS:
            raise ValueError(f"Incomplete suite: {suite}")
        measurements = [json.loads((p / "timing.json").read_text(encoding="utf-8")) for p in attempts]
        suite_results[suite] = {
            **data,
            "policy_ms": timing([sample for item in measurements for sample in item["policy_samples_ms"]]),
            "episode_seconds": timing([ep["seconds"] for item in measurements for ep in item["episodes"]]),
        }
    episodes = sum(item["total_episodes"] for item in suite_results.values())
    successes = sum(item["total_successes"] for item in suite_results.values())
    write_json(root / "summary.json", {"suites": suite_results, "seed": SEED, "trials_per_task": TRIALS,
                                      "action_chunk_length": CHUNK, "total_episodes": episodes,
                                      "total_successes": successes, "overall_success_rate": successes / episodes})
    print(f"Total {successes}/{episodes} ({successes / episodes:.2%}); {root / 'summary.json'}", flush=True)


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


def main():
    args = arguments()
    required = [EVALUATE, AGGREGATE, Path(PYTHON), OSMESA, CANN / "set_env.sh", CHECKPOINT, STATS,
                DINO / "config.json", DINO / "preprocessor_config.json", DINO / "model.safetensors",
                BERT / "config.json", BERT / "tokenizer.json", BERT / "model.safetensors",
                LIBERO / "libero/libero/init_files", WORKER_TMP]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    jobs = [(suite, task) for suite in SUITES for task in TASK_IDS]
    if args.dry_run:
        print(f"{len(jobs)} tasks × {TRIALS} episodes = {len(jobs) * TRIALS} episodes; NPUs {args.devices}; seed {SEED}")
        for suite in SUITES:
            print(f"{suite}: task IDs 0–9")
        return 0

    root = (args.output_dir or ASSETS / "runs" / datetime.now(timezone.utc).strftime("libero-2000-%Y%m%dT%H%M%SZ")).resolve()
    if not args.resume:
        root.mkdir(parents=True)
    with (root / ".lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "protocol.json"
        protocol = {
            "turbovla_commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
            "libero_commit": subprocess.check_output(["git", "-C", str(LIBERO), "rev-parse", "HEAD"], text=True).strip(),
            "sha256": {
                str(path): subprocess.check_output(["sha256sum", str(path)], text=True).split()[0]
                for path in (Path(__file__).resolve(), CHECKPOINT, STATS, DINO / "model.safetensors", BERT / "model.safetensors")
            },
            "argv": worker_command("SUITE", "TASK", Path("ATTEMPT")), "warmup_calls": WARMUP,
        }
        if args.resume:
            if json.loads(manifest.read_text(encoding="utf-8")) != protocol:
                raise ValueError("The current evaluation protocol differs from the saved run")
        else:
            write_json(manifest, protocol)
        pending = deque((suite, task) for suite, task in jobs if not completed(task_directory(root, suite, task), suite, task))
        print(f"{len(pending)}/{len(jobs)} tasks pending; outputs at {root}", flush=True)
        signal.signal(signal.SIGTERM, interrupt)
        failures = dispatch(root, args.devices, pending)
        if failures:
            print(f"{len(failures)} tasks failed. Use --resume --output-dir {root}", file=sys.stderr)
            return 1
        aggregate(root)
    return 0


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "--worker":
            run_worker(Path(sys.argv[2]))
        else:
            sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
