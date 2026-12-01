#!/usr/bin/env python3

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# -*- coding: utf-8 -*-
"""
run_tests.py - FlagGems Operator Accuracy & Performance Automated Test Scheduler
=================================================================================

Overview
--------
This script batch-runs FlagGems operator accuracy tests and performance benchmarks.
It supports multi-GPU parallel scheduling: each GPU corresponds to a worker process
that pulls operators from a shared queue and sequentially runs pytest accuracy tests
and benchmark tests.

When stdout is a TTY, a live-refreshing display with GPU status lines is shown;
when output is redirected, it falls back to plain line-by-line output without ANSI
colors.

Operator Source
---------------
By default, the operator list is read from conf/operators.yaml and filtered by
stage (alpha/beta/stable). You can also explicitly specify operators via --ops or
--op-list-file, then omit selected operators via --exclude-ops or
--exclude-op-list-file.

Output Structure
----------------
All test results are written to the directory specified by --output-dir
(default: logs_results_YYYYMMDD_HHMM). Directory layout::

    <output-dir>/
    ├── summary.json              # Atomically published aggregated results
    └── <op_name>/
        ├── accuracy_result.json  # Accuracy test pytest records
        ├── accuracy_stdout.log   # Accuracy test stdout (requires --dump-output)
        ├── accuracy_stderr.log   # Accuracy test stderr (requires --dump-output)
        ├── performance_result.json
        ├── performance_stdout.log
        └── performance_stderr.log

During a run, each worker appends records to a summary<N>.jsonl checkpoint.
Complete worker checkpoints are removed only after their protocol and operator
coverage have been validated and summary.json is atomically published and
verified; incomplete or failed runs retain them for recovery.

The final summary stores status counts and dtype aggregates. Complete accuracy
cases and performance shapes remain in each operator's referenced result JSON
and are loaded on demand by detailed report commands.

CLI Arguments
-------------
  --ops OPS           Comma-separated operator ID list. Directly specify which
                      operators to test, bypassing operators.yaml stage filtering.
                      Example: --ops "add,mul,softmax"

  --op-list-file FILE Read operator list from file, one ID per line (# = comment).
                      Priority: --ops > --op-list-file > --stages

  --exclude-ops OPS   Comma-separated operator ID list to omit from the selected
                      operators. Example: --exclude-ops "add,mul"

  --exclude-op-list-file FILE
                      Read operator IDs to omit from a file, one ID per line.
                      Priority: --exclude-ops > --exclude-op-list-file

  --start OP_ID       Start from this operator ID; only test operators with
                      lexicographic order >= this ID. Useful for resuming.

  --gpus GPUS         Comma-separated GPU ID list, or "all" for all detected GPUs.
                      Default: "0" (single GPU).
                      Example: --gpus "0,1,2,3" or --gpus all

  --output-dir DIR    Test results output directory (relative or absolute path).
                      Default: logs_results_YYYYMMDD_HHMM (current timestamp).

  --timeout SECONDS   Timeout for each accuracy or performance subprocess.
                      Default: 1800 seconds.

  --stages STAGES     Comma-separated operator stage filter.
                      Options: alpha, beta, stable, all, removed
                      Default: "stable" (only test stable-stage operators).
                      Example: --stages "stable,beta"

  --dump-output       Save each test's stdout/stderr to log files.
                      Without this flag, subprocess output is discarded.

  --color MODE        ANSI color output mode.
                      Options: auto (TTY only), always, never
                      Default: "auto"

Examples
--------
  # Run all stable operators on 4 GPUs, saving logs
  python run_tests.py --gpus 0,1,2,3 --dump-output

  # Test specific operators only
  python run_tests.py --ops "add,softmax,multinomial" --gpus 0

  # Read operator list from file, use all GPUs
  python run_tests.py --op-list-file my_ops.txt --gpus all

  # Run all stable operators except known unsupported operators
  python run_tests.py --exclude-ops "index_add,scatter" --gpus all

  # Resume from "mul", test stable+beta stages
  python run_tests.py --start mul --stages "stable,beta" --gpus 0,1

  # Show help
  python run_tests.py -h
"""

import argparse
import datetime
import importlib
import inspect
import json
import math
import os
import platform
import queue as queue_module
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import types
from decimal import getcontext
from importlib import metadata
from multiprocessing import Process, Queue
from pathlib import Path
from typing import Any, TextIO

import distro
import yaml

if __package__:
    from .gpu_check import probe_accelerator_metadata
    from .performance_report import parse_perf_data
    from .result_details import (
        compact_accuracy_result,
        compact_performance_result,
        parse_accuracy_data,
    )
else:
    from gpu_check import probe_accelerator_metadata  # type: ignore[no-redef]
    from performance_report import parse_perf_data  # type: ignore[no-redef]
    from result_details import (  # type: ignore[no-redef]
        compact_accuracy_result,
        compact_performance_result,
        parse_accuracy_data,
    )

# Known FlagOS libraries probed at runtime: (import_name, display_name).
# The script does NOT take a library-name argument; it try-imports each entry
# so it runs unchanged in any repo. ORDER = priority for the internal "gems"
# alias (device masking + accelerator metadata probe). flag_gems is LAST
# because many vendor images preinstall it; when a repo also ships its own
# library (e.g. flaggems_vllm) that one wins for internal vendor/device resolution, while
# flag_gems is still recorded and shown. All detected libraries are reported.
_KNOWN_LIBS = [
    ("flagcv", "FlagCV"),
    ("flaggems_vllm", "FlagGems-vllm"),
    ("flaggems_sglang", "FlagGems-sglang"),
    ("flag_attn", "FlagAttention"),
    ("flag_train", "FlagTrain"),
    ("flag_gems", "FlagGems"),
]

# Extra frameworks probed for version reporting only (shown if importable).
_EXTRA_FRAMEWORKS = ["vllm", "sglang"]

# Per-backend daily wheel and release distribution names. All distributions
# provide the same ``flagtree`` import package. Probe backend distributions
# before the release fallback so stale image metadata cannot hide an upgraded
# wheel installed under /opt/flagtree.
_FLAGTREE_DISTRIBUTIONS = (
    "flagtree-nvidia",
    "flagtree-iluvatar",
    "flagtree-metax",
    "flagtree-enflame",
    "flagtree-sunrise",
    "flagtree-hcu",
    "flagtree-tsingmicro",
    "flagtree-mthreads",
    "flagtree-kunlunxin",
    "flagtree-ppu",
    "flagtree-amd",
    "flagtree-ascend-cann9.0.0",
    "flagtree-ascend-cann9.2.1",
    "flagtree-ascend-cann8.5.0",
    "flagtree",
)
_FLAGTREE_SOURCE_COMMIT_RE = re.compile(
    r"\s*Source-Commit\s*,\s*"
    r"https?://github\.com/flagos-ai/flagtree/commit/([0-9a-f]{8,40})/?\s*",
    re.IGNORECASE,
)

getcontext().prec = 18
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[93m"
CYAN = "\033[36m"
DIM = "\033[2m"
NC = "\033[0m"

# Project root holding conf/operators.yaml, tests/ and benchmark/.
ROOT = Path.cwd()

OPTS = argparse.Namespace()
CFG = types.SimpleNamespace()

GLOBAL_RESULTS: dict[str, Any] = {}
ENV_INFO: dict[str, Any] = {}

# The canonical FlagOS library MODULE object (highest-priority detected lib),
# set by _probe_gems(). Used to query backend metadata such as the customized
# op list. Workers fork after probe_env(), so they inherit this reference.
GEMS_MODULE: types.ModuleType | None = None

# Canonical vendor/device context (highest-priority detected lib, with
# vendor/device backfilled from the others). Kept OUT of ENV_INFO so it is not
# duplicated into the result JSON next to the real per-library entry; the whole
# ENV_INFO dict is serialized, but this internal alias must not be.
GEMS_ENV: dict[str, Any] = {}

TIMEOUT = -100
DEFAULT_COMMAND_TIMEOUT_SECONDS = 1800
INFRASTRUCTURE_EXIT_CODE = 2
SHM_PATH = Path("/dev/shm")
OP_RESULT_STATUS_KEYS = {
    "Passed": "passed",
    "Failed": "failed",
    "Skipped": "skipped",
    "NotFound": "not_found",
    "Error": "error",
    "Timeout": "timeout",
}
# This is a coarse startup guard, not a peak-memory estimate. It deliberately
# rejects Docker's 64 MiB default for highly parallel test runs on every vendor.
MIN_SHM_BYTES_PER_WORKER = 16 * 1024 * 1024
WORKER_PROCESSES: list[Process] = []
INTERRUPTED = False

IS_TTY = sys.stdout.isatty()
USE_COLORS = IS_TTY

if not USE_COLORS:
    RED = GREEN = YELLOW = CYAN = DIM = NC = ""


def pinfo(msg, **kwargs):
    print(f"{GREEN}[INFO]{NC} {msg}", flush=True, **kwargs)


def perror(msg, **kwargs):
    print(f"{RED}[ERROR]{NC} {msg}", flush=True, **kwargs)


def pwarn(msg, **kwargs):
    print(f"{YELLOW}[WARN]{NC} {msg}", flush=True, **kwargs)


def ensure_dir(p):
    p.mkdir(parents=True, exist_ok=True)
    # set directory permissions to 755/0o755 (drwxr-xr-x)
    p.chmod(0o755)


def count_op_statuses(op_data, result_type):
    """Count operator-level statuses for accuracy or performance results."""
    counts = dict.fromkeys(OP_RESULT_STATUS_KEYS.values(), 0)
    for item in op_data.values():
        status = item.get(result_type, {}).get("status", "Unknown")
        status_key = OP_RESULT_STATUS_KEYS.get(status, status.lower())
        counts[status_key] = counts.get(status_key, 0) + 1
    return counts


def invalid_latency_cases(data):
    """Report measured latencies that cannot be real, as "dtype shape" labels.

    A profiler-based timer returns 0.0 when it cannot attribute any device time
    to the call: Ascend ``do_bench_npu`` does this for operators that launch no
    real kernel (view/metadata ops such as squeeze, expand, moveaxis). The
    benchmark's ``speedup = (latency_base + EPS) / (latency + EPS)`` then turns
    that into a fake 1.0 when both sides are 0, or an astronomical ratio when
    only the candidate is 0 -- numbers that look plausible in a report and
    silently corrupt any comparison built on them.

    ``None`` is not reported: it means the value was never measured (for
    example a ``--skip-native`` run has no ``latency_base``), which the report
    already represents as a latency-only record.

    Returns a list of human-readable labels of the form
    ``"dtype shape field=value (reason)"``, where reason is one of:
    ``latency=0``, ``latency<0``, or ``latency not finite``.
    """
    invalid = []
    for dtype, dtype_result in sorted(data.items()):
        for shape, record in sorted(dtype_result.get("details", {}).items()):
            for field in ("base", "gems"):
                value = record.get(field)
                if value is None:
                    continue
                if not isinstance(value, int | float) or not math.isfinite(value):
                    invalid.append(
                        f"{dtype} {shape} {field}={value} (latency not finite)"
                    )
                elif value == 0:
                    invalid.append(f"{dtype} {shape} {field}=0 (latency=0)")
                elif value < 0:
                    invalid.append(f"{dtype} {shape} {field}={value} (latency<0)")
    return invalid


def format_status_counts(counts):
    """Format nonzero status counts for the final console summary."""
    return ", ".join(f"{status}={count}" for status, count in counts.items() if count)


class InfrastructureError(RuntimeError):
    """Raised when the host cannot safely start the requested test workers."""


class OperatorSelectionError(RuntimeError):
    """Raised when an explicit operator list cannot be read."""


def check_shared_memory(worker_count):
    """Require enough /dev/shm capacity before starting parallel pytest workers."""
    if worker_count <= 0:
        raise InfrastructureError("at least one test worker is required")

    try:
        if not SHM_PATH.is_dir():
            raise InfrastructureError(
                f"{SHM_PATH} is unavailable; POSIX shared memory is required"
            )
        usage = shutil.disk_usage(SHM_PATH)
    except InfrastructureError:
        raise
    except OSError as error:
        raise InfrastructureError(f"failed to inspect {SHM_PATH}: {error}") from error

    required = worker_count * MIN_SHM_BYTES_PER_WORKER
    recommended = required * 2
    mib = 1024 * 1024
    pinfo(
        "Shared memory preflight ... "
        f"total={usage.total / mib:.0f} MiB, "
        f"available={usage.free / mib:.0f} MiB, "
        f"workers={worker_count}, required={required / mib:.0f} MiB"
    )

    if usage.total < required or usage.free < required:
        raise InfrastructureError(
            f"insufficient {SHM_PATH} for {worker_count} workers: "
            f"total={usage.total / mib:.0f} MiB, "
            f"available={usage.free / mib:.0f} MiB, "
            f"minimum required={required / mib:.0f} MiB. "
            f"Configure --shm-size above this minimum; at least "
            f"{recommended / mib:.0f} MiB is recommended, or reduce --gpus."
        )


def project_directory(value):
    """Resolve and validate the target project directory for argparse."""
    path = Path(value).expanduser()
    try:
        path = path.resolve(strict=True)
    except OSError as error:
        raise argparse.ArgumentTypeError(
            f"project directory does not exist: {value}"
        ) from error
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"project path is not a directory: {value}")
    return path


def positive_int(value):
    """Parse a positive integer for argparse."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"expected a positive integer, got: {value}"
        ) from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got: {value}")
    return parsed


class LiveDisplay:
    """Manages terminal output with a pinned footer for GPU status lines."""

    def __init__(self, gpu_ids, op_count, op_width=20):
        self.gpu_ids = gpu_ids
        self.op_count = op_count
        self.op_width = op_width
        self.gpu_index = {gid: i + 1 for i, gid in enumerate(gpu_ids)}
        # Match progress line width to scrolling log lines (55 + op_width visible chars).
        # Progress line: "[Progress] [" (12) + bar + "]  " (3) + nums_str
        nums_width = len(f"{op_count}/{op_count} ops")
        self.bar_width = max(20, 55 + op_width - 12 - 3 - nums_width)
        self.nums_width = nums_width
        progress_line = self._fmt_progress(0)
        gpu_lines = [f"{DIM}[GPU {gid:2d}] idle{NC}" for gid in gpu_ids]
        self.footer = [progress_line] + gpu_lines
        self.n = len(self.footer)
        self.footer_drawn = False

    def _fmt_progress(self, tests_done):
        total_tests = self.op_count * 2
        color = GREEN if tests_done >= total_tests else CYAN
        bar = (
            _progress_bar(tests_done, total_tests, self.bar_width, color=color)
            if self.op_count
            else " " * self.bar_width
        )
        ops_done = tests_done // 2
        nums = f"{ops_done}/{self.op_count} ops"
        return f"[Progress] [{color}{bar}{NC}]  {nums:>{self.nums_width}}"

    def _draw_footer(self):
        if not IS_TTY:
            return
        for line in self.footer:
            sys.stdout.write(line + "\n")
        sys.stdout.flush()
        self.footer_drawn = True

    def _erase_footer(self):
        if not IS_TTY or not self.footer_drawn:
            return
        for _ in range(self.n):
            sys.stdout.write("\033[A\033[2K")

    def init(self):
        if IS_TTY:
            self._draw_footer()

    def log(self, msg):
        """Print a scrolling log line above the footer."""
        if IS_TTY:
            self._erase_footer()
            sys.stdout.write(msg + "\n")
            self._draw_footer()
        else:
            sys.stdout.write(msg + "\n")
            sys.stdout.flush()

    def update_gpu(self, gpu_id, status_line):
        """Update a GPU's footer line."""
        idx = self.gpu_index.get(gpu_id)
        if idx is None:
            return
        self.footer[idx] = status_line
        if IS_TTY:
            self._erase_footer()
            self._draw_footer()

    def update_progress(self, tests_done):
        """Update the global progress bar."""
        self.footer[0] = self._fmt_progress(tests_done)
        if IS_TTY:
            self._erase_footer()
            self._draw_footer()
        else:
            sys.stdout.write(self.footer[0] + "\n")
            sys.stdout.flush()

    def finish(self):
        """Clear the footer when done."""
        if IS_TTY:
            self._erase_footer()
            sys.stdout.flush()


def _progress_bar(done, total, width=40, color=""):
    if not total:
        return " " * width
    frac = done * width / total
    full = int(frac)
    has_half = (frac - full) >= 0.5 and full < width
    empty = width - full - (1 if has_half else 0)
    bar = "█" * full
    if has_half:
        bar += f"{DIM}█{NC}{color}"
    bar += " " * empty
    return bar


def _format_status(status, dur):
    STATUS_MAP = {
        "Passed": (GREEN, "OK"),
        "Failed": (RED, "FAILED"),
        "Timeout": (RED, "TIMEOUT"),
        "Error": (RED, "ERROR"),
        "NotFound": (YELLOW, "NOTFOUND"),
        "Skipped": (YELLOW, "SKIPPED"),
    }
    color, label = STATUS_MAP.get(status, (YELLOW, status.upper()))
    return f"{color}[{label:<8} {dur:>6.1f}s]{NC}"


def get_ops_from_inventory():
    catalog = []
    try:
        op_inventory = ROOT / "conf" / "operators.yaml"
        with open(str(op_inventory)) as f:
            data = yaml.safe_load(f)
            catalog = data.get("ops", [])
    except Exception as e:
        perror(f"Failed to load operator inventory: {e}")
    return catalog


def _probe_torch():
    ENV_INFO.setdefault("torch", {})
    try:
        import torch

        version = torch.__version__
        ENV_INFO["torch"]["version"] = version
        pinfo(f"PyTorch detected ... {version}")
    except Exception as e:
        perror(f"pytorch not installed, please fix it - {e}")
        sys.exit(-1)

    try:
        cuda_available = torch.cuda.is_available()
        ENV_INFO["torch"]["cuda_available"] = cuda_available
        pinfo(f"PyTorch CUDA support ... {cuda_available}")
    except Exception:
        ENV_INFO["torch"]["cuda_available"] = False

    try:
        dev_name = torch.cuda.get_device_name()
        ENV_INFO["torch"]["device_name"] = dev_name
        pinfo(f"PyTorch device name ... {dev_name}")
    except Exception:
        ENV_INFO["torch"]["device_name"] = "N/A"

    try:
        dev_count = torch.cuda.device_count()
        ENV_INFO["torch"]["device_count"] = dev_count
        pinfo(f"PyTorch device count ... {dev_count}")
    except Exception:
        ENV_INFO["torch"]["device_count"] = 0
        dev_count = 0

    if dev_count > 0:
        return

    try:
        # Is this a TsingMicro chip?
        import torch_txda

        dev_count = torch_txda.device_count()

        ENV_INFO["torch"]["device_count"] = dev_count
        pinfo(f"TorchTXDA device count ... {dev_count}")
    except Exception:
        pass

    try:
        # Is this a Ascend chip?
        import torch.npu

        dev_count = torch.npu.device_count()

        ENV_INFO["torch"]["device_count"] = dev_count
        pinfo(f"Torch NPU device count ... {dev_count}")
    except Exception:
        pass


def _probe_flagtree_distribution() -> tuple[str, str] | None:
    """Return the installed FlagTree distribution and its report version."""
    for distribution_name in _FLAGTREE_DISTRIBUTIONS:
        try:
            version = metadata.version(distribution_name)
        except Exception:
            continue

        try:
            project_urls = (
                metadata.metadata(distribution_name).get_all("Project-URL") or []
            )
        except Exception:
            project_urls = []

        for project_url in project_urls:
            commit_match = _FLAGTREE_SOURCE_COMMIT_RE.fullmatch(project_url)
            if commit_match:
                version = f"{version}_{commit_match.group(1)[:8]}"
                break

        return distribution_name, version

    return None


def _probe_triton():
    flagtree = _probe_flagtree_distribution()
    if flagtree:
        distribution_name, version = flagtree
        ENV_INFO["flagtree"] = version
        pinfo(f"FlagTree ({distribution_name}) detected ... {version}")
        has_flagtree = True
    else:
        has_flagtree = False
        ENV_INFO["flagtree"] = None
        pwarn("FlagTree not installed, testing Triton ...")

    try:
        import triton

        version = triton.__version__
        ENV_INFO["triton"] = {"version": version}
        pinfo(f"Triton (triton) detected ... {version}")

        if version:
            has_config = hasattr(triton, "Config")
            ENV_INFO["triton"]["has_config"] = has_config
            pinfo(f"Triton (triton) has Config ... [{has_config}]")
    except Exception:
        ENV_INFO["triton"] = None
        if not has_flagtree:
            perror("Neither FlagTree nor Triton is installed, please fix it.")
            sys.exit(-1)


def _probe_gems():
    """Probe every known FlagOS library (try-import, no CLI argument).

    Each detected library is recorded in ENV_INFO under its import name and
    shown in the summary. The first detected library in _KNOWN_LIBS priority
    order becomes the internal ``gems`` alias used for device masking and SDK
    detection; vendor/device are backfilled from lower-priority libraries if
    the top one does not expose them. flag_gems is last, so a repo's own
    library takes precedence over a preinstalled flag_gems.
    """
    found = []  # list of (import_name, info, module) in priority order
    for mod_name, lib_name in _KNOWN_LIBS:
        if mod_name == "flagcv" and os.environ.get("FLAGCV_OPTEST") != "1":
            continue
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError as e:
            if e.name == mod_name:
                continue
            perror(f"{mod_name} is present but failed to import:")
            traceback.print_exc()
            sys.exit(1)
        except ImportError:
            perror(f"{mod_name} is present but failed to import:")
            traceback.print_exc()
            sys.exit(1)
        except Exception as e:
            perror(f"{mod_name} is present but failed to import: {e}")
            traceback.print_exc()
            sys.exit(1)

        info: dict[str, Any] = {"library_name": lib_name}
        try:
            info["version"] = mod.__version__
        except Exception:
            try:
                info["version"] = metadata.version(mod_name)
            except metadata.PackageNotFoundError:
                info["version"] = "?"
        try:
            info["vendor"] = mod.vendor_name
        except Exception:
            info["vendor"] = None
        try:
            info["device"] = mod.device
        except Exception:
            info["device"] = None
        if mod_name == "flagcv" and os.environ.get("OPTEST_TARGET_CHIP"):
            info["scheduled_chip"] = os.environ["OPTEST_TARGET_CHIP"]

        ENV_INFO[mod_name] = info
        found.append((mod_name, info, mod))
        pinfo(
            f"{lib_name} ({mod_name}) detected ... "
            f"{info['version']} (vendor={info['vendor']}, device={info['device']})"
        )

    if not found:
        known_modules = " / ".join(name for name, _ in _KNOWN_LIBS)
        perror(
            "No FlagOS library detected "
            f"({known_modules}). "
            "Please run `uv pip install -e .` in the project repo."
        )
        sys.exit(-1)

    # Canonical internal alias: highest-priority detected library, with
    # vendor/device backfilled from the others when missing. Stored in the
    # non-serialized GEMS_ENV (NOT ENV_INFO) so it is not duplicated into the
    # result JSON next to the real per-library entry.
    canon = dict(found[0][1])
    for _, info, _mod in found[1:]:
        if not canon.get("vendor") and info.get("vendor"):
            canon["vendor"] = info["vendor"]
        if not canon.get("device") and info.get("device"):
            canon["device"] = info["device"]
    global GEMS_ENV, GEMS_MODULE
    GEMS_ENV = canon

    # Keep the canonical library module for later backend queries (e.g. the
    # customized op list). Replaces the removed top-level `import flag_gems`.
    GEMS_MODULE = found[0][2]

    if not canon.get("vendor"):
        perror("Failed to detect vendor info from any FlagOS library.")
        sys.exit(-1)
    if not canon.get("device"):
        perror("Failed to detect device info from any FlagOS library.")
        sys.exit(-1)
    pinfo(
        f"Canonical device context ... vendor={canon['vendor']}, "
        f"device={canon['device']} (from {found[0][0]})"
    )


def _probe_frameworks():
    """Probe extra inference frameworks for version reporting only.

    Shown in the summary when importable; a missing framework is not an error
    (e.g. a non-vllm repo simply won't report a vllm version).
    """
    for fw in _EXTRA_FRAMEWORKS:
        try:
            mod = importlib.import_module(fw)
            version = getattr(mod, "__version__", "?")
            ENV_INFO[fw] = {"version": version}
            pinfo(f"{fw} detected ... {version}")
        except ImportError:
            pass
        except Exception as e:
            pwarn(f"{fw} detection failed: {e}")


def _strip_cpu_fallback():
    """Drop vendor debug settings that force every op onto the CPU.

    The enflame runtime image exports
    ENFLAME_PT_OP_DEBUG_CONFIG=fallback_cpu=all_ops from
    /etc/profile.d/runtime_env.sh, which routes *every* aten op through a
    host round-trip. Accuracy still passes (the reference runs on CPU
    anyway), but the performance baseline then measures D2H + CPU + H2D
    instead of the device, inflating the reported speedup by ~60x. Strip it
    here so the setting cannot silently reach the benchmark subprocesses,
    whatever the image or the login shell did.
    """
    var = "ENFLAME_PT_OP_DEBUG_CONFIG"
    value = os.environ.get(var)
    if value and "fallback_cpu" in value:
        pwarn(f"{var}={value} forces CPU fallback; unsetting it for the test run")
        del os.environ[var]


def _probe_accelerator():
    """Record the same normalized metadata as the GPU-check command."""
    metadata = probe_accelerator_metadata()
    ENV_INFO.update(metadata)
    pinfo(
        f"Accelerator ... {metadata['vendor'] or 'unknown'} / "
        f"{metadata['device'] or 'unknown'}"
    )
    pinfo(f"Driver ... {metadata['driver'] or 'unknown'}")
    pinfo(
        f"Runtime ... {metadata['runtime'] or 'unknown'} "
        f"{metadata['runtime_version'] or 'unknown'}"
    )


def probe_env():
    ENV_INFO["architecture"] = platform.machine()
    ENV_INFO["os_name"] = distro.id()
    ENV_INFO["os_release"] = distro.version()
    ENV_INFO["python"] = platform.python_version()

    _strip_cpu_fallback()
    _probe_torch()
    _probe_triton()
    _probe_gems()
    _probe_frameworks()
    _probe_accelerator()


def get_env(gpu_ids):
    env = os.environ.copy()
    vendor = GEMS_ENV.get("vendor", "")

    vendor_env_map = {
        "ascend": ["ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"],
        "hygon": ["HIP_VISIBLE_DEVICES"],
        "metax": ["MACA_VISIBLE_DEVICES"],
        "mthreads": ["MUSA_VISIBLE_DEVICES"],
        "tsingmicro": ["TXDA_VISIBLE_DEVICES"],
        "iluvatar": ["ILUVATAR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"],
        "thead": ["CUDA_VISIBLE_DEVICES"],
        "cambricon": ["MLU_VISIBLE_DEVICES"],
        "kunlunxin": ["CUDA_VISIBLE_DEVICES"],
        "sunrise": ["TANG_VISIBLE_DEVICES"],
        "enflame": ["TOPS_VISIBLE_DEVICES"],
    }

    env_vars = vendor_env_map.get(vendor, None)
    # new vendor not in the map, fallback to CUDA_VISIBLE_DEVICES with a warning
    if env_vars is None:
        pwarn(
            f"No vendor-specific device masking for '{vendor}', falling back to  CUDA_VISIBLE_DEVICES"
        )
        env_vars = ["CUDA_VISIBLE_DEVICES"]
    for var in env_vars:
        env[var] = gpu_ids
    return env


def run_cmd(
    op,
    cmd,
    cwd=None,
    env=None,
    timeout=DEFAULT_COMMAND_TIMEOUT_SECONDS,
    flavor=None,
):
    stdout_file: TextIO | None = None
    stderr_file: TextIO | None = None
    if CFG.dump_output:
        op_dir = CFG.output_dir.joinpath(op)
        stdout_log = str(op_dir / f"{flavor}_stdout.log")
        stderr_log = str(op_dir / f"{flavor}_stderr.log")
        try:
            stdout_file = open(stdout_log, "w")
            stderr_file = open(stderr_log, "w")
            # Log the executed command to stderr log for debugging
            stderr_file.write(f"[CMD] {cmd}\n")
            stderr_file.write(f"[CWD] {cwd}\n\n")
            stderr_file.flush()
        except Exception:
            pass

    p = subprocess.Popen(
        shlex.split(cmd),
        cwd=cwd,
        env=env,
        stdout=stdout_file or subprocess.DEVNULL,
        stderr=stderr_file or subprocess.DEVNULL,
        start_new_session=True,
    )

    try:
        p.wait(timeout=timeout)
        return p.returncode
    except subprocess.TimeoutExpired:
        pgid = os.getpgid(p.pid)
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return TIMEOUT
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return TIMEOUT
    except Exception as e:
        perror(f"run_cmd failed: {e}")
        return -1
    finally:
        if stdout_file is not None:
            stdout_file.close()
        if stderr_file is not None:
            stderr_file.close()


def op_marker(op):
    """Return the pytest marker name for an operator id.

    Operators whose id starts with an underscore (e.g. ``_stack``) cannot use
    that id verbatim as a pytest marker, because ``pytest.mark._stack`` is
    rejected by ``pytest.mark``'s attribute access. The convention is:

      1. Strip the leading underscore(s): ``_stack`` -> ``stack``.
      2. If the stripped name collides with an existing operator id (e.g. the
         distinct ``stack`` operator), prefix it with ``underscore_`` instead:
         ``_stack`` -> ``underscore_stack``.

    Non-underscore operator ids are returned unchanged. This mirrors the markers
    declared in the test files and enforced by
    ``src/flagos_optest/ci_checks/check_operator_markers.py``.
    """
    if not op.startswith("_"):
        return op
    stripped = op.lstrip("_")
    if stripped in CFG.all_op_ids:
        return f"underscore_{stripped}"
    return stripped


def run_accuracy_q(gpu_id, op):
    """Run accuracy test for one op. Returns result dict."""
    env = get_env(str(gpu_id))

    accuracy_dir = ROOT / "tests"
    result_file = accuracy_dir / f"accuracy_{op}.json"
    marker = op_marker(op)
    base = (
        f"pytest {shlex.quote(str(accuracy_dir))} -m {shlex.quote(marker)} "
        f"--record json --output {shlex.quote(str(result_file))}"
    )
    if op not in CFG.skip_cpu_tests:
        base += " --ref cpu"
    if CFG.quick:
        base += " --quick"
    cmd = base + " --continue-on-collection-errors -vs"

    if result_file.exists():
        result_file.unlink()

    op_dir = CFG.output_dir.joinpath(op)
    ensure_dir(op_dir)
    dur = time.time()
    code = run_cmd(
        op,
        cmd,
        cwd=ROOT,
        env=env,
        timeout=CFG.timeout,
        flavor="accuracy",
    )
    dur = time.time() - dur

    if code == TIMEOUT:
        return {
            "status": "Timeout",
            "exit_code": TIMEOUT,
            "total": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": 0,
            "duration": dur,
        }

    if not result_file.exists():
        return {
            "status": "Error",
            "exit_code": code,
            "total": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": 1,
            "duration": dur,
            "data_file": None,
        }

    op_dir = CFG.output_dir.joinpath(op)
    dest = op_dir / "accuracy_result.json"
    shutil.move(result_file, str(dest))
    result_file = dest

    result = parse_accuracy_data(result_file)
    result["exit_code"] = code
    result["duration"] = dur
    result["data_file"] = str(result_file.relative_to(CFG.output_dir))
    return compact_accuracy_result(result)


def run_benchmark_q(gpu_id, op):
    """Run benchmark for one op. Returns result dict."""
    env = get_env(str(gpu_id))

    benchmark_dir = ROOT / "benchmark"
    op_dir = CFG.output_dir.joinpath(op)
    ensure_dir(op_dir)
    flagcv = env.get("FLAGCV_OPTEST") == "1"
    result_file = (op_dir / "cpp-event.json" if flagcv
                   else benchmark_dir / f"benchmark_{op}.json")
    result_file.unlink(missing_ok=True)
    dur = time.time()
    if flagcv:
        executable = env.get("FLAGCV_CPP_BENCHMARK")
        if not executable:
            return {"status": "Error", "reason": "FLAGCV_CPP_BENCHMARK is required",
                    "exit_code": 1, "duration": 0, "data": {}}
        cmd = shlex.join([sys.executable, str(ROOT / "tools" / "cpp_event_report.py"),
                          "--benchmark", executable, "--op", op, "--output", str(result_file.resolve())])
    else:
        marker = op_marker(op)
        cmd = (
            f"pytest {shlex.quote(str(benchmark_dir))} -m {shlex.quote(marker)} "
            f"--level core --record json --output {shlex.quote(str(result_file))} "
            "--continue-on-collection-errors"
        )
        if getattr(CFG, "base_data", None):
            cmd += f" --base-data={shlex.quote(CFG.base_data)}"
    code = run_cmd(
        op,
        cmd,
        cwd=ROOT,
        env=env,
        timeout=CFG.timeout,
        flavor="performance",
    )
    dur = time.time() - dur

    if code == TIMEOUT:
        return {
            "status": "Timeout",
            "exit_code": TIMEOUT,
            "duration": dur,
            "data": {},
        }

    if flagcv and code != 0:
        return {"status": "Error", "reason": "FlagCV C++ Event benchmark failed",
                "exit_code": code, "duration": dur, "data": {}}

    if not result_file.exists():
        return {
            "status": "NotFound",
            "duration": dur,
            "exit_code": code,
            "data": {},
        }

    dest = op_dir / "performance_result.json"
    shutil.move(result_file, str(dest))
    result_file = dest

    record = {
        "duration": dur,
        "exit_code": code,
        "data_file": str(result_file.relative_to(CFG.output_dir)),
        "data": {},
    }
    speedup_source = getattr(CFG, "speedup_source", "origin")
    record.update(parse_perf_data(op, result_file, speedup_source=speedup_source))
    invalid = invalid_latency_cases(record.get("data", {}))
    if invalid:
        record["status"] = "Error"
        zeros = sum(1 for s in invalid if "(latency=0)" in s)
        record["reason"] = (
            (
                f"latency=0 in {zeros} case(s)"
                if zeros == len(invalid)
                else f"invalid latency in {len(invalid)} case(s) ({zeros} latency=0)"
            )
            + ": "
            + "; ".join(invalid[:5])
        )
    return compact_performance_result(record, speedup_source=speedup_source)


# Textual marker of a Triton experimental language-extension (TLE) dependency.
# A FlagOS operator whose dispatched source imports ``triton.experimental.tle``
# (``...language``) is tagged with the "tle" label.
_TLE_IMPORT_MARKER = "triton.experimental.tle"


# Generic operator submodules of a FlagOS library, used only as an on-disk
# fallback when an operator cannot be resolved to a live callable.
_PUBLIC_OP_SUBMODULES = ("ops", "fused", "experimental_ops")


def _op_source_files(op):
    """Resolve the source files of the implementation ``op`` dispatches to.

    The operator is looked up on the top-level library module. On a vendor build
    this is the per-backend implementation, because ``SpecOpRegistrar.apply()``
    overrides the generic name in the library globals at import time; where there
    is no override it is the generic implementation. So the files reflect what
    actually runs on this chip, and the "tle" label is per-chip: a vendor kernel
    that uses TLE is tagged on that vendor, a generic TLE path is tagged
    everywhere. ``inspect.getfile`` resolves name/file mismatches (``dgeglu`` ->
    ``geglu.py``). The op's own file is returned together with the files of the
    sibling **submodules it imports as modules** (e.g. ``from . import regular,
    ring`` kernel helpers), one level deep and within the same top-level package;
    plain function imports (``from ...topk import topk``) are not followed, so an
    operator that merely calls a TLE operator is not tagged for the callee's use.
    Falls back to the conventional ``<submodule>/<op>.py`` path when the callable
    cannot be resolved. Returns a list of existing ``Path`` objects.
    """
    files: list[Path] = []
    target = getattr(GEMS_MODULE, op, None) if GEMS_MODULE is not None else None

    impl_module = inspect.getmodule(target) if target is not None else None
    if impl_module is not None:
        top = impl_module.__name__.split(".", 1)[0]
        modules = [impl_module]
        # Follow one level: only values bound as modules (kernel helpers the op
        # imports), within the same top-level package. Functions are skipped.
        for value in vars(impl_module).values():
            if (
                inspect.ismodule(value)
                and value is not impl_module
                and value.__name__.split(".", 1)[0] == top
            ):
                modules.append(value)
        for module in modules:
            try:
                path = Path(inspect.getfile(module))
            except TypeError:
                continue
            if path.is_file() and path not in files:
                files.append(path)

    if not files and GEMS_MODULE is not None:
        try:
            package_dir = Path(inspect.getfile(GEMS_MODULE)).parent
        except TypeError:
            package_dir = None
        if package_dir is not None:
            for sub in _PUBLIC_OP_SUBMODULES:
                candidate = package_dir / sub / f"{op}.py"
                if candidate.is_file():
                    files.append(candidate)
                    break
    return files


def _file_uses_tle(path):
    """Return True if ``path`` references the TLE import marker."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return False
    return _TLE_IMPORT_MARKER in text


def detect_tle_ops(ops):
    """Return the subset of ``ops`` whose dispatched implementation uses TLE.

    Detection is static and resolves each operator to the implementation that
    actually runs on this chip (vendor override if present, else generic): an
    operator is tagged when its source file, or a kernel submodule it imports one
    level deep, imports ``triton.experimental.tle.language``. The result is
    therefore per-chip. A static scan is used because the library imports the TLE
    probe eagerly at load time, so a runtime ``sys.modules`` check cannot
    attribute TLE to a specific operator.
    """
    tle_ops = set()
    for op in ops:
        try:
            if any(_file_uses_tle(path) for path in _op_source_files(op)):
                tle_ops.add(op)
        except Exception:  # noqa: BLE001 - detection must never abort a run
            continue
    return tle_ops


def _worker_checkpoint_path(gpu_id):
    return CFG.output_dir / f"summary{gpu_id}.jsonl"


def _append_checkpoint_record(checkpoint, record):
    """Durably append one compact JSON record to an open worker checkpoint."""
    checkpoint.write(json.dumps(record, separators=(",", ":")) + "\n")
    checkpoint.flush()
    os.fsync(checkpoint.fileno())


def _initialize_worker_checkpoint(gpu_id):
    """Atomically replace any stale checkpoint with this run's start record."""
    checkpoint_path = _worker_checkpoint_path(gpu_id)
    tmp_path = checkpoint_path.with_suffix(".jsonl.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as checkpoint:
            _append_checkpoint_record(checkpoint, {"type": "start", "gpu_id": gpu_id})
        os.replace(tmp_path, checkpoint_path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    return checkpoint_path


def _error_operator_result():
    return {
        "customized": False,
        "accuracy": {
            "status": "Error",
            "exit_code": None,
            "total": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": 1,
            "duration": 0,
        },
        "performance": {
            "status": "Error",
            "exit_code": None,
            "duration": 0,
            "data": {},
        },
        "labels": [],
    }


def worker_proc(gpu_id, work_queue, display_queue):
    # Redirect stdout/stderr to /dev/null to avoid file handle issues in subprocesses.
    # Open file handles in forked processes can cause deadlocks.
    sys.stdout = open(os.devnull, "w")
    sys.stderr = open(os.devnull, "w")

    notfound_result = {
        "status": "NotFound",
        "exit_code": 0,
        "total": 0,
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "errors": 0,
        "duration": 0,
    }

    # try/finally ensures the exit signal is always sent, even if the worker
    # crashes midway. Without this, display_loop would wait forever for a signal
    # that never arrives, causing the entire test run to hang indefinitely.
    try:
        checkpoint_path = _initialize_worker_checkpoint(gpu_id)
        with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
            while True:
                try:
                    op = work_queue.get_nowait()
                except queue_module.Empty:
                    break
                op = op.strip()
                if not op:
                    continue

                # Keep one operator failure from orphaning the remaining queue,
                # but always checkpoint a structured Error result for recovery.
                try:
                    op_dir = CFG.output_dir.joinpath(op)
                    ensure_dir(op_dir)

                    if op in CFG.accuracy_marks:
                        display_queue.put(("start", gpu_id, "accuracy", op))
                        acc = run_accuracy_q(gpu_id, op)
                        display_queue.put(
                            (
                                "done",
                                gpu_id,
                                "accuracy",
                                op,
                                acc.get("status", "Error"),
                                acc.get("duration", 0),
                            )
                        )
                    else:
                        acc = notfound_result
                        display_queue.put(
                            ("done", gpu_id, "accuracy", op, "NotFound", 0)
                        )

                    if op in CFG.benchmark_marks:
                        display_queue.put(("start", gpu_id, "benchmark", op))
                        perf = run_benchmark_q(gpu_id, op)
                        display_queue.put(
                            (
                                "done",
                                gpu_id,
                                "benchmark",
                                op,
                                perf.get("status", "Error"),
                                perf.get("duration", 0),
                            )
                        )
                    else:
                        perf = {
                            "status": "NotFound",
                            "exit_code": 0,
                            "duration": 0,
                            "data": {},
                        }
                        display_queue.put(
                            ("done", gpu_id, "benchmark", op, "NotFound", 0)
                        )

                    # Customized op list from the canonical FlagOS library. Not all
                    # libraries expose runtime.backend.get_customized_ops(); fall
                    # back to an empty list so a missing API never fails the op.
                    customized_ops = []
                    try:
                        if GEMS_MODULE is None:
                            raise RuntimeError("FlagOS library is not initialized")
                        customized_ops = [
                            item[0]
                            for item in GEMS_MODULE.runtime.backend.get_customized_ops()
                        ]
                    except Exception:
                        pass
                    # Static labels are precomputed once in main() and inherited
                    # by forked workers.
                    labels = (
                        ["tle"] if op in getattr(CFG, "tle_ops", frozenset()) else []
                    )
                    result = {
                        "customized": op in customized_ops,
                        "accuracy": acc,
                        "performance": perf,
                        "labels": labels,
                    }
                except Exception:
                    display_queue.put(("done", gpu_id, "accuracy", op, "Error", 0))
                    display_queue.put(("done", gpu_id, "benchmark", op, "Error", 0))
                    result = _error_operator_result()

                _append_checkpoint_record(
                    checkpoint, {"type": "operator", "op": op, "result": result}
                )

            _append_checkpoint_record(
                checkpoint, {"type": "complete", "gpu_id": gpu_id}
            )

    finally:
        # Always send exit signal, even if worker crashes midway.
        # This is critical: display_loop waits for exactly N exit signals (one per worker).
        # If any worker dies without sending this signal, the main loop hangs forever.
        display_queue.put(("exit", gpu_id))


def display_loop(queue, display, workers):
    """Main progress display loop.

    Args:
        queue: Message queue from workers
        display: LiveDisplay instance
        workers: List of Process objects (not count), used to detect dead workers

    This loop waits for "exit" signals from all workers. To prevent infinite hangs
    when a worker crashes without sending its signal, we use Process.is_alive() checks
    during queue timeouts to detect dead workers and break the loop gracefully.
    """
    # Track which workers have exited (by their Process object id)
    exited: set[Any] = set()
    # Build a map from gpu_id to Process for liveness checks
    gpu_to_proc = {getattr(p, "_gpu_id", None): p for p in workers}

    tests_done = 0
    per_gpu_done = {gid: 0 for gid in display.gpu_ids}

    while len(exited) < len(workers):
        try:
            msg = queue.get(timeout=1)
        except Exception:
            # Timeout: check if any worker died without sending "exit".
            # This handles hard crashes (OOM-kill, segfault, etc.) where the
            # worker's finally block never executes.
            for p in workers:
                if p not in exited and not p.is_alive():
                    gpu_id = getattr(p, "_gpu_id", "?")
                    n = per_gpu_done.get(gpu_id, 0)
                    display.log(
                        f"{RED}[ERROR]{NC} worker pid={p.pid} (GPU {gpu_id}) "
                        f"died without exit signal, exitcode={p.exitcode}"
                    )
                    display.update_gpu(
                        gpu_id,
                        f"{RED}[GPU {gpu_id:2d}] DIED ({n} ops, code={p.exitcode}){NC}",
                    )
                    exited.add(p)
            continue

        kind = msg[0]

        if kind == "exit":
            gpu_id = msg[1]
            n = per_gpu_done.get(gpu_id, 0)
            display.update_gpu(gpu_id, f"{DIM}[GPU {gpu_id:2d}] done ({n} ops){NC}")
            # Mark the corresponding Process as exited
            proc = gpu_to_proc.get(gpu_id)
            if proc:
                exited.add(proc)
            else:
                # Fallback: if we can't map gpu_id to proc, just count it
                # (shouldn't happen with proper setup, but defensive)
                exited.add(gpu_id)

        elif kind == "start":
            _, gpu_id, phase, op = msg
            label = "accuracy " if phase == "accuracy" else "benchmark"
            op_display = (
                op
                if len(op) <= display.op_width
                else op[: display.op_width - 3] + "..."
            )
            op_col = op_display.ljust(display.op_width)
            n = per_gpu_done.get(gpu_id, 0)
            if IS_TTY:
                display.update_gpu(
                    gpu_id,
                    f"[GPU {gpu_id:2d}] ({n:>3} done)  {label} {op_col}",
                )
            else:
                ts = datetime.datetime.now().strftime("%H:%M:%S")
                display.log(f"[INFO] [{ts}][GPU {gpu_id:2d}] {label} {op_col} ...")

        elif kind == "done":
            _, gpu_id, phase, op, status, dur = msg
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            label = "accuracy " if phase == "accuracy" else "benchmark"
            op_display = (
                op
                if len(op) <= display.op_width
                else op[: display.op_width - 3] + "..."
            )
            op_col = op_display.ljust(display.op_width)
            status_str = _format_status(status, dur)
            log_line = (
                f"{GREEN}[INFO]{NC} [{ts}][GPU {gpu_id:2d}]"
                f" {label} {op_col} {status_str}"
            )

            tests_done += 1
            if phase == "benchmark":
                per_gpu_done[gpu_id] = per_gpu_done.get(gpu_id, 0) + 1

            ops_done = tests_done // 2
            total_ops = display.op_count
            pct = ops_done * 100 // total_ops
            if not IS_TTY:
                total_w = len(str(total_ops))
                log_line += f"  ({pct:>3}% {ops_done:>{total_w}}/{total_ops} ops)"

            # Update progress state BEFORE log so the footer is drawn once
            # with the correct progress value.
            display.footer[0] = display._fmt_progress(tests_done)
            display.log(log_line)


def cleanup_intermediate_files():
    patterns = [
        (ROOT / "tests", "accuracy_*.json"),
        (ROOT / "benchmark", "benchmark_*.json"),
    ]
    for directory, pattern in patterns:
        for f in directory.glob(pattern):
            try:
                f.unlink()
            except OSError:
                pass

    if hasattr(CFG, "output_dir"):
        for f in CFG.output_dir.glob("summary*.tmp"):
            try:
                f.unlink()
            except OSError:
                pass


def _read_worker_checkpoint(gpu_id, checkpoint_path):
    """Read recoverable operator records and validate one worker protocol."""
    operator_results: dict[str, Any] = {}
    seen_ops = set()
    valid = True
    start_valid = False
    complete_line = None
    last_line = 0

    if not checkpoint_path.exists():
        perror(f"GPU {gpu_id} failed to produce a checkpoint, recovery needed.")
        return operator_results, False

    try:
        checkpoint = checkpoint_path.open("r", encoding="utf-8")
    except OSError as error:
        perror(f"GPU {gpu_id} checkpoint cannot be read: {error}")
        return operator_results, False

    with checkpoint:
        for line_number, line in enumerate(checkpoint, start=1):
            last_line = line_number
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                perror(f"GPU {gpu_id} checkpoint line {line_number} is invalid JSON.")
                valid = False
                continue

            if not isinstance(record, dict):
                perror(f"GPU {gpu_id} checkpoint line {line_number} is not an object.")
                valid = False
                continue

            record_type = record.get("type")
            if line_number == 1:
                if record_type != "start":
                    perror(f"GPU {gpu_id} checkpoint does not start with start.")
                    valid = False
                elif record.get("gpu_id") != gpu_id:
                    perror(f"GPU {gpu_id} checkpoint start has a mismatched GPU ID.")
                    valid = False
                else:
                    start_valid = True
                continue

            if record_type == "operator":
                if complete_line is not None:
                    perror(f"GPU {gpu_id} checkpoint has a record after complete.")
                    valid = False
                    continue
                op = record.get("op")
                result = record.get("result")
                if not isinstance(op, str) or not op or not isinstance(result, dict):
                    perror(
                        f"GPU {gpu_id} checkpoint line {line_number} has an "
                        "invalid operator record."
                    )
                    valid = False
                    continue
                if op in seen_ops:
                    perror(f"GPU {gpu_id} checkpoint repeats operator {op}.")
                    valid = False
                    continue
                seen_ops.add(op)
                if start_valid:
                    operator_results[op] = result
            elif record_type == "complete":
                if record.get("gpu_id") != gpu_id:
                    perror(f"GPU {gpu_id} checkpoint complete has a mismatched GPU ID.")
                    valid = False
                if complete_line is not None:
                    perror(f"GPU {gpu_id} checkpoint repeats complete.")
                    valid = False
                else:
                    complete_line = line_number
            else:
                perror(
                    f"GPU {gpu_id} checkpoint line {line_number} has unknown "
                    f"record type {record_type!r}."
                )
                valid = False

    if not start_valid:
        valid = False
    if complete_line is None:
        perror(f"GPU {gpu_id} checkpoint is incomplete (missing complete).")
        valid = False
    elif complete_line != last_line:
        perror(f"GPU {gpu_id} checkpoint complete is not the final record.")
        valid = False

    return operator_results, valid


def _aggregate_worker_checkpoints(gpu_ids, expected_ops):
    """Aggregate JSONL checkpoints and require exact, duplicate-free coverage."""
    op_data = {}
    owner_by_op: dict[str, Any] = {}
    checkpoints_valid = True
    worker_checkpoint_paths = [_worker_checkpoint_path(gpu_id) for gpu_id in gpu_ids]

    for gpu_id, checkpoint_path in zip(gpu_ids, worker_checkpoint_paths, strict=True):
        worker_results, worker_valid = _read_worker_checkpoint(gpu_id, checkpoint_path)
        checkpoints_valid = checkpoints_valid and worker_valid
        for op, result in worker_results.items():
            if op in owner_by_op:
                perror(
                    f"Operator {op} appears in GPU {owner_by_op[op]} and GPU "
                    f"{gpu_id} checkpoints."
                )
                checkpoints_valid = False
                continue
            owner_by_op[op] = gpu_id
            op_data[op] = result

    expected = set(expected_ops)
    actual = set(op_data)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        perror(f"Worker checkpoints are missing operators: {', '.join(missing)}")
        checkpoints_valid = False
    if extra:
        perror(f"Worker checkpoints contain unexpected operators: {', '.join(extra)}")
        checkpoints_valid = False

    return op_data, worker_checkpoint_paths, checkpoints_valid


def _write_final_summary(final_data, worker_checkpoint_paths, *, cleanup_workers):
    """Atomically publish and verify the final summary before removing checkpoints."""
    json_path = CFG.output_dir / "summary.json"
    tmp_path = CFG.output_dir / "summary.json.tmp"
    try:
        with tmp_path.open("w", encoding="utf-8") as output:
            json.dump(final_data, output, indent=2)
            output.flush()
            os.fsync(output.fileno())
        os.replace(tmp_path, json_path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise

    with json_path.open("r", encoding="utf-8") as published:
        verified_data = json.load(published)
    verified_result = (
        verified_data.get("result") if isinstance(verified_data, dict) else None
    )
    expected_result = final_data["result"]
    if (
        not isinstance(verified_result, dict)
        or verified_data.get("total_ops") != len(verified_result)
        or verified_result != expected_result
    ):
        raise ValueError(f"Published final summary failed validation: {json_path}")

    if cleanup_workers:
        for worker_checkpoint in worker_checkpoint_paths:
            try:
                worker_checkpoint.unlink()
            except OSError as error:
                pwarn(
                    f"Failed to remove worker checkpoint {worker_checkpoint}: {error}"
                )


def terminate_workers():
    for p in WORKER_PROCESSES:
        if p.is_alive() and p.pid is not None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except (OSError, ProcessLookupError):
                pass
    for p in WORKER_PROCESSES:
        p.join(timeout=5)
        if p.is_alive():
            p.kill()


def handle_interrupt(signum, frame):
    global INTERRUPTED
    if INTERRUPTED:
        return
    INTERRUPTED = True
    if IS_TTY:
        sys.stdout.write("\n")
    pwarn("Interrupted. Cleaning up ...")
    terminate_workers()
    cleanup_intermediate_files()
    pwarn("Cleanup done.")
    sys.exit(1)


def _unique_ops(items):
    """Return non-empty operator IDs in first-seen order without duplicates."""
    return list(dict.fromkeys(item.strip() for item in items if item.strip()))


def _selection_source_label(source, source_file=None):
    """Return a concise operator-selection source label for console output."""
    if source_file is None:
        return source
    return f"{source}: {Path(source_file).name}"


def _entry_count_label(count):
    """Return an operator entry count with the correct singular or plural noun."""
    noun = "entry" if count == 1 else "entries"
    return f"{count} {noun}"


def _read_op_list_file(path):
    """Read an operator list file, ignoring blank lines and comments."""
    try:
        with open(path, encoding="utf-8") as file:
            return _unique_ops(
                line for line in file if not line.strip().startswith("#")
            )
    except Exception as error:
        raise OperatorSelectionError(
            f"Failed reading the specified operator list file {path}: {error}"
        ) from error


def _ops_for_stages(op_catalog):
    """Select inventory operators using the configured stages and start ID."""
    effective_stages = []
    for value in OPTS.stages.split(","):
        stage = value.strip()
        if stage not in ["alpha", "beta", "stable", "all", "removed"]:
            pwarn(f"ignoring unsupported stage name '{value}'...")
            continue
        if stage == "all":
            effective_stages = ["alpha", "beta", "stable"]
            break
        effective_stages.append(stage)

    if not effective_stages:
        effective_stages = ["stable"]

    ops = []
    for op in op_catalog:
        stages = op.get("stages", [])
        if len(stages) == 0:
            continue
        stage = next(iter(stages[-1].keys()), None)
        if stage not in effective_stages:
            continue
        if OPTS.start is not None and op["id"] < OPTS.start:
            continue
        ops.append(op["id"])
    return _unique_ops(ops)


def get_ops_to_test():
    op_catalog = get_ops_from_inventory()
    skip_cpu_tests = []
    for op in op_catalog:
        labels = op.get("labels", [])
        if "NoCPU" in labels:
            skip_cpu_tests.append(op["id"])
    CFG.skip_cpu_tests = skip_cpu_tests
    CFG.all_op_ids = {op["id"] for op in op_catalog}

    has_ops = OPTS.ops is not None
    has_op_list_file = OPTS.op_list_file is not None
    if has_ops and has_op_list_file:
        pwarn("Both --ops and --op-list-file specified; using --ops.")

    if has_ops:
        included_ops = _unique_ops(OPTS.ops.split(","))
        include_source = "--ops"
        include_file = None
    elif has_op_list_file:
        included_ops = _read_op_list_file(OPTS.op_list_file)
        include_source = "--op-list-file"
        include_file = OPTS.op_list_file
    else:
        included_ops = _ops_for_stages(op_catalog)
        include_source = f"--stages {OPTS.stages}"
        include_file = None

    has_exclude_ops = OPTS.exclude_ops is not None
    has_exclude_op_list_file = OPTS.exclude_op_list_file is not None
    if has_exclude_ops and has_exclude_op_list_file:
        pwarn(
            "Both --exclude-ops and --exclude-op-list-file specified; "
            "using --exclude-ops."
        )

    if has_exclude_ops:
        excluded_ops = _unique_ops(OPTS.exclude_ops.split(","))
        exclude_source = "--exclude-ops"
        exclude_file = None
    elif has_exclude_op_list_file:
        excluded_ops = _read_op_list_file(OPTS.exclude_op_list_file)
        exclude_source = "--exclude-op-list-file"
        exclude_file = OPTS.exclude_op_list_file
    else:
        excluded_ops = []
        exclude_source = "none"
        exclude_file = None

    excluded_set = set(excluded_ops)
    matched_count = sum(op in excluded_set for op in included_ops)
    selected_ops = [op for op in included_ops if op not in excluded_set]
    CFG.operator_selection = types.SimpleNamespace(
        explicit=any(
            [has_ops, has_op_list_file, has_exclude_ops, has_exclude_op_list_file]
        ),
        include_count=len(included_ops),
        include_source=include_source,
        include_file=include_file,
        exclude_count=len(excluded_ops),
        exclude_source=exclude_source,
        exclude_file=exclude_file,
        excluded_ops=excluded_ops,
        matched_count=matched_count,
        selected_count=len(selected_ops),
    )
    return selected_ops


def _parse_marks_file(marks_file):
    marks = set()
    try:
        with open(marks_file) as f:
            data = yaml.safe_load(f)
        if data:
            for item in data:
                for mark in item.get("marks", []):
                    marks.add(mark)
    except Exception as e:
        pwarn(f"Failed to read or parse marks file {marks_file}: {e}")
    return marks


def collect_marks(ops):
    if len(ops) <= 10:
        pinfo(f"Only {len(ops)} operators requested, skipping mark collection")
        return set(ops), set(ops)

    accuracy_marks = set()
    benchmark_marks = set()

    with tempfile.TemporaryDirectory() as tmpdir:
        acc_file = os.path.join(tmpdir, "accuracy_marks.yaml")
        bench_file = os.path.join(tmpdir, "benchmark_marks.yaml")

        pinfo("Collecting accuracy test marks ...")
        subprocess.call(
            [
                "pytest",
                f"--collect-marks={acc_file}",
                "--collect-only",
                "--continue-on-collection-errors",
                "tests/",
            ],
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if os.path.exists(acc_file):
            accuracy_marks = _parse_marks_file(acc_file)
            if accuracy_marks:
                pinfo(f"Found accuracy tests for {len(accuracy_marks)} operators")
            else:
                pwarn("Marks file empty, falling back to all ops for accuracy")
                accuracy_marks = set(ops)
        else:
            pwarn(
                "Failed to collect accuracy marks, all ops will be tested for accuracy"
            )
            accuracy_marks = set(ops)

        pinfo("Collecting benchmark marks ...")
        subprocess.call(
            [
                "pytest",
                f"--collect-marks={bench_file}",
                "--collect-only",
                "--continue-on-collection-errors",
                "benchmark/",
            ],
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if os.path.exists(bench_file):
            benchmark_marks = _parse_marks_file(bench_file)
            if benchmark_marks:
                pinfo(f"Found benchmark tests for {len(benchmark_marks)} operators")
            else:
                pwarn("Marks file empty, falling back to all ops for benchmark")
                benchmark_marks = set(ops)
        else:
            pwarn("Failed to collect benchmark marks, all ops will be benchmarked")
            benchmark_marks = set(ops)

    # Ensure all requested ops are included even if mark collection missed them
    accuracy_marks.update(ops)
    benchmark_marks.update(ops)
    return accuracy_marks, benchmark_marks


def main():
    global OPTS, ROOT

    signal.signal(signal.SIGINT, handle_interrupt)
    signal.signal(signal.SIGTERM, handle_interrupt)

    parser = argparse.ArgumentParser(
        description=(
            "FlagGems operator accuracy & performance automated test scheduler.\n"
            "Supports multi-GPU parallel scheduling: each GPU has a worker process\n"
            "that sequentially runs pytest accuracy tests and benchmark tests.\n"
            "Operator list defaults to conf/operators.yaml, filtered by --stages."
        ),
        epilog=(
            "Examples:\n"
            "  flagos-optest --gpus 0,1,2,3 --dump-output\n"
            "  flagos-optest /path/to/project --gpus 0,1\n"
            '  flagos-optest --ops "add,softmax,multinomial" --gpus 0\n'
            "  flagos-optest --op-list-file my_ops.txt --gpus all\n"
            '  flagos-optest --stages all --exclude-ops "scatter,index_add"\n'
            "  flagos-optest --timeout 3600 --gpus all\n"
            '  flagos-optest --start mul --stages "stable,beta" --gpus 0,1\n'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "directory",
        nargs="?",
        default=project_directory("."),
        type=project_directory,
        metavar="DIRECTORY",
        help="Target project directory. Default: current directory.",
    )
    parser.add_argument(
        "--ops",
        required=False,
        metavar="OPS",
        help=(
            "Comma-separated operator ID list. Directly specify operators to test, "
            "bypassing operators.yaml stage filtering. "
            'Example: --ops "add,mul,softmax"'
        ),
    )
    parser.add_argument(
        "--op-list-file",
        required=False,
        metavar="FILE",
        help=(
            "Read operator list from file, one ID per line (# = comment). "
            "Priority: --ops > --op-list-file > --stages"
        ),
    )
    parser.add_argument(
        "--exclude-ops",
        required=False,
        metavar="OPS",
        help=(
            "Comma-separated operator ID list to omit from the selected operators. "
            'Example: --exclude-ops "add,mul"'
        ),
    )
    parser.add_argument(
        "--exclude-op-list-file",
        required=False,
        metavar="FILE",
        help=(
            "Read operator IDs to omit from a file, one ID per line "
            "(# = comment). Priority: --exclude-ops > --exclude-op-list-file"
        ),
    )
    parser.add_argument(
        "--start",
        required=False,
        metavar="OP_ID",
        help=(
            "Start from this operator ID; only test operators with "
            "lexicographic order >= this ID. Useful for resuming."
        ),
    )
    parser.add_argument(
        "--gpus",
        default="0",
        metavar="GPUS",
        help=(
            'Comma-separated GPU ID list, or "all" for all detected GPUs. '
            'Default: "0" (single GPU). Example: --gpus "0,1,2,3"'
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help=(
            "Test results output directory (relative or absolute path). "
            "Default: logs_results_YYYYMMDD_HHMM"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=positive_int,
        default=DEFAULT_COMMAND_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=(
            "Timeout in seconds for each accuracy or performance subprocess. "
            f"Default: {DEFAULT_COMMAND_TIMEOUT_SECONDS}"
        ),
    )
    parser.add_argument(
        "--stages",
        required=False,
        default="stable",
        metavar="STAGES",
        help=(
            "Comma-separated operator stage filter. "
            "Options: alpha, beta, stable, all, removed. "
            'Default: "stable". Example: --stages "stable,beta"'
        ),
    )
    parser.add_argument(
        "--dump-output",
        action="store_true",
        default=False,
        help="Save each test's stdout/stderr to log files (default: discard)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        default=False,
        help="Run tests in quick mode (reduced parameter combinations for faster testing)",
    )
    parser.add_argument(
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help="ANSI color output mode: auto (TTY only), always, never. Default: auto",
    )
    parser.add_argument(
        "--base-data",
        metavar="FILE",
        default=None,
        help="Optional ops-baseline JSON; matched external speedup wins in summaries.",
    )
    parser.add_argument(
        "--speedup-source",
        choices=["origin", "nv_baseline"],
        default="origin",
        help=(
            "Which ratio summary.json reports per shape when --base-data is set. "
            "'origin' (default) prefers the on-machine gems-vs-torch speedup; "
            "'nv_baseline' prefers the vs-baseline ratio and falls back to the "
            "on-machine speedup. Without --base-data only the on-machine ratio is "
            "available. Each shape's 'speedup_source' field records the source "
            "actually used."
        ),
    )
    OPTS = parser.parse_args()
    ROOT = OPTS.directory
    os.chdir(ROOT)
    pinfo(f"Project root ... {ROOT}")
    CFG.base_data = str(Path(OPTS.base_data).resolve()) if OPTS.base_data else None
    CFG.speedup_source = OPTS.speedup_source
    CFG.dump_output = OPTS.dump_output
    CFG.quick = OPTS.quick
    CFG.start = OPTS.start
    CFG.timeout = OPTS.timeout

    # Apply color mode (IS_TTY controls cursor-based footer, USE_COLORS controls ANSI colors)
    global USE_COLORS, RED, GREEN, YELLOW, CYAN, DIM, NC
    if OPTS.color == "always":
        USE_COLORS = True
        RED, GREEN, YELLOW, CYAN, DIM, NC = (
            "\033[31m",
            "\033[32m",
            "\033[93m",
            "\033[36m",
            "\033[2m",
            "\033[0m",
        )
    elif OPTS.color == "never":
        USE_COLORS = False
        RED = GREEN = YELLOW = CYAN = DIM = NC = ""

    try:
        ops = get_ops_to_test()
    except OperatorSelectionError as error:
        perror(str(error))
        sys.exit(1)

    selection = getattr(
        CFG, "operator_selection", types.SimpleNamespace(explicit=False)
    )
    if selection.explicit:
        include_label = _selection_source_label(
            selection.include_source, selection.include_file
        )
        exclude_label = _selection_source_label(
            selection.exclude_source, selection.exclude_file
        )
        pinfo("Operator selection ...")
        pinfo(f"  Included ... {selection.include_count} ({include_label})")
        pinfo(f"  Exclusions ... {selection.exclude_count} ({exclude_label})")
        pinfo(f"  Matched exclusions ... {selection.matched_count}")
        pinfo(f"  Selected ... {selection.selected_count}")
        if selection.exclude_count:
            exclusion_list_source = (
                Path(selection.exclude_file).name
                if selection.exclude_file is not None
                else selection.exclude_source
            )
            pinfo(
                f"Operator exclusions ... {exclusion_list_source} "
                f"({_entry_count_label(selection.exclude_count)}):"
            )
            for excluded_op in selection.excluded_ops:
                pinfo(f"  {excluded_op}")
    op_count = len(ops)
    if op_count == 0:
        pwarn("No operators to test. Please specify at least one operator.")
        sys.exit(1)
    pinfo(f"Testing {op_count} operators ...")

    # ---- Record the start time of the whole test run ----
    # Kept as a datetime object so the total elapsed time can be computed
    # once all accuracy/benchmark tests finish.
    test_start_time = datetime.datetime.now()
    pinfo(f"Test started at ... {test_start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    pinfo(f"Command timeout ... {CFG.timeout} seconds")

    probe_env()

    if OPTS.gpus.strip().lower() == "all":
        dev_count = ENV_INFO.get("torch", {}).get("device_count", 0)
        if dev_count == 0:
            perror("--gpus all specified but no devices detected.")
            sys.exit(1)
        gpu_ids = list(range(dev_count))
    else:
        gpu_list = OPTS.gpus.strip().split(",")
        gpu_ids = [int(x) for x in gpu_list if x.strip()]
        if not gpu_ids:
            perror("No GPU IDs specified.")
            sys.exit(1)
    gpu_count = len(gpu_ids)

    # Don't spawn more workers than there are ops to test
    if gpu_count > op_count:
        gpu_ids = gpu_ids[:op_count]
        gpu_count = op_count

    try:
        check_shared_memory(gpu_count)
    except InfrastructureError as error:
        perror(f"Infrastructure preflight failed: {error}")
        sys.exit(INFRASTRUCTURE_EXIT_CODE)

    CFG.accuracy_marks, CFG.benchmark_marks = collect_marks(ops)

    CFG.ops = ops

    # Static operator labels, computed once after probe_env() has imported the
    # library and before workers fork so every worker inherits the result.
    CFG.tle_ops = detect_tle_ops(ops)
    if CFG.tle_ops:
        pinfo(f"TLE operators ... {len(CFG.tle_ops)} tagged")

    if OPTS.output_dir is None:
        output_dir = Path(
            f"logs_results_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}"
        )
    else:
        output_dir = Path(OPTS.output_dir)
    ensure_dir(output_dir)
    CFG.output_dir = output_dir

    op_width = min(max(len(op) for op in ops), 40) if ops else 20

    work_queue: Any = Queue()
    for op in ops:
        work_queue.put(op)

    display_queue: Any = Queue()
    display = LiveDisplay(gpu_ids, op_count, op_width=op_width)

    for gpu in gpu_ids:
        p = Process(target=worker_proc, args=(gpu, work_queue, display_queue))
        p._gpu_id = gpu  # type: ignore[attr-defined]
        p.start()
        WORKER_PROCESSES.append(p)

    display.init()
    display_loop(
        display_queue, display, WORKER_PROCESSES
    )  # Pass process list, not count

    for p in WORKER_PROCESSES:
        p.join()

    display.finish()

    # ---- Record the end time of the whole test run ----
    # Replaces the old `timestamp`; the run's end time is stored directly as
    # `end_time` in summary.json and reused for the elapsed-time calculation.
    test_end_time = datetime.datetime.now()

    # Total wall-clock time the whole run took (start -> end).
    total_duration = round((test_end_time - test_start_time).total_seconds(), 2)
    total_duration_str = str(datetime.timedelta(seconds=int(total_duration)))

    op_data, worker_checkpoint_paths, worker_checkpoints_complete = (
        _aggregate_worker_checkpoints(gpu_ids, ops)
    )

    final_data = {
        "timestamp": test_end_time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_duration": total_duration_str,
        "total_ops": len(op_data),
        "accuracy_counts": count_op_statuses(op_data, "accuracy"),
        "performance_counts": count_op_statuses(op_data, "performance"),
        "env": ENV_INFO,
        "result": op_data,
    }

    _write_final_summary(
        final_data,
        worker_checkpoint_paths,
        cleanup_workers=worker_checkpoints_complete,
    )

    cleanup_intermediate_files()
    pinfo(f"Total operators ... {final_data['total_ops']}")
    accuracy_summary = format_status_counts(final_data["accuracy_counts"])
    if accuracy_summary:
        pinfo(f"Accuracy operators ... {accuracy_summary}")
    performance_summary = format_status_counts(final_data["performance_counts"])
    if performance_summary:
        pinfo(f"Performance operators ... {performance_summary}")
    pinfo(f"Total elapsed time ... {total_duration_str} ({total_duration}s)")
    pinfo("Test completed.")


if __name__ == "__main__":
    main()
