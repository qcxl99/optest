"""Run the real config resolver and exercise the collector/consumer on Host."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FLAGCV = Path(os.environ.get("FLAGCV_CONTRACT_ROOT", ROOT.parent / "FlagCV")).resolve()


def resolver(workflow, step):
    cfg = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())
    return next(item["run"] for item in cfg["jobs"]["prepare"]["steps"] if item.get("id") == step)


def test_real_candidate_and_baseline_workflow_resolvers(tmp_path):
    output = tmp_path / "matrix"
    env = {**os.environ, "GITHUB_OUTPUT": str(output), "REPO_INPUT": "FlagCV", "REF_INPUT": "",
           "VENDORS_INPUT": "", "OPS_INPUT": "add"}
    subprocess.run([sys.executable, "-c", resolver("ops-test.yaml", "build-matrix")],
                   cwd=ROOT, env=env, check=True)
    resolved = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert resolved["target_repo"] == "qcxl99/FlagCV"
    assert resolved["checkout_ref"] == "delivery/six-operators-standards"
    assert resolved["ops"] == "add"
    [chip] = json.loads(resolved["matrix_container"])["include"]
    settings = json.loads(chip["test_env"])
    assert chip["name"] == settings["OPTEST_TARGET_CHIP"] == "BW1000"
    assert settings["GEMS_VENDOR"] == "hygon" and settings["FLAGCV_OPTEST"] == "1"
    assert chip["base_data_optional"]
    assert chip["base_data"] == "data/op_flagcv_perf_baseline.json"
    published = json.loads((ROOT / chip["base_data"]).read_text())
    assert published["_environment"]["reference_chip"] == "H100 80GB HBM3"
    code = resolver("nv_baseline.yaml", "resolve")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "no verified CI image" in result.stderr and "collect_registered.py" in result.stderr
    for name in ("FlagGems", "FlagGems-vllm", "FlagGems-sglang", "FlagTrain"):
        output.unlink(missing_ok=True)
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**env, "REPO_INPUT": name}, check=True)
        assert f"target_repo=flagos-ai/{name}\n" in output.read_text()


def test_portable_registration_plan():
    if not FLAGCV.is_dir():
        pytest.skip("set FLAGCV_CONTRACT_ROOT to the FlagCV checkout")
    entry = ROOT / "src/nv_baseline/collect_registered.py"
    plan = json.loads(subprocess.check_output([sys.executable, str(entry), "FlagCV", str(FLAGCV), "--plan"], cwd=ROOT))
    assert plan["repo"] == "qcxl99/FlagCV" and plan["ref"] == "delivery/six-operators-standards"
    command = plan["command"]
    assert Path(command[1]).name == "collect_baseline_nvidia.py"
    assert Path(command[command.index("--ops-dir") + 1]) == FLAGCV / "baseline"
    assert command[command.index("--reference-chip") + 1] == "H100 80GB HBM3"
    assert command[command.index("--output") + 1].endswith(
        "op_flagcv_perf_baseline.json"
    )
    alternate = json.loads(subprocess.check_output(
        [sys.executable, str(entry), "FlagCV", str(FLAGCV), "--reference-chip", "H20", "--plan"], cwd=ROOT,
    ))["command"]
    assert alternate[alternate.index("--reference-chip") + 1] == "H20"


def test_ncu_csv_evidence_with_real_recipe_and_opt_table(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not FLAGCV.is_dir():
        pytest.skip("set FLAGCV_CONTRACT_ROOT to the FlagCV checkout")
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    monkeypatch.syspath_prepend(str(FLAGCV))
    from nv_baseline import collect_baseline_nvidia as ncu
    from helpers.baseline import external_result
    from helpers.benchmark_protocol import PROFILES
    from runtime.identity import identify
    from workloads.core import canonical, python_cases, shape_key

    modules = dict(ncu._discover_ops(FLAGCV / "baseline"))
    assert set(modules) == {"add", "subtract", "multiply", "bitwise_not", "bitwise_and", "flip"}
    for name, recipe in modules.items():
        configs = [recipe.config(binding, dtype) for binding in recipe.grid() for dtype in recipe.DTYPES]
        assert sorted(canonical(cfg) for cfg in configs if cfg) == sorted(
            canonical(row["config"]) for _, row in python_cases(name)
        )
        assert recipe.NATIVE_API == "FlagCV OpenCV CUDA bridge" and callable(recipe.resource_descriptor)

    row = next(row for _, row in reversed(list(python_cases("add"))) if row["dtype"] == "torch.float32")
    columns = [ncu.KERNEL_NAME_COL, ncu.DURATION, ncu.MEMORY_BYTES, *ncu.UTIL.values(), *ncu.FLOP_CUDA_CORE]
    units = ["", "nsecond", "byte", "%", "%", "%", *("inst",) * 6]
    values = ["fixture_kernel", "20000", "99532800", "80", "0", "25", "8294400", "0", "0", "0", "0", "0"]

    def csv_data(cells, metric_units=units):
        return "\n".join(",".join(line) for line in (columns, metric_units, cells))

    def profile(cells, repeats=1, metric_units=units):
        strict = ncu._parse_ncu_csv(
            csv_data(cells, metric_units), columns[1:], missing=None, duration_us=True,
        )
        return ncu._resource_profile(strict, 99532800, 52428800, repeats, "fixture.ncu-rep")

    assert profile(values)["resource_precision"] == "fp32"
    modern = profile(["fixture_kernel", "20", "99532.8", *values[3:]],
                     metric_units=["", "us", "Kbyte", *units[3:]])
    assert modern["resource_profile"]["kernel_duration_us"] == 20
    assert modern["resource_profile"]["dram_bytes"] == 99532800
    invalid = profile(values, metric_units=["", "us", "sector", *units[3:]])
    assert "invalid" in invalid["resource_profile"]["exclusion"]
    assert profile([*values[:-1], "1"])["resource_precision"] is None
    assert "invalid" in profile([*values[:-1], "n/a"])["resource_profile"]["exclusion"]
    assert "single invocation" in profile(values, 100)["resource_profile"]["exclusion"]
    aggregate = ncu._parse_ncu_csv(csv_data(values), columns[1:])
    measured = ncu._parse_ncu_csv(csv_data(values), [ncu.DURATION], missing=None, duration_us=True)
    kernels = ncu._build_per_kernel(aggregate, None, durations_us=measured[ncu.DURATION])
    assert "kernel_duration_us" not in ncu._build_per_kernel(aggregate, None, durations_us=[None])[0]
    metadata = {**profile(values), "per_kernel": kernels}
    protocol = PROFILES["default"].name
    record = ncu._finalize_record(0.040, metadata, config=row["config"])
    assert record["per_kernel"][0]["kernel_duration_us"] == 20
    assert record["per_kernel"][0]["T_us"] == 40
    record["timing_protocol"] = protocol
    factors = ncu.build_scaling_factors()
    target_factor = next(chip["measured"]["vector"]["fp32"] for chip in factors["chips"] if chip["chip"] == "BW1000")
    data = {"_environment": {"hardware": {"gpu": {"name": "NVIDIA H800"}}, "reference_chip": "H800"},
            "_scaling_factors": factors, "add": {"shapes": {shape_key(row["config"]): {row["dtype"]: record}}}}
    baseline = tmp_path / "csv-fixture.json"
    baseline.write_text(json.dumps(data))
    target = identify("hygon", {"name": "BW", "arch": "gfx936", "compute_units": 80}, "BW1000")
    result = external_result(baseline, row, 0.080, protocol, target)
    assert result["base_raw_speedup"] == 0.5
    assert result["base_scaling_factor"] == target_factor
    assert result["compared_speedup"] == pytest.approx(0.5 / target_factor)
    assert result["normalization"]["precision"] == "fp32"
    assert result["normalization"]["reference_profile"]["kernel_duration_us"] == 20
