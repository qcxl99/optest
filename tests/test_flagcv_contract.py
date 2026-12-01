"""Host-only contract with the adjacent FlagCV checkout (or FLAGCV_CONTRACT_ROOT)."""

import json
import shlex
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagos_optest.performance_report import parse_perf_data
from flagos_optest.result_details import hydrate_operator_details


@pytest.fixture
def flagcv_report(tmp_path):
    root = Path(os.environ.get(
        "FLAGCV_CONTRACT_ROOT", Path(__file__).resolve().parents[2] / "FlagCV"
    )).resolve()
    if not (root / "helpers" / "benchmark.py").is_file():
        pytest.skip("set FLAGCV_CONTRACT_ROOT to the FlagCV checkout")
    output = tmp_path / "source.json"
    subprocess.run([sys.executable, "-c", """
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from helpers import benchmark
from helpers.baseline import comparison, external_result
from helpers.benchmark_protocol import PROFILES
from workloads.core import python_cases

groups = defaultdict(list)
for _, row in python_cases('flip'):
    groups[row['dtype'], json.dumps(row['shape'], sort_keys=True)].append(row)
rows = next(group for group in groups.values() if len(group) >= 3)
states = dict(zip((row['case_id'] for row in rows), ('missing', 'native', 'failed')))

def fixture_timing(config, op_name, candidate, args, row):
    state = states[row['case_id']]
    external = external_result(None, row, 1.0, PROFILES['default'].name)
    native = {'missing': 'unavailable', 'native': 'passed', 'failed': 'failed'}[state]
    reason = 'synthetic comparator failure' if state == 'failed' else None
    ratio = 2.0 if state == 'native' else None
    if state != 'missing':
        external.update(compared_speedup=9.0, base_raw_speedup=3.0,
                        base_scaling_factor=3.0, base_data_source='fixture.json',
                        base_miss_reason=None, normalization={
                            'basis': 'dual_profile' if state == 'failed' else 'nvidia_reference',
                            'resource': 'cuda', 'precision': 'fp32', 'reference_chip': 'H800',
                            'factor_source': 'hardware_specs.json', 'target_factor': 3.0,
                        })
    return dict(latency=1.0, latency_base=ratio, speedup=ratio,
                native_status=native, native_reason=reason, device_identity={'chip': 'BW1000'}, **external,
                **comparison(native, ratio, external))

benchmark._time_case = fixture_timing
config = SimpleNamespace(getoption={'device': 'cpu'}.get,
                         _flagcv_selected_cases=set(states),
                         _evaluation=SimpleNamespace(records=[], payload={}))
request = SimpleNamespace(getfixturevalue=lambda name: SimpleNamespace(source='builtin'),
                          node=SimpleNamespace(nodeid='benchmark/test_flip_benchmark.py'))
benchmark.run(request, config, op_name='flip', make_inputs=lambda *args: ())
Path(sys.argv[1]).write_text(json.dumps(config._evaluation.payload))
""", str(output)], cwd=root, check=True)
    return json.loads(output.read_text())


def write_report(tmp_path, report):
    output = tmp_path / "performance.json"
    output.write_text(json.dumps(report))
    return output


def select_rows(report, statuses):
    group = report["flip"]["details"][0]
    group["result"] = [row for row in group["result"] if row["formal_status"] in statuses]
    return group["result"]


def test_latency_only_without_skip_reason(tmp_path, flagcv_report):
    [row] = select_rows(flagcv_report, {"missing"})
    parsed = parse_perf_data("flip", write_report(tmp_path, flagcv_report))
    [dtype] = parsed["data"].values()
    assert dtype["details"][row["case_id"]]["gems"] == 1.0
    assert dtype["speedup"] is None
    assert dtype["sample_count"] == 1 and dtype["speedup_count"] == 0


def test_flip_codes_with_same_shape_and_dtype(tmp_path, flagcv_report):
    rows = select_rows(flagcv_report, {"passed", "failed"})
    assert len(rows) == 2 and rows[0]["shape_detail"] == rows[1]["shape_detail"]
    assert rows[0]["params"]["flip_code"] != rows[1]["params"]["flip_code"]
    parsed = parse_perf_data("flip", write_report(tmp_path, flagcv_report))
    [dtype] = parsed["data"].values()
    assert len(dtype["details"]) == 2
    assert set(dtype["details"]) == {row["case_id"] for row in rows}
    for row in rows:
        assert dtype["details"][row["case_id"]]["shape_detail"] == row["shape_detail"]


@pytest.mark.parametrize("source", ["origin", "nv_baseline"])
def test_formal_native_failure_has_no_ratio(tmp_path, flagcv_report, source):
    rows = select_rows(flagcv_report, {"passed", "failed"})
    parsed = parse_perf_data("flip", write_report(tmp_path, flagcv_report), source)
    [dtype] = parsed["data"].values()
    for status, expected_speedup in [("passed", 2.0), ("failed", None)]:
        row = next(row for row in rows if row["formal_status"] == status)
        record = next(record for record in dtype["details"].values()
                      if record.get("formal_status") == status)
        for key in ("formal_source", "formal_speedup", "native_status", "native_reason",
                    "base_data_source", "base_shape_key", "base_raw_speedup"):
            assert record[key] == row[key]
        assert record["speedup"] == expected_speedup
        assert record["speedup_source"] == (row["formal_source"] if expected_speedup is not None else None)


def test_scheduler_compacts_and_hydrates_flagcv(tmp_path, monkeypatch, flagcv_report):
    from flagos_optest import run_tests

    root = tmp_path / "target"
    (root / "benchmark").mkdir(parents=True)
    output = tmp_path / "summary"

    def run_command(*args, **kwargs):
        (root / "benchmark" / "benchmark_flip.json").write_text(json.dumps(flagcv_report))
        return 0

    monkeypatch.setattr(run_tests, "ROOT", root)
    monkeypatch.setattr(run_tests, "CFG", SimpleNamespace(output_dir=output, timeout=10))
    monkeypatch.setattr(run_tests, "get_env", lambda device: {})
    monkeypatch.setattr(run_tests, "run_cmd", run_command)
    compact = run_tests.run_benchmark_q(0, "flip")
    [dtype] = compact["data"].values()
    assert compact["status"] == "Passed"
    assert "details" not in dtype and dtype["shape_count"] == 1
    assert dtype["sample_count"] == 3 and dtype["speedup_count"] == 1
    assert dtype["formal_status_counts"] == {"passed": 1, "failed": 1, "missing": 1}
    assert dtype["formal_speedup_count"] == 1 and dtype["formal_speedup"] == dtype["speedup"] == 2.0
    assert dtype["device_chip_counts"] == {"BW1000": 3}
    assert dtype["normalization_counts"] == {
        "nvidia_reference": {"equivalent": 1, "raw_only": 0},
        "dual_profile": {"equivalent": 1, "raw_only": 0},
    }
    assert compact["details_mode"] == "external"
    (output / "summary.json").write_text(json.dumps({"result": {"flip": {"performance": compact}}}))
    tool = Path(run_tests.__file__).with_name("psum_text")
    rendered = subprocess.run([sys.executable, str(tool), str(output), "--single", "--format", "markdown"],
                              check=True, capture_output=True, text=True).stdout
    assert "formal: failed" in rendered and "external fallback" not in rendered
    assert "formal: missing" in rendered and "N/A" in rendered
    assert "failed=1, missing=1, passed=1" in rendered
    assert "NVIDIA reference cuda/fp32" in rendered and "dual profile cuda/fp32" in rendered
    assert hydrate_operator_details(output, "flip", {"performance": compact}) == []
    [dtype] = compact["data"].values()
    assert len(dtype["details"]) == 3
    [failed] = [record for record in dtype["details"].values()
                if record["formal_status"] == "failed"]
    assert failed["speedup"] is None and failed["formal_speedup"] is None
    assert failed["compared_speedup"] == 9.0
    assert failed["normalization"]["factor_source"] == "hardware_specs.json"
    assert failed["device_identity"] == {"chip": "BW1000"}


@pytest.mark.parametrize("scenario", ["missing", "failed", "passed"])
def test_scheduler_uses_only_cpp_event_for_flagcv(tmp_path, monkeypatch, scenario):
    from flagos_optest import run_tests

    env = {"FLAGCV_OPTEST": "1"}
    if scenario != "missing":
        env["FLAGCV_CPP_BENCHMARK"] = "/build path/flagcv_benchmark"
    monkeypatch.setattr(run_tests, "ROOT", tmp_path / "checkout")
    monkeypatch.setattr(run_tests, "CFG", SimpleNamespace(
        output_dir=tmp_path, timeout=10, base_data="/python-event.json"))
    monkeypatch.setattr(run_tests, "get_env", lambda device: env)

    def run_command(op, cmd, **kwargs):
        assert scenario != "missing"
        parts = shlex.split(cmd)
        assert parts[1:6] == [str(run_tests.ROOT / "tools" / "cpp_event_report.py"),
                              "--benchmark", env["FLAGCV_CPP_BENCHMARK"], "--op", op]
        assert not any(part.startswith("--base-data") for part in parts)
        rows = [{"case_id": "native", "latency": 0.01, "latency_base": 0.02,
                 "formal_status": "passed", "formal_speedup": 2.0, "formal_source": "origin",
                 "measurement_scope": "cpp_event"},
                {"case_id": "missing", "latency": 0.01, "formal_status": "missing",
                 "formal_speedup": None, "measurement_scope": "cpp_event"}]
        Path(parts[-1]).write_text(json.dumps(
            {op: {"result": "passed", "details": [{"dtype": "torch.float32", "result": rows}]}}))
        return int(scenario == "failed")

    monkeypatch.setattr(run_tests, "run_cmd", run_command)
    result = run_tests.run_benchmark_q(0, "add")
    if scenario == "passed":
        [dtype] = result["data"].values()
        assert dtype["formal_speedup"] == 2.0 and dtype["formal_speedup_count"] == 1
        assert result["data_file"] == "add/performance_result.json"
    else:
        assert result["status"] == "Error" and result["data"] == {}


def test_duplicate_id_across_dtype_groups_is_an_error(tmp_path):
    row = {"case_id": "shared", "shape_detail": [2, 3], "latency": 1.0}
    report = {"add": {"result": "passed", "details": [
        {"dtype": "torch.float32", "result": [row]},
        {"dtype": "torch.uint8", "result": [row]},
    ]}}
    parsed = parse_perf_data("add", write_report(tmp_path, report))
    assert parsed == {
        "status": "Error",
        "reason": "Duplicate performance case ID shared for add",
    }


def test_formal_summary_without_a_producer_checkout(tmp_path):
    rows = [
        {
            "case_id": "native",
            "formal_status": "passed",
            "formal_source": "origin",
            "formal_speedup": 2.0,
            "native_status": "passed",
            "device_identity": {"chip": "BW1000"},
            "normalization": {"basis": "nvidia_reference"},
        },
        {
            "case_id": "fallback",
            "formal_status": "failed",
            "formal_source": "origin",
            "native_status": "failed",
            "compared_speedup": 7.0,
            "device_identity": {"chip": "BW1000"},
            "normalization": {"basis": "dual_profile"},
        },
        {
            "case_id": "missing",
            "formal_status": "missing",
            "device_identity": {},
        },
    ]
    report = {"add": {"result": "passed", "details": [
        {"dtype": "torch.float32", "result": rows},
    ]}}
    parsed = parse_perf_data("add", write_report(tmp_path, report))
    [summary] = parsed["data"].values()
    assert summary["formal_speedup"] == summary["speedup"] == 2.0
    assert summary["formal_speedup_count"] == summary["speedup_count"] == 1
    assert summary["normalization_counts"] == {
        "nvidia_reference": {"equivalent": 0, "raw_only": 1},
        "dual_profile": {"equivalent": 1, "raw_only": 0},
    }
    assert summary["device_chip_counts"] == {"BW1000": 2, "unverified": 1}
    fallback = summary["details"]["fallback"]
    assert fallback["formal_status"] == "failed" and fallback["formal_speedup"] is None
    assert fallback["speedup"] is None and fallback["compared_speedup"] == 7.0
    assert summary["details"]["missing"]["speedup"] is None


@pytest.mark.parametrize("include_pass", [True, False])
def test_formal_result_ignores_obsolete_display_fields(tmp_path, include_pass):
    rows = [
        {
            "case_id": "fallback",
            "formal_status": "failed",
            "formal_source": "origin",
            "formal_speedup": 99.0,
            "display_speedup": 7.0,
            "speedup_source": "nv_baseline",
            "compared_speedup": 9.0,
            "base_raw_speedup": 3.0,
            "normalized_kernel_speedup": 100.0,
        },
        {
            "case_id": "no-display",
            "formal_status": "missing",
            "formal_source": "nv_baseline",
            "formal_speedup": None,
            "display_speedup": None,
            "speedup_source": None,
            "compared_speedup": 11.0,
        },
    ]
    if include_pass:
        rows.append({
            "case_id": "native",
            "formal_status": "passed",
            "formal_source": "origin",
            "formal_speedup": 2.0,
            "display_speedup": 2.0,
            "speedup_source": "origin",
        })
    report = {"add": {"result": "passed", "details": [
        {"dtype": "torch.float32", "result": rows},
    ]}}
    parsed = parse_perf_data("add", write_report(tmp_path, report), "nv_baseline")
    [summary] = parsed["data"].values()
    assert summary["speedup"] == summary["formal_speedup"] == (2.0 if include_pass else None)
    assert summary["speedup_count"] == summary["formal_speedup_count"] == int(include_pass)
    for row in rows:
        record = summary["details"][row["case_id"]]
        for key in ("formal_status", "formal_source", "compared_speedup", "base_raw_speedup"):
            assert record.get(key) == row.get(key)
        assert record["formal_speedup"] == (2.0 if row["case_id"] == "native" else None)
        assert record["speedup"] == record["formal_speedup"]
        assert "display_speedup" not in record
        assert record.get("normalized_kernel_speedup") == row.get("normalized_kernel_speedup")


@pytest.mark.parametrize("case_id", ["", " ", 123])
def test_invalid_case_id_is_an_error(tmp_path, case_id):
    report = {"add": {"result": "passed", "details": [{
        "dtype": "torch.float32", "result": [{"case_id": case_id, "shape_detail": [2, 3]}],
    }]}}
    parsed = parse_perf_data("add", write_report(tmp_path, report))
    assert parsed == {"status": "Error", "reason": "Invalid performance case ID for add"}


@pytest.mark.parametrize("legacy_first", [True, False])
def test_case_id_cannot_collide_with_legacy_shape(tmp_path, legacy_first):
    legacy = {"shape_detail": [2, 3], "latency": 1.0}
    modern = {"case_id": "[2,3]", "shape_detail": [3, 4], "latency": 2.0}
    rows = [legacy, modern] if legacy_first else [modern, legacy]
    report = {"add": {"result": "passed", "details": [{
        "dtype": "torch.float32", "result": rows,
    }]}}
    parsed = parse_perf_data("add", write_report(tmp_path, report))
    assert parsed == {"status": "Error", "reason": "Case ID and shape key collide: [2,3] for add"}


def test_legacy_shape_report(tmp_path):
    report = {"flip": {"result": "passed", "details": [{"dtype": "torch.uint8", "result": [
        {"shape_detail": [1, 2], "latency": 1.0, "latency_base": 2.0,
         "speedup": 2.0, "compared_speedup": 3.0},
        {"shape_detail": [2, 3], "latency": 2.0, "latency_base": 1.0, "speedup": 0.5},
    ]}]}}
    report_file = write_report(tmp_path, report)
    for source, expected in [("origin", 1.25), ("nv_baseline", 1.75)]:
        [dtype] = parse_perf_data("flip", report_file, source)["data"].values()
        assert dtype["speedup"] == expected
        assert dtype["speedup_count"] == 2
        assert set(dtype["details"]) == {"[1,2]", "[2,3]"}
