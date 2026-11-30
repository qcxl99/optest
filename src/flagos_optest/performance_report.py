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

"""Pure benchmark report parsing, shared by the scheduler and host tests."""

import json
import math
from collections import Counter
from statistics import fmean

if __package__:
    from .consts import DTYPE_MAP
else:
    from consts import DTYPE_MAP  # type: ignore[no-redef]


def _ratio(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def _case_record(result, *, speedup_source):
    """Keep a publisher's formal comparison; source preference is for legacy rows."""
    measured = _ratio(result.get("speedup"))
    compared = _ratio(result.get("compared_speedup"))
    if "formal_status" in result:
        formal = _ratio(result.get("formal_speedup")) if result["formal_status"] == "passed" else None
        if "display_speedup" in result:
            speedup = _ratio(result["display_speedup"])
            used = result.get("speedup_source")
        else:
            # Older formal reports omitted the publisher's display selection.
            speedup, used = formal, result.get("formal_source")
            if speedup is None and compared is not None:
                speedup, used = compared, "nv_baseline"
    elif compared is not None and (speedup_source == "nv_baseline" or measured is None):
        speedup, used = compared, "nv_baseline"
    else:
        speedup, used = measured, "origin"
    record = {
        "base": result.get("latency_base"),
        "gems": result.get("latency"),
        "speedup": speedup,
        "speedup_source": used if speedup is not None else None,
    }
    if compared is not None or "native_status" in result:
        record["native_speedup"] = measured
    for field in (
        "compared_speedup",
        "base_raw_speedup",
        "base_data_source",
        "base_shape_key",
        "base_latency_ms",
        "base_scaling_factor",
        "base_miss_reason",
    ):
        if result.get(field) is not None:
            record[field] = result[field]
    for field in (
        "case_id", "legacy_case_id", "config", "params",
        "formal_status", "formal_source", "native_status", "native_reason",
        "baseline_source", "baseline_version", "native_comparator", "speedup_fallback_reason",
        "reference_target", "reference_gap", "timing_protocol", "candidate_source",
        "measurement_scope", "kernel_dispatch", "device_identity", "normalization",
    ):
        if field in result:
            record[field] = result[field]
    if "case_id" in record and "shape_detail" in result:
        record["shape_detail"] = result["shape_detail"]
    if "formal_status" in result:
        record["formal_speedup"] = formal
        record["display_speedup"] = speedup
    return record


def _summarize(details, rows):
    ratios = [row["speedup"] for row in rows if row["speedup"] is not None]
    summary = {
        "result": "OK" if rows else "Unknown",
        "details": details,
        "sample_count": len(rows),
        "speedup_count": len(ratios),
        "speedup": fmean(ratios) if ratios else None,
    }
    formal_rows = [row for row in rows if "formal_status" in row]
    if formal_rows:
        formal = [row["formal_speedup"] for row in formal_rows if row["formal_speedup"] is not None]
        mean = fmean(formal) if formal else None
        summary.update(
            speedup=mean,
            speedup_count=len(formal),
            formal_speedup=mean,
            formal_speedup_count=len(formal),
            formal_status_counts=dict(Counter(row["formal_status"] for row in formal_rows)),
            native_status_counts=dict(Counter(row["native_status"] for row in formal_rows
                                              if "native_status" in row)),
            display_speedup=fmean(ratios) if ratios else None,
            external_fallback_count=sum(row["formal_speedup"] is None and
                                        row["speedup_source"] == "nv_baseline" for row in formal_rows),
        )
    normalization_rows = [row for row in rows if isinstance(row.get("normalization"), dict)]
    if normalization_rows:
        summary["normalization_counts"] = {
            basis: {"equivalent": sum(row.get("compared_speedup") is not None for row in group),
                    "raw_only": sum(row.get("compared_speedup") is None for row in group)}
            for basis in ("nvidia_reference", "dual_profile")
            if (group := [row for row in normalization_rows if row["normalization"].get("basis") == basis])
        }
    identities = [row["device_identity"] for row in rows if isinstance(row.get("device_identity"), dict)]
    if identities:
        summary["device_chip_counts"] = dict(Counter(identity.get("chip") or "unverified"
                                                    for identity in identities))
    return summary


def parse_perf_data(op, result_file, speedup_source="origin"):
    raw_data = {}
    try:
        with result_file.open("r") as f:
            raw_data = json.load(f)
    except (json.JSONDecodeError, ValueError):
        return {
            "status": "Error",
            "reason": f"Invalid JSON in {result_file}",
        }

    data = raw_data.get(op, {})
    if not data:
        return {"status": "NotFound"}

    result = data.get("result", "NotFound")
    if result in ["failed", "skipped"]:
        return {
            "status": result.title(),
            "reason": data.get("reason", "Unknown"),
            "test_case": data.get("test_case", "Unknown"),
        }

    by_dtype = {}
    case_ids = set()
    native_baseline_skip_reasons: list[str] = []
    for item in data.get("details", []):
        dtype = DTYPE_MAP.get(item["dtype"], item["dtype"])
        skip_reason = item.get("native_baseline_skip_reason")
        if skip_reason and skip_reason not in native_baseline_skip_reasons:
            native_baseline_skip_reasons.append(skip_reason)
        details, rows = by_dtype.setdefault(dtype, ({}, []))
        for res in item.get("result", []):
            shape = str(res.get("shape_detail", "Unknown")).replace(" ", "")
            case_id = res.get("case_id")
            if case_id is not None:
                if not isinstance(case_id, str) or not case_id.strip():
                    return {"status": "Error", "reason": f"Invalid performance case ID for {op}"}
                if case_id in case_ids:
                    return {"status": "Error", "reason": f"Duplicate performance case ID {case_id} for {op}"}
                case_ids.add(case_id)
            key = shape if case_id is None else case_id
            if key in details and (case_id is not None or "case_id" in details[key]):
                return {"status": "Error", "reason": f"Case ID and shape key collide: {key} for {op}"}
            record = _case_record(res, speedup_source=speedup_source)
            details[key] = record
            rows.append(record)

    parsed_result = {
        "status": result.title(),
        "data": {dtype: _summarize(details, rows) for dtype, (details, rows) in by_dtype.items()},
        "test_case": data.get("test_case", "Unknown"),
    }
    if native_baseline_skip_reasons:
        parsed_result["native_baseline_skip_reason"] = "; ".join(
            native_baseline_skip_reasons
        )
    return parsed_result
