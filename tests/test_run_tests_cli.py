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

import argparse
import io
import os
import shlex
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from flagos_optest import run_tests


class ProjectDirectoryTest(unittest.TestCase):
    def run_until_operator_selection(self, argv, start_directory):
        original_directory = Path.cwd()
        original_root = run_tests.ROOT
        try:
            os.chdir(start_directory)
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(run_tests, "probe_env"),
                mock.patch.object(run_tests, "get_ops_to_test", return_value=[]),
            ):
                with mock.patch.object(run_tests.signal, "signal"):
                    with self.assertRaisesRegex(SystemExit, "1"):
                        run_tests.main()
            return (
                run_tests.ROOT,
                Path.cwd(),
                run_tests.CFG.base_data,
                run_tests.CFG.timeout,
            )
        finally:
            os.chdir(original_directory)
            run_tests.ROOT = original_root

    def test_defaults_to_current_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root, working_directory, _, timeout = self.run_until_operator_selection(
                ["flagos-optest"], directory
            )

        self.assertEqual(root, Path(directory).resolve())
        self.assertEqual(working_directory, Path(directory).resolve())
        self.assertEqual(timeout, run_tests.DEFAULT_COMMAND_TIMEOUT_SECONDS)

    def test_uses_explicit_directory_for_execution_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as parent:
            parent_path = Path(parent)
            caller = parent_path / "caller"
            target = parent_path / "target"
            caller.mkdir()
            target.mkdir()

            root, working_directory, base_data, timeout = (
                self.run_until_operator_selection(
                    [
                        "flagos-optest",
                        "../target",
                        "--base-data",
                        "baseline.json",
                        "--timeout",
                        "3600",
                    ],
                    caller,
                )
            )

        self.assertEqual(root, target.resolve())
        self.assertEqual(working_directory, target.resolve())
        self.assertEqual(base_data, str(target.resolve() / "baseline.json"))
        self.assertEqual(timeout, 3600)

    def test_timeout_requires_a_positive_integer(self):
        for value in ("invalid", "0", "-1"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    run_tests.positive_int(value)

    def test_reads_relative_operator_list_from_selected_directory(self):
        original_directory = Path.cwd()
        original_root = run_tests.ROOT
        try:
            with tempfile.TemporaryDirectory() as parent:
                parent_path = Path(parent)
                caller = parent_path / "caller"
                target = parent_path / "target"
                caller.mkdir()
                (target / "conf").mkdir(parents=True)
                (target / "conf" / "operators.yaml").write_text(
                    "ops: []\n", encoding="utf-8"
                )
                (target / "ops.txt").write_text("add\nmul\n", encoding="utf-8")
                (target / "excluded.txt").write_text("mul\n", encoding="utf-8")
                os.chdir(caller)

                output = io.StringIO()
                with (
                    mock.patch.object(
                        sys,
                        "argv",
                        [
                            "flagos-optest",
                            "../target",
                            "--op-list-file",
                            "ops.txt",
                            "--exclude-op-list-file",
                            "excluded.txt",
                            "--timeout",
                            "600",
                        ],
                    ),
                    mock.patch.object(run_tests.signal, "signal"),
                    mock.patch.object(run_tests, "probe_env"),
                    mock.patch.object(run_tests, "check_shared_memory"),
                    mock.patch.object(
                        run_tests, "collect_marks", side_effect=RuntimeError("stop")
                    ) as collect_marks,
                    redirect_stdout(output),
                ):
                    with self.assertRaisesRegex(RuntimeError, "stop"):
                        run_tests.main()

                collect_marks.assert_called_once_with(["add"])
                self.assertIn("Operator selection ...", output.getvalue())
                self.assertIn(
                    "Included ... 2 (--op-list-file: ops.txt)", output.getvalue()
                )
                self.assertIn(
                    "Exclusions ... 1 (--exclude-op-list-file: excluded.txt)",
                    output.getvalue(),
                )
                self.assertIn("Matched exclusions ... 1", output.getvalue())
                self.assertIn("Selected ... 1", output.getvalue())
                self.assertIn(
                    "Operator exclusions ... excluded.txt (1 entry):",
                    output.getvalue(),
                )
                self.assertIn("[INFO]   mul", output.getvalue())
                self.assertIn("Testing 1 operators", output.getvalue())
                self.assertIn("Command timeout ... 600 seconds", output.getvalue())
        finally:
            os.chdir(original_directory)
            run_tests.ROOT = original_root

    def test_creates_relative_output_in_selected_directory(self):
        original_directory = Path.cwd()
        original_root = run_tests.ROOT
        try:
            with tempfile.TemporaryDirectory() as parent:
                target = Path(parent) / "target"
                target.mkdir()
                with (
                    mock.patch.object(
                        sys,
                        "argv",
                        [
                            "flagos-optest",
                            str(target),
                            "--ops",
                            "add",
                            "--output-dir",
                            "results",
                        ],
                    ),
                    mock.patch.object(run_tests.signal, "signal"),
                    mock.patch.object(run_tests, "probe_env"),
                    mock.patch.object(
                        run_tests, "get_ops_to_test", return_value=["add"]
                    ),
                    mock.patch.object(run_tests, "check_shared_memory"),
                    mock.patch.object(
                        run_tests, "collect_marks", return_value=({"add"}, {"add"})
                    ),
                    mock.patch.object(
                        run_tests, "Process", return_value=mock.MagicMock()
                    ),
                    mock.patch.object(
                        run_tests, "LiveDisplay", return_value=mock.MagicMock()
                    ),
                    mock.patch.object(run_tests, "display_loop"),
                    mock.patch.object(run_tests, "WORKER_PROCESSES", []),
                    mock.patch.object(run_tests, "ENV_INFO", {}),
                ):
                    run_tests.main()

                self.assertTrue((target / "results" / "summary.json").is_file())
        finally:
            os.chdir(original_directory)
            run_tests.ROOT = original_root

    def test_rejects_missing_or_non_directory_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            regular_file = Path(directory) / "file"
            regular_file.touch()

            with self.assertRaises(argparse.ArgumentTypeError):
                run_tests.project_directory(Path(directory) / "missing")
            with self.assertRaises(argparse.ArgumentTypeError):
                run_tests.project_directory(regular_file)

    def test_shared_memory_failure_stops_before_mark_collection(self):
        original_directory = Path.cwd()
        original_root = run_tests.ROOT
        try:
            with tempfile.TemporaryDirectory() as target:
                ops = ",".join(f"op_{index}" for index in range(16))
                gpus = ",".join(str(index) for index in range(16))
                failure = run_tests.InfrastructureError("insufficient /dev/shm")
                with (
                    mock.patch.object(
                        sys,
                        "argv",
                        ["flagos-optest", target, "--ops", ops, "--gpus", gpus],
                    ),
                    mock.patch.object(run_tests.signal, "signal"),
                    mock.patch.object(run_tests, "probe_env"),
                    mock.patch.object(
                        run_tests, "check_shared_memory", side_effect=failure
                    ) as check_shared_memory,
                    mock.patch.object(run_tests, "collect_marks") as collect_marks,
                    redirect_stdout(io.StringIO()),
                ):
                    with self.assertRaises(SystemExit) as raised:
                        run_tests.main()

                self.assertEqual(
                    raised.exception.code, run_tests.INFRASTRUCTURE_EXIT_CODE
                )
                check_shared_memory.assert_called_once_with(16)
                collect_marks.assert_not_called()
        finally:
            os.chdir(original_directory)
            run_tests.ROOT = original_root

    def test_test_processes_run_from_selected_project_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = types.SimpleNamespace(
                all_op_ids={"add"},
                base_data=None,
                dump_output=False,
                output_dir=root / "results",
                quick=False,
                skip_cpu_tests=[],
                timeout=45,
            )
            with (
                mock.patch.object(run_tests, "ROOT", root),
                mock.patch.object(run_tests, "CFG", config),
                mock.patch.object(run_tests, "get_env", return_value={}),
            ):
                with mock.patch.object(run_tests, "run_cmd", return_value=1) as runner:
                    run_tests.run_accuracy_q(0, "add")
                    accuracy_call = runner.call_args
                    accuracy_command = shlex.split(accuracy_call.args[1])
                    self.assertEqual(accuracy_call.kwargs["cwd"], root)
                    self.assertEqual(accuracy_call.kwargs["timeout"], 45)
                    self.assertIn(str(root / "tests"), accuracy_command)
                    self.assertIn(
                        str(root / "tests" / "accuracy_add.json"),
                        accuracy_command,
                    )

                    runner.reset_mock()
                    run_tests.run_benchmark_q(0, "add")
                    benchmark_call = runner.call_args
                    benchmark_command = shlex.split(benchmark_call.args[1])
                    self.assertEqual(benchmark_call.kwargs["cwd"], root)
                    self.assertEqual(benchmark_call.kwargs["timeout"], 45)
                    self.assertIn(str(root / "benchmark"), benchmark_command)
                    self.assertIn(
                        str(root / "benchmark" / "benchmark_add.json"),
                        benchmark_command,
                    )


class SharedMemoryPreflightTest(unittest.TestCase):
    def setUp(self):
        self.shm_path = mock.Mock()
        self.shm_path.is_dir.return_value = True

    def test_allows_three_workers_with_default_docker_capacity(self):
        usage = types.SimpleNamespace(
            total=64 * 1024 * 1024,
            used=0,
            free=64 * 1024 * 1024,
        )
        output = io.StringIO()
        with (
            mock.patch.object(run_tests, "SHM_PATH", self.shm_path),
            mock.patch.object(run_tests.shutil, "disk_usage", return_value=usage),
            redirect_stdout(output),
        ):
            run_tests.check_shared_memory(3)

        self.assertIn("workers=3, required=48 MiB", output.getvalue())

    def test_rejects_default_docker_capacity_for_sixteen_workers(self):
        usage = types.SimpleNamespace(
            total=64 * 1024 * 1024,
            used=0,
            free=64 * 1024 * 1024,
        )
        with (
            mock.patch.object(run_tests, "SHM_PATH", self.shm_path),
            mock.patch.object(run_tests.shutil, "disk_usage", return_value=usage),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(run_tests.InfrastructureError) as raised:
                run_tests.check_shared_memory(16)

        message = str(raised.exception)
        self.assertIn("minimum required=256 MiB", message)
        self.assertIn("at least 512 MiB is recommended", message)
        self.assertIn("--shm-size", message)

    def test_rejects_low_available_capacity(self):
        usage = types.SimpleNamespace(
            total=1024 * 1024 * 1024,
            used=1000 * 1024 * 1024,
            free=24 * 1024 * 1024,
        )
        with (
            mock.patch.object(run_tests, "SHM_PATH", self.shm_path),
            mock.patch.object(run_tests.shutil, "disk_usage", return_value=usage),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(run_tests.InfrastructureError) as raised:
                run_tests.check_shared_memory(2)

        self.assertIn("available=24 MiB", str(raised.exception))
        self.assertIn("required=32 MiB", str(raised.exception))

    def test_rejects_missing_shared_memory_mount(self):
        self.shm_path.is_dir.return_value = False
        with mock.patch.object(run_tests, "SHM_PATH", self.shm_path):
            with self.assertRaisesRegex(
                run_tests.InfrastructureError, "POSIX shared memory is required"
            ):
                run_tests.check_shared_memory(1)

    def test_rejects_zero_workers(self):
        with self.assertRaisesRegex(
            run_tests.InfrastructureError, "at least one test worker"
        ):
            run_tests.check_shared_memory(0)


class ProbeGemsImportTest(unittest.TestCase):
    def test_missing_library_continues_to_next_candidate(self):
        def import_module(name):
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)

        with (
            mock.patch.dict(run_tests.os.environ, {"FLAGCV_OPTEST": "1"}),
            mock.patch.object(
                run_tests.importlib, "import_module", side_effect=import_module
            ) as importer,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                run_tests._probe_gems()

        self.assertEqual(
            [call.args[0] for call in importer.call_args_list],
            [name for name, _ in run_tests._KNOWN_LIBS],
        )

    def test_internal_import_error_prints_traceback_and_exits(self):
        failure = ModuleNotFoundError("No module named 'torch'", name="torch")

        with (
            mock.patch.object(
                run_tests.importlib, "import_module", side_effect=failure
            ) as importer,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as stderr,
        ):
            with self.assertRaises(SystemExit) as raised:
                run_tests._probe_gems()

        self.assertEqual(raised.exception.code, 1)
        self.assertEqual(importer.call_count, 1)
        self.assertIn("Traceback (most recent call last)", stderr.getvalue())
        self.assertIn("No module named 'torch'", stderr.getvalue())


class AcceleratorMetadataTest(unittest.TestCase):
    def test_probe_accelerator_records_gpu_check_schema_in_env(self):
        expected = {
            "vendor": "nvidia",
            "device": "H800",
            "driver": "610.57.04",
            "runtime": "cuda",
            "runtime_version": "13.3.0",
        }
        output = io.StringIO()
        with (
            mock.patch.object(
                run_tests, "probe_accelerator_metadata", return_value=expected
            ),
            mock.patch.object(run_tests, "ENV_INFO", {}) as env,
            redirect_stdout(output),
        ):
            run_tests._probe_accelerator()

        self.assertEqual(env, expected)
        self.assertNotIn("sdk", env)
        self.assertEqual(
            output.getvalue().splitlines(),
            [
                "[INFO] Accelerator ... nvidia / H800",
                "[INFO] Driver ... 610.57.04",
                "[INFO] Runtime ... cuda 13.3.0",
            ],
        )


if __name__ == "__main__":
    unittest.main()
