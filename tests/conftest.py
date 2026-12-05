"""Explicit hardware requirements for the GPU release gate."""

import re

import pytest

# Tests that need Apple hardware (MPS, Metal shaders) can never run on the CUDA machine of the gate: they are skipped
# there by design and do not count. Any other skip, for example a CUDA, Triton or bfloat16 test that did not run,
# still fails the gate.
APPLE_ONLY_SKIP = re.compile(r"\b(MPS|Metal)\b", re.IGNORECASE)


def pytest_addoption(parser):
    parser.addoption(
        "--require-gpu", action="store_true", default=False,
        help="Require Ampere+ CUDA and Triton, and fail if any tests are skipped (Apple MPS/Metal tests excepted).",
    )


def pytest_configure(config):
    if not config.getoption("--require-gpu"):
        return
    import torch

    from adabmDCA.cuda_kernels.sampling_triton import is_triton_available

    if not torch.cuda.is_available() or not is_triton_available():
        raise pytest.UsageError("--require-gpu requires usable CUDA and Triton.")
    if torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported():
        raise pytest.UsageError("--require-gpu requires an Ampere-or-newer GPU with bfloat16 support.")
    config.pluginmanager.register(_NoSkippedTests(), "gpu-no-skips")


class _NoSkippedTests:
    """Track reports directly so the gate also works without a terminal reporter."""

    def __init__(self):
        self.skipped = False
        self.reasons: dict[str, int] = {}

    def _record(self, report):
        if not report.skipped:
            return
        # A skip report carries (file, line, "Skipped: reason"); a report without one counts as a plain skip.
        longrepr = getattr(report, "longrepr", None)
        reason = str(longrepr[2]) if isinstance(longrepr, tuple) and len(longrepr) > 2 else str(longrepr or "")
        if APPLE_ONLY_SKIP.search(reason):
            return
        self.skipped = True
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def pytest_collectreport(self, report):
        self._record(report)

    def pytest_runtest_logreport(self, report):
        self._record(report)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        if not self.skipped:
            return
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_sep("=", "GPU release gate failed: tests were skipped")
            for reason, count in sorted(self.reasons.items(), key=lambda item: -item[1]):
                reporter.write_line(f"  {count} skipped: {reason}")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
