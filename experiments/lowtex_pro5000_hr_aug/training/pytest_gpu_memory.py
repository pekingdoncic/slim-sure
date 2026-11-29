"""Return a retryable exit status only if all GPU test failures were memory-related."""
import pytest

from .memory_recovery import MEMORY_EXIT
from .runtime import is_memory_failure


def pytest_configure(config):
    config.slim_gpu_memory_failures = []


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.failed:
        memory_failure = call.excinfo is not None and is_memory_failure(call.excinfo.value)
        item.config.slim_gpu_memory_failures.append(memory_failure)


def pytest_sessionfinish(session, exitstatus):
    failures = session.config.slim_gpu_memory_failures
    if exitstatus == pytest.ExitCode.TESTS_FAILED and len(failures) == session.testsfailed and all(failures) and failures:
        session.exitstatus = MEMORY_EXIT
