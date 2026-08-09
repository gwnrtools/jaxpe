import jax
import pytest

# Correctness tests run in float64; the float32 fast path is exercised separately.
jax.config.update("jax_enable_x64", True)


def pytest_addoption(parser):
    parser.addoption(
        "--run-cli",
        action="store_true",
        default=False,
        help="run heavy CLI integration tests",
    )
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="run slow multi-replicate robustness tests",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "cli: mark test as heavy CLI integration test")
    config.addinivalue_line(
        "markers", "slow: mark test as a slow multi-replicate robustness test"
    )


def pytest_collection_modifyitems(config, items):
    skip_cli = pytest.mark.skip(reason="need --run-cli option to run")
    skip_slow = pytest.mark.skip(reason="need --run-slow option to run")
    for item in items:
        if "cli" in item.keywords and not config.getoption("--run-cli"):
            item.add_marker(skip_cli)
        if "slow" in item.keywords and not config.getoption("--run-slow"):
            item.add_marker(skip_slow)
