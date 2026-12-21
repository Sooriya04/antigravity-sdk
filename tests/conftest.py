import pytest


@pytest.fixture(autouse=True)
def _default_test_no_auth(monkeypatch):
    """Disable bridge auth in existing unit tests unless a test explicitly tests auth."""
    monkeypatch.setenv("AGY_BRIDGE_NO_AUTH", "1")
