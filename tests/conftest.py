import pytest


@pytest.fixture(autouse=True)
def _default_test_no_auth(monkeypatch):
    """Disable bridge auth and reset models cache in unit tests unless overridden."""
    from antigravity_sdk.bridge import routes

    routes._models_cache_ts = 0.0
    routes._models_cache_list = []
    monkeypatch.setenv("AGY_BRIDGE_NO_AUTH", "1")
