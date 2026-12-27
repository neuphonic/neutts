import pytest

from neutts import _telemetry


@pytest.fixture(autouse=True, scope="session")
def no_usage_report(tmp_path_factory):
    """No test writes to the real cache folder or sends a usage report: the tests of the report set their own."""
    where = tmp_path_factory.mktemp("telemetry")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_telemetry, "_url_override", "")  # no address: the report doesn't start
        mp.setattr(_telemetry, "folder", lambda: where)
        yield
