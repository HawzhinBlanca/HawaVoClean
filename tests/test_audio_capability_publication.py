import time
from typing import Any

import pytest

import hawavoclean.auto_clean as engine
from hawavoclean.website_worker import Worker


def test_runtime_metadata_is_projected_to_publisher_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        engine,
        "runtime_capabilities",
        lambda: {
            "policy": "speech-preserve-v1",
            "cloud_ai": False,
            "auto": {"available": True, "reason": "Ready", "maturity": "experimental"},
            "reconstruction": {
                "available": False,
                "reason": "Unavailable",
                "maturity": "experimental",
            },
        },
    )
    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(worker, "auto_rpc", lambda name, payload: calls.append((name, payload)))
    worker.publish_capabilities()
    snapshot = calls[0][1]["snapshot"]
    assert set(snapshot) == {"version", "auto", "reconstruction", "cloud_ai"}
    assert snapshot["auto"] == {"available": True, "reason": "Ready"}
    assert snapshot["cloud_ai"] is False
    worker.client.close()


def test_long_render_refreshes_cached_capabilities_without_reprobing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = Worker("https://prototype.supabase.co", "test-only", "test-worker")
    worker._capability_snapshot = {"version": 1, "cloud_ai": False}
    worker._capability_published_at = 10
    monkeypatch.setattr(time, "monotonic", lambda: 41)
    calls: list[tuple[str, dict[str, Any]]] = []

    def rpc(name: str, payload: dict[str, Any]) -> bool:
        calls.append((name, payload))
        return True

    monkeypatch.setattr(worker, "auto_rpc", rpc)
    assert worker.active({"request_version": 2, "id": "job", "attempt": "attempt"})
    assert [call[0] for call in calls] == ["publish_capabilities", "heartbeat"]
    assert worker._capability_published_at == 41
    worker.client.close()
