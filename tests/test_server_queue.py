"""Tests for the multi-user queue, auth, cancellation, and chat completions shim."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

from lethe.server import (
    ResponseState,
    _decrement_key_usage,
    _enqueue,
    _key_usage,
    _pending_items,
    _responses,
    _task_queue,
    app,
)

_TEST_KEYS = frozenset({"test-key-1", "test-key-2", "test-key-3"})


@pytest.fixture(autouse=True)
def _clean_state():
    """Reset global state between tests."""
    _responses.clear()
    _key_usage.clear()
    while not _task_queue.empty():
        try:
            _task_queue.get_nowait()
        except asyncio.QueueEmpty:
            break
    _pending_items.clear()
    yield
    _responses.clear()
    _key_usage.clear()
    while not _task_queue.empty():
        try:
            _task_queue.get_nowait()
        except asyncio.QueueEmpty:
            break
    _pending_items.clear()


# ── Authentication Tests ─────────────────────────────────────────────────


class _FakeRequest:
    def __init__(self, auth_header: str = ""):
        self.headers = {}
        if auth_header:
            self.headers["authorization"] = auth_header


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_auth_valid_key():
    from lethe.server import _authenticate

    req = _FakeRequest("Bearer test-key-1")
    assert _authenticate(req) == "test-key-1"


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_auth_invalid_key():
    from lethe.server import _authenticate

    req = _FakeRequest("Bearer invalid-key")
    assert _authenticate(req) is None


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_auth_missing_header():
    from lethe.server import _authenticate

    req = _FakeRequest("")
    assert _authenticate(req) is None


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_auth_malformed_header():
    from lethe.server import _authenticate

    req = _FakeRequest("Basic dXNlcjpwYXNz")
    assert _authenticate(req) is None


# ── Enqueue Tests ────────────────────────────────────────────────────────


def test_enqueue_success():
    state = ResponseState(id="resp_test1", api_key="test-key-1")
    _responses["resp_test1"] = state
    err = _enqueue(state, "test goal", "", "session-1", "test-key-1")
    assert err is None
    assert _key_usage["test-key-1"] == 1
    assert len(_pending_items) == 1


def test_enqueue_per_key_limit():
    _key_usage["test-key-1"] = 3
    state = ResponseState(id="resp_limit", api_key="test-key-1")
    _responses["resp_limit"] = state
    err = _enqueue(state, "goal", "", "s", "test-key-1")
    assert err is not None
    assert err.status_code == 429
    assert "resp_limit" not in _responses


def test_enqueue_queue_full():
    with patch.object(_task_queue, "put_nowait", side_effect=asyncio.QueueFull):
        state = ResponseState(id="resp_full", api_key="test-key-1")
        _responses["resp_full"] = state
        err = _enqueue(state, "goal", "", "s", "test-key-1")
    assert err is not None
    assert err.status_code == 429
    assert "resp_full" not in _responses


def test_decrement_key_usage():
    _key_usage["test-key-1"] = 2
    _decrement_key_usage("test-key-1")
    assert _key_usage["test-key-1"] == 1
    _decrement_key_usage("test-key-1")
    assert _key_usage["test-key-1"] == 0
    _decrement_key_usage("test-key-1")
    assert _key_usage["test-key-1"] == 0


# ── ResponseState Lifecycle Tests ────────────────────────────────────────


def test_response_state_initial_status():
    state = ResponseState(id="test")
    assert state.status == "queued"
    assert not state.new_event.is_set()


def test_response_state_mark_completed():
    state = ResponseState(id="test")
    state.mark_completed("answer")
    assert state.status == "completed"
    assert state.completed_at is not None
    types = [e["type"] for e in state.events]
    assert "response.output_text.done" in types
    assert "response.completed" in types


def test_response_state_mark_failed():
    state = ResponseState(id="test")
    state.mark_failed("error msg", "test_error")
    assert state.status == "failed"
    assert state.completed_at is not None
    failed_evt = [e for e in state.events if e["type"] == "response.failed"][0]
    assert failed_evt["response"]["error"]["message"] == "error msg"
    assert failed_evt["response"]["error"]["type"] == "test_error"


def test_response_state_sequence_numbers():
    state = ResponseState(id="test")
    state.append_event({"type": "a"})
    state.append_event({"type": "b"})
    state.append_event({"type": "c"})
    assert [e["sequence_number"] for e in state.events] == [0, 1, 2]


# ── HTTP Endpoint Tests (using TestClient) ───────────────────────────────


@pytest.fixture
def client():
    with patch("lethe.server._VALID_KEYS", _TEST_KEYS):
        yield TestClient(app, raise_server_exceptions=False)


def test_health_no_auth(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_models_requires_auth(client):
    resp = client.get("/v1/models")
    assert resp.status_code == 401


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_models_with_auth(client):
    resp = client.get("/v1/models", headers={"Authorization": "Bearer test-key-1"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["data"][0]["id"] == "lethe"


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_create_response_no_auth(client):
    resp = client.post(
        "/v1/responses",
        json={"input": [{"role": "user", "content": "hello"}]},
    )
    assert resp.status_code == 401


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_create_response_invalid_body(client):
    resp = client.post(
        "/v1/responses",
        content="not json",
        headers={
            "Authorization": "Bearer test-key-1",
            "Content-Type": "application/json",
        },
    )
    assert resp.status_code == 400


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_create_response_empty_input(client):
    resp = client.post(
        "/v1/responses",
        json={"input": []},
        headers={"Authorization": "Bearer test-key-1"},
    )
    assert resp.status_code == 400
    assert "No user input" in resp.json()["error"]["message"]


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_queue_endpoint_empty(client):
    resp = client.get("/v1/queue", headers={"Authorization": "Bearer test-key-1"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["queue"] == []
    assert data["total"] == 0


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_cancel_not_found(client):
    resp = client.post(
        "/v1/responses/nonexistent/cancel",
        headers={"Authorization": "Bearer test-key-1"},
    )
    assert resp.status_code == 404


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_cancel_queued_response(client):
    state = ResponseState(id="resp_cancel", api_key="test-key-1")
    state.status = "queued"
    _responses["resp_cancel"] = state
    _key_usage["test-key-1"] = 1

    from lethe.server import _QueueItem

    item = _QueueItem(
        state=state,
        goal="g",
        system_instructions="",
        session_id="s",
        api_key="test-key-1",
    )
    _pending_items.append(item)

    resp = client.post(
        "/v1/responses/resp_cancel/cancel",
        headers={"Authorization": "Bearer test-key-1"},
    )
    assert resp.status_code == 200
    assert state.status == "failed"
    assert state.new_event.is_set()
    assert len(_pending_items) == 0


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_responses_empty_input(client):
    resp = client.post(
        "/v1/responses",
        json={"input": ""},
        headers={"Authorization": "Bearer test-key-1"},
    )
    assert resp.status_code == 400
    assert "No user input" in resp.json()["error"]["message"]


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_responses_no_user_input(client):
    resp = client.post(
        "/v1/responses",
        json={"input": [{"role": "system", "content": "be helpful"}]},
        headers={"Authorization": "Bearer test-key-1"},
    )
    assert resp.status_code == 400
    assert "No user input" in resp.json()["error"]["message"]


@patch("lethe.server._VALID_KEYS", _TEST_KEYS)
def test_reset_requires_session_id(client):
    resp = client.post(
        "/v1/reset",
        json={"session_id": ""},
        headers={"Authorization": "Bearer test-key-1"},
    )
    assert resp.status_code == 400
    assert "session_id" in resp.json()["error"]["message"]
