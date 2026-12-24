import sys
import types

import pytest
from fastapi.testclient import TestClient

from service import api


class _FakeOutputItem:
    def __init__(self, text: str):
        self.text = text


class _FakeRequestOutput:
    def __init__(self, text: str):
        self.outputs = [_FakeOutputItem(text)]


class _FakeEngine:
    def __init__(self, output_text: str):
        self.output_text = output_text
        self.prompts = []
        self.unloaded = False

    async def generate(self, prompt, sampling_params, request_id):
        self.prompts.append(prompt)
        yield _FakeRequestOutput(self.output_text)

    async def unload_model(self):
        self.unloaded = True


@pytest.fixture(autouse=True)
def reset_api_state(monkeypatch):
    monkeypatch.setenv("SKIP_ENGINE_INIT", "true")
    api.engine = None
    api.request_semaphore = None
    api._runtime_config.clear()
    yield
    api.engine = None
    api.request_semaphore = None
    api._runtime_config.clear()


def test_defaults_are_consistent():
    assert api.DEFAULT_PORT == 8000
    assert api.DEFAULT_MODEL == "homebrewltd/AlphaSpace-1.5B"
    assert api.DEFAULT_MAX_CONCURRENT_REQUESTS == 10


def test_parse_and_convert():
    raw = (
        '<think>plan</think>\n'
        'Step 1: ["<|12-10|>", "<|local-3-3|>", 27, 0, 60, 90, 1]\n'
        'Step 2: ["<|11-14|>", "<|local-0-2|>", 0, 0, 60, 90, 0]'
    )
    assert api.parse_and_convert(raw) == [
        [51, 43, 27, 0, 60, 90, 1],
        [44, 58, 0, 0, 60, 90, 0],
    ]


def test_health_and_task_when_initializing():
    with TestClient(api.app) as client:
        res = client.get("/health")
        assert res.status_code == 503
        assert res.json() == {"status": "initializing"}

        task_res = client.post(
            "/robot/task",
            json={
                "instruction": "Stack red on blue",
                "objects": [{"red-cube": [10, 20, 5]}],
            },
        )
        assert task_res.status_code == 503


def test_request_validation_rejects_bad_payload():
    with TestClient(api.app) as client:
        res = client.post(
            "/robot/task",
            json={"instruction": "   ", "objects": [{"red-cube": [10, 20, 5]}]},
        )
        assert res.status_code == 422

        res = client.post(
            "/robot/task",
            json={"instruction": "Move cube", "objects": [{"redcube": [10, 20, 5]}]},
        )
        assert res.status_code == 422

        res = client.post(
            "/robot/task",
            json={"instruction": "Move cube", "objects": [{"red-cube": [10, 20]}]},
        )
        assert res.status_code == 422


def test_robot_task_success_with_mock_engine(monkeypatch):
    fake_vllm = types.ModuleType("vllm")
    fake_sp_mod = types.ModuleType("vllm.sampling_params")

    class _FakeSamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_sp_mod.SamplingParams = _FakeSamplingParams
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", fake_sp_mod)

    fake_engine = _FakeEngine(
        'Step 1: ["<|12-10|>", "<|local-3-3|>", 25, 0, 60, 90, 1]'
    )
    api.engine = fake_engine

    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 200
        res = client.post(
            "/robot/task",
            json={
                "instruction": "Pick up the red cube",
                "objects": [{"red-cube": [51, 43, 17]}],
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["actions"] == [[51, 43, 25, 0, 60, 90, 1]]
        assert "Step 1" in body["raw_output"]
        assert len(fake_engine.prompts) == 1

    assert fake_engine.unloaded is True
