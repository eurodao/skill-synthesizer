import json

import httpx
import pytest
from skill_synthesizer.ai_models.call_ai_model import provider_for
from skill_synthesizer.ai_models.errors import BackendNotAvailable, InferenceError, SettingsError
from skill_synthesizer.ai_models.model_call_types import Frame
from skill_synthesizer.ai_models.model_settings import DeploymentSettings
from skill_synthesizer.ai_models.stoppable_transport import StoppableTransport


def model(*, external=False):
    backend = {
        "type": "openai", "routes": {"default": "test"}, "external": external,
        "endpoint": "https://model.invalid" if external else "http://127.0.0.1",
        "api_key_env": "TEST_MODEL_KEY",
    }
    settings = DeploymentSettings.model_validate({
        "tiers": ["test"], "external_models": ["test"] if external else [], "backends": {"test": backend},
    })
    return provider_for(settings.project())


def test_unlisted_stage_model_rejected_even_outside_tiers(tmp_path):
    settings = tmp_path / "models.yaml"
    settings.write_text("""
backends:
  local:
    type: openai
    external: false
    endpoint: http://127.0.0.1
    routes: {default: local-model}
  cloud:
    type: openai
    external: true
    endpoint: https://model.invalid
    routes: {default: approved, stages: {reason: approved-extra}}
""")
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({
        "schema_version": "1.0",
        "packages": {"skill": {"tiers": ["local"], "external_models": ["approved"]}},
    }))
    with pytest.raises(SettingsError, match="cloud.*approved-extra"):
        DeploymentSettings.from_yaml(settings, policy)


def test_error_does_not_expose_an_echoed_key(monkeypatch, caplog):
    secret = "sample-secret-for-echo"
    monkeypatch.setenv("TEST_MODEL_KEY", secret)

    monkeypatch.setattr("openai._base_client.INITIAL_RETRY_DELAY", 0)  # Keep the SDK retry delay out of the test.

    def check_refused(status, reason):
        def echo(self, request):
            key = request.headers["authorization"]
            assert key == f"Bearer {secret}"
            return httpx.Response(status, json={"choices": [{"message": {"content": key}}]})

        monkeypatch.setattr(StoppableTransport, "handle_request", echo)
        with pytest.raises(InferenceError, match=reason) as failed:
            model().infer("test")
        assert secret not in str(failed.value) + caplog.text

    check_refused(401, "401")
    check_refused(200, "request failed")


def test_frames_require_explicit_permission_for_external_models(monkeypatch):
    sent = []
    monkeypatch.setenv("TEST_MODEL_KEY", "example")

    def capture(self, request):
        for block in json.loads(request.content)["messages"][0]["content"]:
            if block["type"] == "image_url":
                sent.append(block["image_url"]["url"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(StoppableTransport, "handle_request", capture)
    frame = Frame("data:image/jpeg;base64,AA==", 0, 0.0)
    provider = model(external=True)
    provider.model = "unlisted"
    with pytest.raises(BackendNotAvailable, match="test.*unlisted"):
        provider.infer("test", frames=[frame])
    assert not sent
    provider.model = "test"
    provider.infer("test", frames=[frame])
    assert sent == [frame.uri]
