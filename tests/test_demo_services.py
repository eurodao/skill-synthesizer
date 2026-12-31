import shutil
import subprocess
import sys
from pathlib import Path

import httpx
from skill_synthesizer.segmenter.transcribe_speech import WhisperTranscriber
from skill_synthesizer.synthesis_format.synced_demo import AudioChunk, AudioTrack


def test_service_version_works_in_a_public_checkout(tmp_path):
    source = Path(__file__).parents[1] / "services/speech_pose_and_hand_models"
    service = tmp_path / "skill-synthesizer/services/speech_pose_and_hand_models"
    service.mkdir(parents=True)
    for path in [*source.glob("*.py"), source / "run.sh", source / "pyproject.toml", source / "uv.lock"]:
        shutil.copyfile(path, service / path.name)
    version = subprocess.check_output([sys.executable, service / "version.py"], text=True).strip()
    assert len(version) == 12


def test_whisper_request_uses_the_service_model_name(monkeypatch):
    def respond(request):
        assert request.url.params["model"] == "large-v3-turbo"
        return httpx.Response(200, json={"segments": []})

    transport = httpx.MockTransport(respond)
    original_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: original_client(**{**kwargs, "transport": transport}))
    client = WhisperTranscriber(endpoint="http://127.0.0.1:9800/whisper")
    assert client.transcribe(AudioTrack(
        sample_rate_hz=16000, chunks=[AudioChunk(t_rel=0, n_samples=1, data=b"\x00\x00")],
    )) == []
