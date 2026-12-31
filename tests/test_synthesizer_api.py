import base64
import json
import subprocess
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest
import yaml
from skill_synthesizer.ai_models.fake import FakeProvider
from skill_synthesizer.api import (
    DeploymentSettings,
    SynthesisError,
    known_parts,
    synthesize_skill_draft_from_demo,
    translate_skill_text,
)
from skill_synthesizer.api.examples import synthesize_skill_draft_from_demo as synthesize_example
from skill_synthesizer.api.examples import translate_skill_text as translate_example
from skill_synthesizer.cli import app
from skill_synthesizer.generator.fill_in_skill_header import skill_id_for_demo
from skill_synthesizer.reasoner.explain_each_step import FakeReasoner
from skill_synthesizer.save_skill_draft import reserve_draft_place
from synthesis_samples import (
    SCRIPT,
    make_demo,
    model_server,
    write_fake_models,
    write_server_models,
)
from typer.testing import CliRunner

CATALOG = Path(__file__).parents[1] / "examples/catalog.json"


def synthesize(demo, models, drafts, *, policy=None, **options):
    return synthesize_skill_draft_from_demo(
        demo, task_class="computer_teardown", catalog=known_parts(CATALOG),
        ai_models=DeploymentSettings.from_yaml(models, policy), drafts_folder=drafts, **options,
    )


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    # Share the read-only recording. Each test keeps its own draft and settings.
    return make_demo(tmp_path_factory.mktemp("recording"))


def test_api_examples(tmp_path, demo):
    drafts = tmp_path / "skill_drafts"
    models = write_fake_models(tmp_path / "fake.yaml")
    answer = synthesize_example.run(demo, models, None, drafts, Event(), CATALOG, allow_fake=True)
    draft_file = Path(answer["draft_file"])
    assert draft_file.exists()

    def reply(prompt):
        numbers = json.loads(prompt.splitlines()[-1])
        return json.dumps({number: f"translated {number}" for number in numbers})

    before = draft_file.read_bytes()
    with model_server(reply=reply) as server:
        translated = translate_example.run(
            draft_file, *write_server_models(tmp_path / "server.yaml", server.url)
        )
    assert draft_file.read_bytes() == before
    assert Path(translated["translation_file"]) == draft_file.with_suffix(".translations.json")
    assert translated["language"] == "fr" and translated["texts"]
    assert any((row["translation"] or "").startswith("translated") for row in translated["texts"])


def test_draft_keeps_the_demonstrated_steps_without_rewriting(tmp_path, monkeypatch, demo):
    models = write_fake_models(tmp_path / "fake.yaml", SCRIPT[:2])
    provider = FakeProvider()
    provider.infer = Mock(wraps=provider.infer)
    provider.generate_structured = Mock(wraps=provider.generate_structured)
    monkeypatch.setattr("skill_synthesizer.ai_models.call_ai_model.FakeProvider", lambda **kw: provider)

    goal = "Remove the memory module."
    descriptions = [
        {"what": "Open both latches", "why": "Release the memory module", "how": "Push outwards"},
        {"what": "Lift the memory module vertically"},
    ]
    reason = FakeReasoner.reason

    def explain(self, evidence):
        segmentation, understanding = reason(self, evidence)
        for segment, description in zip(segmentation.segments, descriptions, strict=True):
            segment.description = description.copy()
        understanding.goal["what"] = goal
        return segmentation, understanding

    monkeypatch.setattr(FakeReasoner, "reason", explain)
    result = synthesize(demo, models, tmp_path / "drafts", allow_fake=True)
    draft = json.loads(Path(result["draft_file"]).read_text())
    assert [step["description"] for step in draft["steps"]] == descriptions
    assert [step["name"] for step in draft["steps"]] == [d["what"] for d in descriptions]
    assert draft["description"] == {"what": goal, "when": "Use when the task is “Remove the memory module”."}
    assert provider.infer.call_count == 4  # One concept extraction call and three clip descriptions.
    assert [step["action"] for step in draft["steps"]] == ["press_latch", "grasp_and_place"]
    provider.generate_structured.assert_not_called()  # The reasoning stage already chose the actions.


def test_what_is_not_recognized_is_kept_and_left_for_a_person(tmp_path, demo):
    script = [
        {"start": i / 2, "end": (i + 1) / 2, "kind": "action", "action": action, "object": name}
        for i, (action, name) in enumerate([
            ("wiggle", "thermal pad"), ("inspect", "insulating sheet"),
            ("press_latch", ""), ("grasp_and_place", "motherboard"),
        ])
    ]
    models = write_fake_models(tmp_path / "unclear.yaml", script)
    result = synthesize(demo, models, tmp_path / "drafts", allow_fake=True)
    draft = json.loads(Path(result["draft_file"]).read_text())
    # Keep distinct entries for the two unrecognized parts.
    assert [(row["name"], row["type_id"]) for row in draft["objects"] if row["type_id"] != "motherboard"] == [
        ("thermal pad", None), ("insulating sheet", None),
    ]
    assert len({row["id"] for row in draft["objects"]}) == len(draft["objects"])
    assert [step["action"] for step in draft["steps"]] == [None, "inspect", "press_latch", "grasp_and_place"]
    assert draft["steps"][2]["target_object_id"] is None and "release_counts" not in draft
    notes = {row["field_path"]: row for row in result["needs_attention"]}
    assert {"/objects/0", "/objects/1", "/steps/0/action", "/steps/2/target_object_id"} <= notes.keys()
    board = notes["/steps/3/target_object_id"]
    assert board["message"] == "Select a part for this step, not the motherboard."
    assert set(board["translations"]) == {"en", "fr", "zh-Hant"}


def test_one_version_belongs_to_one_draft(tmp_path, demo):
    drafts = tmp_path / "drafts"
    skill_id = skill_id_for_demo(demo.name)
    leftover = drafts / skill_id / "2.10.3.frames/old.jpg"
    leftover.parent.mkdir(parents=True)
    leftover.write_bytes(b"old")
    answer = synthesize(demo, write_fake_models(tmp_path / "fake.yaml"), drafts, version="2.10.3", allow_fake=True)
    draft = drafts / skill_id / "2.10.3.json"
    assert Path(answer["draft_file"]) == draft and not leftover.exists()
    original = draft.read_bytes()
    assert answer["version"] == json.loads(original)["version"] == "2.10.3"

    # Reject completed and reserved versions before requesting inference.
    with model_server() as server, reserve_draft_place(drafts, skill_id) as writing:
        assert writing.version == "2.11.0"
        screenshot = writing.frames_dir / "frame.jpg"
        screenshot.write_bytes(b"active")
        models, policy = write_server_models(tmp_path / "server.yaml", server.url)
        for version in ("2.10.3", "2.11.0"):
            with pytest.raises(SynthesisError) as conflict:
                synthesize(demo, models, drafts, policy=policy, version=version, allow_fake=True)
            assert conflict.value.code == "version_in_use"
        assert not server.requests
        assert screenshot.read_bytes() == b"active"
    assert draft.read_bytes() == original


def test_translation_follows_external_model_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    draft = tmp_path / "0.1.0.json"
    draft.write_text(json.dumps({"skill_id": "sample", "version": "0.1.0", "name": "Remove the cover."}))
    with model_server(reply=lambda prompt: '{"1": "Retirez le couvercle."}') as server:
        models = DeploymentSettings.model_validate({
            "profile": "balanced", "tiers": ["cloud"], "external_models": ["default"],
            "backends": {"cloud": {
                "type": "openai", "external": True, "endpoint": server.url,
                "routes": {"default": "default"},
            }},
        })
        with pytest.raises(ValueError, match="cloud.*default"):
            DeploymentSettings.model_validate({**models.model_dump(), "external_models": []})
        blocked = models.model_copy(update={"external_models": []})
        with pytest.raises(SynthesisError, match="cloud.*default"):
            translate_skill_text(draft, "fr", ai_models=blocked)
        assert not server.requests

        result = translate_skill_text(draft, "fr", ai_models=models)
        assert "POST" in server.requests
        assert result["texts"][0]["translation"] == "Retirez le couvercle."


def test_french_narration_in_a_chinese_draft(tmp_path):
    names = next(part["names"] for part in json.loads(CATALOG.read_text())["part_types"]
                 if part["type_id"] == "motherboard")
    french = "Exemple de carte."
    english = names["en"] + "."
    chinese = names["zh"] + "。"
    draft = tmp_path / "0.1.0.json"
    draft.write_text(json.dumps({
        "skill_id": "sample", "version": "0.1.0", "name": chinese,
        "references": [
            {"kind": "transcript", "caption": french},
            {"kind": "image", "caption": french},
        ],
    }))

    def reply(prompt):
        items = json.loads(prompt.splitlines()[-1])
        target = english if "English" in prompt else french if "French" in prompt else chinese
        return json.dumps(dict.fromkeys(items, target))

    with model_server(reply=reply) as server:
        settings = DeploymentSettings.from_yaml(*write_server_models(tmp_path / "server.yaml", server.url))
        for language in ("zh-Hant", "en", "fr"):
            result = translate_skill_text(draft, language, ai_models=settings)

    entries = json.loads(Path(result["translation_file"]).read_text())["entries"]
    translations = {row["pointer"]: row["translations"] for row in entries}
    assert translations["/references/0/caption"] == {"fr": french, "en": english, "zh-Hant": chinese}
    assert "fr" not in translations["/references/1/caption"]


def test_only_narration_without_words_may_stay_unchanged_in_chinese(tmp_path):
    codes = ["OK.", "DDR4.", "USB-C", "3, 2, 1."]
    captions = [*codes, "M2.", "Le loquet est ouvert.", "Déjà."]
    draft = tmp_path / "0.1.0.json"
    draft.write_text(json.dumps({
        "skill_id": "sample", "version": "0.1.0",
        "references": [{"kind": "transcript", "caption": caption} for caption in captions],
    }))

    def reply(prompt):
        items = prompt.splitlines()[-1]
        # "M2." comes back as another code, so it must not count as translated.
        return items.replace('."', '。"').replace("M2", "M3") if "Traditional Chinese" in prompt else items

    with model_server(reply=reply) as server:
        settings = DeploymentSettings.from_yaml(*write_server_models(tmp_path / "server.yaml", server.url))
        for language in ("en", "fr", "zh-Hant"):
            result = translate_skill_text(draft, language, ai_models=settings)

    rows = json.loads(Path(result["translation_file"]).read_text())["entries"]
    translations = {row["pointer"]: row["translations"] for row in rows}
    for index, caption in enumerate(captions):
        expected = {"en": caption, "fr": caption}
        if caption in codes:
            expected["zh-Hant"] = caption.replace(".", "。")
        assert translations[f"/references/{index}/caption"] == expected


def test_french_draft_can_be_translated_into_english(tmp_path, demo):
    catalog = json.loads(CATALOG.read_text())
    catalog["language"] = "fr"
    step = "Déverrouiller"
    models = write_fake_models(tmp_path / "fake.yaml", [{**SCRIPT[0], "what": step}])
    result = synthesize_skill_draft_from_demo(
        demo, task_class="computer_teardown", catalog=known_parts(catalog),
        ai_models=DeploymentSettings.from_yaml(models), drafts_folder=tmp_path / "drafts", allow_fake=True,
    )
    draft = Path(result["draft_file"])
    spec = json.loads(draft.read_text())
    goal = spec["description"]["what"]
    english = {goal: "Skill from a demonstration", step: "Unlock"}
    # The speaker may use another language than the draft.
    spec["references"].append({"kind": "transcript", "caption": "Open the latch."})
    draft.write_text(json.dumps(spec))

    def reply(prompt):
        items = json.loads(prompt.splitlines()[-1])
        if "into French" in prompt:
            return json.dumps(dict.fromkeys(items, "Ouvrez le loquet."))
        return json.dumps({
            number: english.get(source, "Follow the demonstrated procedure.") for number, source in items.items()
        })

    with model_server(reply=reply) as server:
        settings = DeploymentSettings.from_yaml(*write_server_models(tmp_path / "server.yaml", server.url))
        translated = translate_skill_text(draft, "en", ai_models=settings)
        french = translate_skill_text(draft, "fr", ai_models=settings)
    texts = {row["field_path"]: row["translation"] for row in translated["texts"]}
    assert texts["/description/what"] == english[goal]
    assert texts["/steps/0/description/what"] == english[step]
    texts = {row["field_path"]: row["translation"] for row in french["texts"]}
    assert texts["/steps/0/description/what"] == step
    assert texts[f"/references/{len(spec['references']) - 1}/caption"] == "Ouvrez le loquet."


def test_stopping_leaves_no_draft(tmp_path, demo):
    drafts = tmp_path / "drafts"
    with model_server(hang_on="perceive") as server:
        models, policy = write_server_models(tmp_path / "server.yaml", server.url)
        with pytest.raises(SynthesisError) as stopped:
            synthesize(demo, models, drafts, policy=policy, stop_event=server.hanging, allow_fake=True)
        assert server.hanging.is_set()
    assert stopped.value.code == "stopped" and not drafts.exists()

    stop = Event()
    with pytest.raises(SynthesisError) as stopped:
        synthesize(
            demo, write_fake_models(tmp_path / "fake.yaml"), drafts, stop_event=stop, allow_fake=True,
            on_progress=lambda stage: stop.set() if stage == "writing_draft" else None,
        )
    assert stop.is_set() and stopped.value.code == "stopped" and not drafts.exists()


def test_the_command_uses_fake_models_only_when_allowed_and_leaves_no_half_draft(tmp_path, demo):
    drafts = tmp_path / "drafts"

    def run(*options):
        return CliRunner().invoke(app, [
            "synthesize", "--manifest", str(demo / "demo_manifest.json"), "--catalog", str(CATALOG),
            "--drafts", str(drafts), *options,
        ])

    fake = "--model-settings", str(write_fake_models(tmp_path / "fake.yaml"))
    refused = run(*fake)
    assert refused.exit_code == 2 and "--allow-fake" in refused.stderr
    assert not drafts.exists()

    # A model HTTP failure must leave no partial draft.
    with model_server(reply=lambda prompt: None) as server:
        models, policy = write_server_models(tmp_path / "server.yaml", server.url)
        failed = run("--allow-fake", "--model-settings", str(models), "--model-policy", str(policy))
        assert "POST" in server.requests
    assert failed.exit_code == 1 and isinstance(failed.exception, SystemExit)
    assert "Error:" in failed.stderr
    assert not drafts.exists()

    allowed = run("--allow-fake", *fake)
    assert allowed.exit_code == 0
    assert "Simulated backends:" in allowed.stderr and "for testing only" in allowed.stderr
    assert len(list(drafts.glob("*/0.1.0.json"))) == 1


def test_video_model_receives_a_cut_clip_and_draft_keeps_its_source_reference(tmp_path):
    demo = make_demo(tmp_path, audio="anullsrc=r=16000:cl=mono")
    with model_server(reply=lambda prompt: "screw") as server:
        models, policy = write_server_models(tmp_path / "server.yaml", server.url)
        settings = yaml.safe_load(models.read_text())
        settings["backends"]["local"]["video"] = True
        settings["services"] = {"clip": {"type": "ffmpeg", "out_dir": str(tmp_path)}}
        models.write_text(yaml.safe_dump(settings))
        answer = synthesize(demo, models, tmp_path / "drafts", policy=policy, allow_fake=True)
    assert server.videos
    header, _, payload = server.videos[0].partition(",")
    assert header == "data:video/mp4;base64"
    clip = tmp_path / "received.mp4"
    clip.write_bytes(base64.b64decode(payload, validate=True))
    duration = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration",
        "-of", "csv=p=0", str(clip),
    ], text=True)
    assert 0 < float(duration) < 2
    source = json.loads(Path(answer["draft_file"]).read_text())["source"]
    assert source["bag_path"].startswith("ws://")


def test_draft_without_a_reasoner_has_no_conditions_for_missing_objects(tmp_path, demo):
    models = write_fake_models(tmp_path / "fake.yaml")
    settings = yaml.safe_load(models.read_text())
    del settings["backends"]["local"]["routes"]["stages"]["reason"]
    models.write_text(yaml.safe_dump(settings))
    answer = synthesize(demo, models, tmp_path / "drafts", allow_fake=True)
    draft = json.loads(Path(answer["draft_file"]).read_text())
    conditions = [
        condition for step in draft["steps"]
        for field in ("preconditions", "postconditions") for condition in step.get(field, [])
    ]
    assert draft["objects"] == []
    assert not any(condition["args"] for condition in conditions)


def test_api_refuses_undeclared_services_by_default(tmp_path, demo):
    with model_server() as server:
        models, policy = write_server_models(tmp_path / "server.yaml", server.url)
        settings = yaml.safe_load(models.read_text())
        settings["backends"]["local"]["video"] = True
        models.write_text(yaml.safe_dump(settings))
        with pytest.raises(SynthesisError) as refused:
            synthesize(demo, models, tmp_path / "drafts", policy=policy)
    assert refused.value.code == "ai_model_unavailable"
    assert "clip, hand, pose, sam3, whisper" in refused.value.message
    assert "--allow-fake" in refused.value.message
    assert not server.requests
