# Skill Synthesizer

[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue.svg)](LICENSE)

Skill Synthesizer turns a recorded demonstration into a draft skill
specification (SkillSpec) for human review. The included [skill-format](skill-format/)
package defines and validates SkillSpec.

## From video to draft

Run these commands from the repository root on Ubuntu 24.04 with Python
3.12, `python3-venv` and FFmpeg. Use the matching
[Skill Recorder](https://github.com/eurodao/skill-recorder) checkout
(v0.33.0) beside this directory, or set `SKILL_RECORDER_DIR` to its path.
This example needs no camera, ROS, model files, services or credentials.

```bash
python3 -m venv .venv
.venv/bin/python -I -m pip install -e . ./skill-format "${SKILL_RECORDER_DIR:-../skill-recorder}"
ffmpeg -v error -f lavfi -i testsrc2=size=128x96:rate=10 \
  -f lavfi -i sine=frequency=440:sample_rate=16000 -t 2 -c:v libx264 -c:a aac demo.mp4

demo=$(.venv/bin/python - <<'PY'
from skill_recorder.api import import_video_as_demo
result = import_video_as_demo(
    "demo.mp4", output_root="demos", product_model_id="sample-board",
    operator_id="Example Engineer", recorded_at="2026-12-28T08:00:00+01:00",
)
print(result["demo_folder"])
PY
)
.venv/bin/skill --ws "$PWD" synth synthesize --manifest "$demo/demo_manifest.json" \
  --catalog examples/catalog.json --allow-fake --drafts drafts
```

Look for `validate_ok=True` and the draft path under `drafts/<skill_id>/`.
The simulated responses only demonstrate that the pipeline runs and the
draft passes format checks. They say nothing about skill quality or safety.

For a shorter check, skip video generation and import after installation.

```bash
.venv/bin/skill --ws "$PWD" synth synthesize --catalog examples/catalog.json \
  --dry-run --drafts drafts
```

## Use your own demonstration

Import a video with audio as above, replacing the file, operator, recording
time and product ID. Live recording with the [recorder node](https://github.com/eurodao/skill-recorder)
requires ROS 2 Jazzy, a camera and an audio source.

### Parts catalog

Pass your parts catalog with `--catalog`. Copy the fictional
[example](examples/catalog.json) to `parts.json` and replace its entries
with your own. The JSON object contains three arrays.

Set the optional top-level `language` to `en`, `fr` or `zh-Hant` for generated
draft text and review messages. The default is `en`.

- `actions` gives each action an `action_id`, a `definition` and a `result`
  of `released`, `removed` or `unchanged`.
- `part_types` gives each part a `type_id`, `names.zh`, `names.en` and optional
  `names.fr` and `aliases`. For each fastener, list what it secures in `holds_type_ids`.
  Computer teardown requires at least one such relationship.
- `motherboards` lists `product_model_id` and `model`, with optional `family`
  and `aliases`. Match the product ID used for video import.

### Models and services

Provide a local model endpoint that accepts images and text and returns
structured JSON. Set the endpoint and model ID in `models.yaml`. Leave
the `reason` stage unset to use built-in step interpretation. Without a
reasoning plugin, a reviewer must fill in the actions and parts.

```yaml
settings_version: "0.1"
profile: sovereign
backends:
  local:
    type: openai
    endpoint: http://127.0.0.1:8000/v1
    external: false
    structured_outputs: true
    video: false
    routes: {default: your-vision-model}
services:
  sam3: {type: vlm}
  whisper: {type: http, endpoint: "http://127.0.0.1:9800/whisper"}
  pose: {type: http, endpoint: "http://127.0.0.1:9800/pose"}
  hand: {type: http, endpoint: "http://127.0.0.1:9800/hand"}
```

Set `video: true` only if the perception model accepts video clips, and add
`clip: {type: ffmpeg}` under `services` in that case. The four services
shown above are required for real synthesis.

Save the local-only policy as `policy.json`.

```json
{"schema_version":"1.0","packages":{"skill":{"tiers":["local"],"external_models":[]}}}
```

Start the [speech, pose and hand service](services/speech_pose_and_hand_models/README.md)
in another terminal. Its launcher uses `uv` and `curl` to install dependencies
and download missing models.

```bash
bash services/speech_pose_and_hand_models/run.sh
```

Check the configuration and run synthesis with the imported demonstration.

```bash
.venv/bin/skill --ws "$PWD" probe doctor -c models.yaml --model-policy policy.json
.venv/bin/skill --ws "$PWD" synth synthesize --manifest "$demo/demo_manifest.json" \
  --catalog parts.json -c models.yaml --model-policy policy.json --drafts drafts
```

## ROS 2 and tests

The [synthesizer node](ros2/skill_synthesizer_ros/README.md) provides the
`SynthesizeSkill` action.

Run `./ci.sh` as root in the Vulcanexus Jazzy container specified in
[CI](.github/workflows/ci.yml). It gets the matching recorder release
(or uses `SKILL_RECORDER_DIR`), builds the ROS packages with colcon, runs
the synthesizer and format tests and exercises the action over Fast DDS
with simulated responses.

## License

Copyright © 2026 euroDAO SAS.

Code: [GNU General Public License v3.0 only](LICENSE) (`SPDX-License-Identifier: GPL-3.0-only`).

The EU emblem and the ARISE logo in `assets/` belong to their respective owners. They are included for funding acknowledgement only and are not covered by this repository's licenses.

## Maintainer

**euroDAO SAS**, Montpellier, France · [eurodao.com](https://eurodao.com) · info@eurodao.com

## Acknowledgements

Developed by euroDAO SAS within the MENTOR experiment of the ARISE project, for the ARISE Catalog.

<img src="assets/eu-co-funded.png" alt="Co-funded by the European Union" height="60">&nbsp;&nbsp;<img src="assets/arise-logo.jpg" alt="ARISE project" height="40">

Funded by the European Union. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or European Commission. Neither the European Union nor the granting authority can be held responsible for them. Co-funded under Horizon Europe Programme of the European Union under Grant Agreement no. 101135784.
