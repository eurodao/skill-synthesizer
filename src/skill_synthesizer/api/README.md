# Generate a skill draft

Import these functions from `skill_synthesizer.api`. The tests in
`test_synthesizer_api.py` run the [examples](examples/).

## `synthesize_skill_draft_from_demo`

| Argument | Use |
|---|---|
| `demo_folder` | Directory containing a recorded or imported demonstration. The video is read-only. |
| `task_class` | Task type, for example `computer_teardown`. |
| `catalog` | Required. Pass a catalog path or decoded JSON object to `known_parts`, then pass the result here. See [the sample](../../../examples/catalog.json) for the format used by `--catalog`. |
| `ai_models` | Use `DeploymentSettings.from_yaml(settings, policy)`. A real reasoning model requires a reasoning plugin. |
| `drafts_folder` | Output directory for `<skill_id>/<version>.json` and its sibling `<version>.frames/`. |
| `allow_fake` | Defaults to `False`. Set `True` to allow simulated models and services when testing. |
| `stop_event` | Optional. Calling `set()` stops model and FFmpeg work without saving a draft. |
| `on_progress` | Optional. Receives `loading`, `splitting_steps`, `explaining_steps` and `writing_draft` in order. |
| `version` | Optional keyword argument such as `version="2.10.3"`. The function rejects existing or reserved versions before calling a model. |

Automatic versioning starts at `0.1.0` and increments the minor version of
the highest draft for that skill, for example from `2.10.3` to `2.11.0`.
It skips versions being written. Leftover frames, notes and translations
do not reserve a version.

The result contains `skill_id`, `version`, `draft_file` and `needs_attention`.
Board matching uses identifiers, models and aliases. Ambiguous or missing
matches require review.

Each step uses an action from the catalog or leaves it blank. A step
marked `continues_previous` for the same component type extends the previous
step's description, video interval and evidence. The previous count and
action are retained unless the action is missing or its result is
`unchanged`, in which case the later action is used. Repeated removals
count as separate components.

Only components involved in the steps appear in the draft. Unknown parts
keep their original name and have an empty `type_id`. Each review note
includes `step_id`, `field_path` and the original `message`. Standard notes
also include `translations` in `en`, `fr` and `zh-Hant`. Notes outside a
step have a null `step_id` and point to an object or document field.
The same notes are saved in `<version>.needs_attention.json`.

| `SynthesisError.code` | Meaning |
|---|---|
| `demo_incomplete` | Missing, incomplete or unreadable demonstration. See `problems` for details. |
| `missing_actions` | The teardown catalog lacks actions or component attachment rules. |
| `ai_model_unavailable` | A required service is missing, the model is unavailable, the response is invalid, or a plugin is missing. |
| `no_step_found` | No steps were detected. |
| `invalid_version` | The version must have three numeric components in `X.Y.Z` format. |
| `version_in_use` | The draft already exists or is being written. |
| `stopped` | Processing was interrupted. |

## `translate_skill_text`

Translate the user-facing text into `en`, `fr` or `zh-Hant`. The function
writes `<version>.translations.json` alongside the unchanged draft and
returns `skill_id`, `version`, `language`, `translation_file` and `texts`.
Missing translations have a null `translation`.

The model settings and policy in `ai_models` control backend selection.
A policy that forbids external requests prevents calls to external
backends. No available backend raises `SynthesisError` with code
`ai_model_unavailable`. The fake backend raises `TranslationError`.
