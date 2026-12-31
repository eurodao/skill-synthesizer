# skill_synthesizer_ros

The `skill_synthesizer` node accepts one demonstration at a time through
`/skill_synthesizer/synthesize` (`skill_interfaces/action/SynthesizeSkill`).
It publishes progress on `/skill_synthesizer/progress` (reliable, volatile)
and completed drafts on `/skill_synthesizer/draft_ready` (reliable, transient local).

For single-machine use, set `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` in each ROS 2 shell.
Otherwise, other computers on the same subnet may receive progress and draft notifications
and send synthesis requests.

## Build and launch

Follow the [dry run](../../README.md) to install the Python packages in
`.venv`. Use a Jazzy shell in the synthesizer repository root. The matching
recorder checkout supplies both `skill_interfaces` and `skill_recorder_ros`.

```bash
colcon build --base-paths ../skill-recorder/ros2 ros2
source install/setup.bash
export SKILL_PIPELINE_VENV="$PWD/.venv"
ros2 launch skill_synthesizer_ros synthesizer.launch.py \
  model_config:="$PWD/models.yaml" catalog:="$PWD/examples/catalog.json" \
  model_policy:="$PWD/policy.json" drafts_folder:="$PWD/drafts"
```

Set the required `model_config`, `catalog` and `drafts_folder` parameters.
The example uses a sample catalog of actions, components and boards. Set `model_policy` to a
policy JSON file when using real models. The task class defaults to
`computer_teardown`. For tests with simulated models or services, set
`allow_fake:=true` when launching the node.

In another shell with the same ROS environment, point the goal at a
demonstration folder containing `demo_manifest.json`.

```bash
ros2 action send_goal /skill_synthesizer/synthesize skill_interfaces/action/SynthesizeSkill \
  "{demo_folder: '$PWD/demos/example'}" --feedback
```

A successful result includes the skill ID, version, draft URI, specification
and review notes. Versions start at `0.1.0` and increment the minor version
for each new draft of the same skill. Cancelling stops processing without
saving a draft. On failure, see the result's `message` field.
