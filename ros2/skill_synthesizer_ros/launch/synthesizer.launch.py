# Copyright 2026 euroDAO
# SPDX-License-Identifier: GPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3 of the License.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    defaults = {
        "task_class": "",
        "model_config": None,
        "catalog": "",
        "model_policy": "",
        "drafts_folder": None,
        "pipeline_venv": os.environ.get("SKILL_PIPELINE_VENV", ""),
        "allow_fake": "false",
    }
    return LaunchDescription(
        [
            *(
                DeclareLaunchArgument(name, default_value=value)
                for name, value in defaults.items()
            ),
            Node(
                package="skill_synthesizer_ros",
                executable="skill_synthesizer",
                name="skill_synthesizer",
                output="screen",
                emulate_tty=True,
                parameters=[
                    {
                        name: ParameterValue(
                            LaunchConfiguration(name), value_type=bool if name == "allow_fake" else str,
                        )
                        for name in defaults
                    }
                ],
            ),
        ]
    )
