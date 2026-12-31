from glob import glob

from setuptools import find_packages, setup

package_name = "skill_synthesizer_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md", "LICENSE"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="euroDAO",
    maintainer_email="info@eurodao.com",
    description="Generate a skill draft from a demonstration with the SynthesizeSkill action.",
    license="GPL-3.0-only",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "skill_synthesizer = skill_synthesizer_ros.skill_synthesizer_node:main",
        ],
    },
)
