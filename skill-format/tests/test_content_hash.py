import json
from importlib.resources import files

from skill_format import canonical_json, compute_content_hash


def test_hashes_match_the_worked_examples():
    path = files("skill_format") / "content_hash_examples.json"
    for row in json.loads(path.read_text())["examples"]:
        value = json.loads(row["file_text"])
        assert canonical_json(value) == row["text_to_hash"]
        assert compute_content_hash(value) == row["content_hash"]
