"""Preserve public definition names and references in Pydantic-generated JSON Schema."""

from collections.abc import Mapping

from pydantic import TypeAdapter


def document_schema(
    document: type[object], title: str, definitions: Mapping[str, str] | None = None,
    *, enum_types: bool = True,
) -> dict[str, object]:
    raw = TypeAdapter(document).json_schema()
    models = raw.pop("$defs", {})
    names = definitions or {}

    def expand(node: object) -> object:
        if isinstance(node, list):
            return [expand(item) for item in node]
        if not isinstance(node, dict):
            return node
        result = {key: expand(value) for key, value in node.items() if key != "title"}
        if "$ref" in node:
            key = node["$ref"].split("/")[-1]
            if key in names:
                result["$ref"] = f"#/$defs/{names[key]}"
            else:
                result.pop("$ref")
                base = expand(models[key])
                assert isinstance(base, dict)
                result = {**base, **result}
        if not enum_types and ("enum" in result or "const" in result):
            result.pop("type", None)
        if result.get("type") == "object" and "properties" in result:
            result["additionalProperties"] = False
        if result.get("additionalProperties") is True:
            result["additionalProperties"] = {}
        variants = node.get("anyOf")
        if variants and all(list(row) == ["type"] for row in variants):
            result["type"] = [row["type"] for row in variants]
            del result["anyOf"]
        return result

    schema = expand(raw)
    assert isinstance(schema, dict)
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = title
    if names:
        schema["$defs"] = {name: expand(models[key]) for key, name in names.items()}
    return schema
