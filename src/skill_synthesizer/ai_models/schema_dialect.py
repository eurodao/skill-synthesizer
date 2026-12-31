"""Project JSON Schema onto the strict subset accepted by compatible backends."""

from __future__ import annotations

from copy import deepcopy

_DROP = {
    "minLength", "maxLength", "minItems", "maxItems",
    "minimum", "maximum", "default", "title", "description",
}


def _definition_name(ref: str) -> str:
    return ref.removeprefix("#/$defs/").replace("~1", "/").replace("~0", "~")


def _nullable(node: dict[str, object]) -> dict[str, object]:
    kind = node.get("type")
    enum = node.get("enum")
    if isinstance(kind, str) and kind != "null" and isinstance(enum, list):
        node = {**node, "enum": [value for value in enum if value is not None]}
    elif "const" not in node and (kind is not None or "enum" in node):
        if isinstance(kind, str) and kind != "null":
            node["type"] = [kind, "null"]
        elif isinstance(kind, list) and "null" not in kind:
            node["type"] = [*kind, "null"]
        if isinstance(enum, list) and None not in enum:
            node["enum"] = [*enum, None]
        return node
    options = node["anyOf"] if set(node) == {"anyOf"} else [node]
    assert isinstance(options, list)
    if {"type": "null"} not in options:
        options = [*options, {"type": "null"}]
    return {"anyOf": options}


def strict_schema(schema: dict[str, object]) -> dict[str, object]:
    """Close wire objects and encode an omitted optional property as null."""
    definitions = schema.get("$defs", {})
    assert isinstance(definitions, dict)

    def walk(
        node: dict[str, object], references: frozenset[str] = frozenset()
    ) -> dict[str, object]:
        if "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/$defs/") or ref in references:
                raise ValueError("strict schema requires nonrecursive local references")
            return walk(definitions[_definition_name(ref)], references | {ref})
        if isinstance(variants := node.get("anyOf"), list):
            options = [walk(option, references) for option in variants]
            nonnull = [option for option in options if option.get("type") != "null"]
            if len(options) == 2 and len(nonnull) == 1 and isinstance(nonnull[0].get("type"), str):
                return _nullable(nonnull[0])
            return {"anyOf": options}

        result = {
            key: deepcopy(value) for key, value in node.items()
            if key not in _DROP and key != "$defs"
        }
        kind = result.get("type")
        if kind == "object" or "properties" in result:
            result.setdefault("type", "object")
            required = node.get("required", ())
            assert isinstance(required, (tuple, list))
            properties = {}
            props = node.get("properties", {})
            assert isinstance(props, dict)
            for name, prop in props.items():
                projected = walk(prop, references)
                properties[name] = projected if name in required else _nullable(projected)
            result["properties"] = properties
            result["required"] = list(properties)
            result["additionalProperties"] = False
        if isinstance(items := node.get("items"), dict) and (
            kind == "array" or isinstance(kind, list) and "array" in kind
        ):
            result["items"] = walk(items, references)
        if "enum" in result and isinstance(kind, list):
            nonnull = [option for option in kind if option != "null"]
            if len(kind) == 1:
                result["type"] = kind[0]
            elif len(nonnull) == 1 and "null" in kind:
                result["type"] = nonnull[0]
                return _nullable(result)
        return result

    return walk(schema)


def restore_optional_fields(
    value: dict[str, object], schema: dict[str, object]
) -> dict[str, object]:
    """Remove strict wire nulls for optional properties using the original schema."""
    from jsonschema import Draft202012Validator

    definitions = schema.get("$defs", {})
    assert isinstance(definitions, dict)
    validator = Draft202012Validator(schema)

    def walk(item: object, node: dict[str, object]) -> object:
        if isinstance(ref := node.get("$ref"), str):
            return walk(item, definitions[_definition_name(ref)])
        if isinstance(variants := node.get("anyOf"), list):
            for option in variants:
                restored = walk(item, option)
                if validator.evolve(schema=option).is_valid(restored):
                    return restored
            return item
        if isinstance(item, dict) and "properties" in node:
            required = node.get("required", ())
            assert isinstance(required, (tuple, list))
            properties = node["properties"]
            assert isinstance(properties, dict)
            return {
                name: walk(child, properties[name]) if name in properties else child
                for name, child in item.items()
                if child is not None or name in required or name not in properties
            }
        if isinstance(item, list) and isinstance(items := node.get("items"), dict):
            return [walk(child, items) for child in item]
        return item

    result = walk(value, schema)
    assert isinstance(result, dict)
    return result
