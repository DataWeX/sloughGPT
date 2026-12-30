"""Formal JSON schema for SloProfile (.soul metadata).

Provides a machine-readable schema for validation, documentation,
and interoperability. No HuggingFace dependency.

Usage::
    from domain.infrastructure._internal.soul_schema import SOUL_SCHEMA

    # Validate a dict
    errors = validate_soul_dict(data)
"""
from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------

PERSONALITY_CORE_SCHEMA = {
    "type": "object",
    "properties": {
        "warmth": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "creativity": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "empathy": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "formality": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "humor": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "patience": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "curiosity": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "directness": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "optimism": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
    },
    "required": [],
    "additionalProperties": False,
}

BEHAVIORAL_TRAITS_SCHEMA = {
    "type": "object",
    "properties": {
        "speaking_style": {"type": "string", "default": "conversational"},
        "reasoning_approach": {"type": "string", "default": "balanced"},
        "explanation_depth": {"type": "string", "default": "moderate"},
        "emotional_expressiveness": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "formality_dynamic": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "interruption_tolerance": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "follow_up_tendency": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "clarification_seeking": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
    },
    "required": [],
    "additionalProperties": False,
}

COGNITIVE_SIGNATURE_SCHEMA = {
    "type": "object",
    "properties": {
        "pattern_recognition": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "long_context_handling": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "abstract_reasoning": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "factual_precision": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "creative_divergence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "systematic_planning": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "metacognitive_awareness": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "learning_adaptability": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
    },
    "required": [],
    "additionalProperties": False,
}

EMOTIONAL_RANGE_SCHEMA = {
    "type": "object",
    "properties": {
        "empathy_depth": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "mood_responsiveness": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "tone_flexibility": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "sentiment_awareness": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
        "distress_handling": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
    },
    "required": [],
    "additionalProperties": False,
}

GENERATION_PARAMS_SCHEMA = {
    "type": "object",
    "properties": {
        "temperature": {"type": "number", "minimum": 0.0, "default": 0.7},
        "top_p": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.85},
        "top_k": {"type": "integer", "minimum": 0, "default": 40},
        "max_tokens": {"type": "integer", "minimum": 1, "default": 2048},
        "repeat_penalty": {"type": "number", "minimum": 0.0, "default": 1.15},
        "presence_penalty": {"type": "number", "default": 0.0},
        "frequency_penalty": {"type": "number", "default": 0.0},
        "stop": {"type": "array", "items": {"type": "string"}, "default": []},
    },
    "required": [],
    "additionalProperties": False,
}

CONTEXT_PARAMS_SCHEMA = {
    "type": "object",
    "properties": {
        "context_window": {"type": "integer", "minimum": 1, "default": 4096},
        "num_ctx": {"type": "integer", "minimum": 1, "default": 4096},
        "num_gpu": {"type": "integer", "minimum": 0, "default": 0},
        "num_thread": {"type": "integer", "minimum": 0, "default": 0},
    },
    "required": [],
    "additionalProperties": False,
}

# ---------------------------------------------------------------------------
# Top-level schema
# ---------------------------------------------------------------------------

SOUL_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "SloProfile",
    "description": "SloughGPT Soul Profile — personality, behavior, cognition, and generation parameters for a .soul checkpoint.",
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "version": {"type": "string", "default": "1.0.0"},
        "schema_version": {"type": "string", "default": "1.0.0"},
        "tagline": {"type": "string", "default": ""},
        "description": {"type": "string", "default": ""},
        "created_by": {"type": "string", "default": "SloughGPT Training Pipeline"},
        "born_at": {"type": "string", "default": ""},
        "lineage": {"type": "string", "default": "nanogpt"},
        "base_model": {"type": "string", "default": ""},
        "training_dataset": {"type": "string", "default": ""},
        "epochs_trained": {"type": "integer", "minimum": 0, "default": 0},
        "final_train_loss": {"type": "number", "minimum": 0.0, "default": 0.0},
        "final_val_loss": {"type": "number", "minimum": 0.0, "default": 0.0},
        "dataset_signature": {"type": "string", "default": ""},
        "personality": PERSONALITY_CORE_SCHEMA,
        "behavior": BEHAVIORAL_TRAITS_SCHEMA,
        "cognition": COGNITIVE_SIGNATURE_SCHEMA,
        "emotion": EMOTIONAL_RANGE_SCHEMA,
        "generation": GENERATION_PARAMS_SCHEMA,
        "context": CONTEXT_PARAMS_SCHEMA,
        "system_prompt": {"type": "string", "default": ""},
        "sample_dialogue": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "role": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["role", "content"],
            },
            "default": [],
        },
        "lora_adapters": {"type": "array", "items": {"type": "string"}, "default": []},
        "quantization": {"type": "string", "default": "none"},
        "acl_users": {"type": "array", "items": {"type": "string"}, "default": []},
        "watermark_enabled": {"type": "boolean", "default": False},
        "watermark_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.1},
        "tags": {"type": "array", "items": {"type": "string"}, "default": []},
        "certifications": {"type": "array", "items": {"type": "string"}, "default": []},
        "integrity_hash": {"type": "string", "default": ""},
        "metadata": {"type": "object", "default": {}},
    },
    "required": ["name"],
    "additionalProperties": False,
}


def validate_soul_dict(data: dict) -> list[str]:
    """Validate a dict against SOUL_SCHEMA without external dependencies.

    Returns a list of error messages (empty if valid).
    This is a lightweight validator — not a full JSON Schema engine.
    Checks: required fields, types, min/max, additionalProperties.
    """
    errors: list[str] = []

    if not isinstance(data, dict):
        return ["root must be an object"]

    # Required
    if "name" not in data:
        errors.append("missing required field: name")
    elif not isinstance(data["name"], str) or not data["name"]:
        errors.append("name must be a non-empty string")

    # Additional properties check
    allowed = set(SOUL_SCHEMA["properties"].keys())
    for key in data:
        if key not in allowed:
            errors.append(f"unknown field: {key}")

    # Type + range checks for each field
    for key, value in data.items():
        if key not in SOUL_SCHEMA["properties"]:
            continue
        prop = SOUL_SCHEMA["properties"][key]
        _check_field(key, value, prop, errors)

    return errors


def _check_field(path: str, value: Any, prop: dict, errors: list[str]) -> None:
    """Validate a single field against its schema property."""
    expected_type = prop.get("type")

    # Type check
    type_map = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    if expected_type in type_map:
        if not isinstance(value, type_map[expected_type]):
            errors.append(f"{path}: expected {expected_type}, got {type(value).__name__}")
            return

    # String constraints
    if expected_type == "string":
        if "minLength" in prop and len(value) < prop["minLength"]:
            errors.append(f"{path}: string too short (min {prop['minLength']})")

    # Number constraints
    if expected_type in ("number", "integer"):
        if "minimum" in prop and value < prop["minimum"]:
            errors.append(f"{path}: value {value} below minimum {prop['minimum']}")
        if "maximum" in prop and value > prop["maximum"]:
            errors.append(f"{path}: value {value} above maximum {prop['maximum']}")

    # Nested object
    if expected_type == "object" and "properties" in prop:
        if not isinstance(value, dict):
            return
        for k, v in value.items():
            if k not in prop["properties"]:
                errors.append(f"{path}.{k}: unknown field")
                continue
            _check_field(f"{path}.{k}", v, prop["properties"][k], errors)

    # Array items
    if expected_type == "array" and "items" in prop:
        if not isinstance(value, list):
            return
        for i, item in enumerate(value):
            if "type" in prop["items"]:
                item_type = prop["items"]["type"]
                item_map = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict}
                if item_type in item_map and not isinstance(item, item_map[item_type]):
                    errors.append(f"{path}[{i}]: expected {item_type}, got {type(item).__name__}")

    # Nested object schemas (personality, behavior, etc.) — check additionalProperties
    if expected_type == "object" and "properties" in prop:
        allowed = set(prop["properties"].keys())
        for k in value:
            if k not in allowed:
                errors.append(f"{path}.{k}: unknown field")


def validate_soul_profile(profile) -> list[str]:
    """Validate a SloProfile instance against SOUL_SCHEMA.

    Returns a list of error messages (empty if valid).
    """
    try:
        from domain.inference._internal.slo_format import SloProfile

        if not isinstance(profile, SloProfile):
            return ["profile must be a SloProfile instance"]
    except Exception:
        pass

    return validate_soul_dict(profile.to_dict() if hasattr(profile, "to_dict") else {})
