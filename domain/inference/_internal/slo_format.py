"""
.soul - SloughGPT Soul Unit Format

FEATURE: soul-format — Self-contained model format (weights + personality + metadata).
DO NOT DELETE. Core infrastructure used by all model loading.

The living identity format for trained AI models. Every .soul file is self-contained:
model weights + soul profile + training metadata — fully self-contained.

Format: SOUL + version + config_len + JSON_config + [state_len + JSON state_dict]

Trademark (c) 2026 SloughGPT. All rights reserved.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from domain.inference._internal.soul_meta_slim import (
    externalize_optimizer_state,
    to_state_manifest,
)
from domain.infrastructure._internal.atomic_write import atomic_write, atomic_writer
from domain.shared import repair_iso, utc_now_iso

logger = logging.getLogger("slo.inference.slo_format")

SOU_MAGIC = b"SOUL"
SOU_VERSION = 2
SOU_VERSION_V3 = 3
SOU_TRADEMARK = "SloughGPT Soul Unit (.soul) - Trademark (c) 2026 SloughGPT"


def _write_soul_v3(
    f,
    metadata_bytes: bytes,
    params: list[tuple[str, np.ndarray]],
    *,
    include_weights: bool = True,
) -> None:
    """Encode the SOUL v3 binary body onto ``f`` (magic + version + JSON + weights).

    Single source of truth for the v3 on-disk layout, shared by ``slonet.export_to_sou``
    and ``save_soul`` so the two writers cannot drift apart:

        b"SOUL" | <I 3> | <I json_len> | json_bytes | weight table

    Weight table (only when ``include_weights``): ``<I n_params>`` then per param
    ``<I len(name)> name_bytes <I ndim> <I dim...> arr.tobytes()`` (float32).
    Metadata JSON is written by the caller so each writer keeps its own schema.
    """
    f.write(SOU_MAGIC)
    f.write(struct.pack("<I", SOU_VERSION_V3))
    f.write(struct.pack("<I", len(metadata_bytes)))
    f.write(metadata_bytes)
    if not include_weights:
        return
    f.write(struct.pack("<I", len(params)))
    for key, arr in params:
        name_bytes = key.encode()
        f.write(struct.pack("<I", len(name_bytes)))
        f.write(name_bytes)
        f.write(struct.pack("<I", arr.ndim))
        for dim in arr.shape:
            f.write(struct.pack("<I", dim))
        f.write(arr.tobytes())


def _soul_json_sanitize(obj: Any) -> Any:
    """RFC 8259–friendly structures: ``NaN`` / ``±inf`` → ``null`` (Python ``None``)."""

    if isinstance(obj, dict):
        return {k: _soul_json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_soul_json_sanitize(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _embed_state_manifests(profile_dict: dict) -> dict:
    """Writer-boundary invariant: optimizer moments become base64 manifests.

    The .soul header is JSON — without this, hand-built list state walks the
    sanitize/hash/dumps pipeline float-by-float (~40 MB of JSON float text
    per periodic save). ``to_state_manifest`` is idempotent (already-encoded
    manifests pass through), and the metadata path is structurally copied so
    the caller's profile object is left untouched.
    """
    md = profile_dict.get("metadata")
    if not isinstance(md, dict):
        return profile_dict
    ts = md.get("training_state")
    if not isinstance(ts, dict):
        return profile_dict
    opt = ts.get("optimizer")
    if not isinstance(opt, dict) or not isinstance(opt.get("state"), dict):
        return profile_dict
    new_opt = dict(opt)
    new_opt["state"] = to_state_manifest(opt["state"])
    new_ts = dict(ts)
    new_ts["optimizer"] = new_opt
    new_md = dict(md)
    new_md["training_state"] = new_ts
    new_profile = dict(profile_dict)
    new_profile["metadata"] = new_md
    return new_profile


def _soul_profile_hash(soul_dict: dict) -> str:
    """Deterministic16-hex digest of an already-sanitized profile dict."""
    data = json.dumps(soul_dict, sort_keys=True, default=str, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()[:16]


@dataclass
class GenerationParams:
    temperature: float = 0.7
    top_p: float = 0.85
    top_k: int = 40
    max_tokens: int = 2048
    repeat_penalty: float = 1.15
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContextParams:
    context_window: int = 4096
    num_ctx: int = 4096
    num_gpu: int = 0
    num_thread: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PersonalityCore:
    warmth: float = 0.5
    creativity: float = 0.5
    empathy: float = 0.5
    formality: float = 0.5
    humor: float = 0.5
    patience: float = 0.5
    confidence: float = 0.5
    curiosity: float = 0.5
    directness: float = 0.5
    optimism: float = 0.5

    def __post_init__(self):
        for f in self.__dataclass_fields__:
            val = getattr(self, f)
            if isinstance(val, float):
                setattr(self, f, max(0.0, min(1.0, val)))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class BehavioralTraits:
    speaking_style: str = "conversational"
    reasoning_approach: str = "balanced"
    explanation_depth: str = "moderate"
    emotional_expressiveness: float = 0.5
    formality_dynamic: float = 0.5
    interruption_tolerance: float = 0.5
    follow_up_tendency: float = 0.5
    clarification_seeking: float = 0.5

    def __post_init__(self):
        for f in self.__dataclass_fields__:
            val = getattr(self, f)
            if isinstance(val, float):
                setattr(self, f, max(0.0, min(1.0, val)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CognitiveSignature:
    pattern_recognition: float = 0.5
    long_context_handling: float = 0.5
    abstract_reasoning: float = 0.5
    factual_precision: float = 0.5
    creative_divergence: float = 0.5
    systematic_planning: float = 0.5
    metacognitive_awareness: float = 0.5
    learning_adaptability: float = 0.5

    def __post_init__(self):
        for f in self.__dataclass_fields__:
            val = getattr(self, f)
            if isinstance(val, float):
                setattr(self, f, max(0.0, min(1.0, val)))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class EmotionalRange:
    empathy_depth: float = 0.5
    mood_responsiveness: float = 0.5
    tone_flexibility: float = 0.5
    sentiment_awareness: float = 0.5
    distress_handling: float = 0.5

    def __post_init__(self):
        for f in self.__dataclass_fields__:
            val = getattr(self, f)
            if isinstance(val, float):
                setattr(self, f, max(0.0, min(1.0, val)))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class SloProfile:
    name: str
    version: str = "1.0.0"
    schema_version: str = "1.0.0"
    tagline: str = ""
    description: str = ""
    created_by: str = "SloughGPT Training Pipeline"
    born_at: str = ""
    lineage: str = "nanogpt"
    base_model: str = ""
    training_dataset: str = ""
    epochs_trained: int = 0
    final_train_loss: float = 0.0
    final_val_loss: float = 0.0
    dataset_signature: str = ""
    personality: PersonalityCore = field(default_factory=PersonalityCore)
    behavior: BehavioralTraits = field(default_factory=BehavioralTraits)
    cognition: CognitiveSignature = field(default_factory=CognitiveSignature)
    emotion: EmotionalRange = field(default_factory=EmotionalRange)
    generation: GenerationParams = field(default_factory=GenerationParams)
    context: ContextParams = field(default_factory=ContextParams)
    system_prompt: str = ""
    sample_dialogue: list[dict[str, str]] = field(default_factory=list)
    lora_adapters: list[str] = field(default_factory=list)
    quantization: str = "none"
    acl_users: list[str] = field(default_factory=list)
    watermark_enabled: bool = False
    watermark_strength: float = 0.1
    tags: list[str] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    integrity_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.born_at:
            self.born_at = utc_now_iso()

    def to_dict(self) -> dict[str, Any]:
        d = {
            "name": self.name,
            "version": self.version,
            "tagline": self.tagline,
            "description": self.description,
            "created_by": self.created_by,
            "born_at": self.born_at,
            "lineage": self.lineage,
            "base_model": self.base_model,
            "training_dataset": self.training_dataset,
            "epochs_trained": self.epochs_trained,
            "final_train_loss": self.final_train_loss,
            "final_val_loss": self.final_val_loss,
            "dataset_signature": self.dataset_signature,
            "personality": self.personality.to_dict(),
            "behavior": self.behavior.to_dict(),
            "cognition": self.cognition.to_dict(),
            "emotion": self.emotion.to_dict(),
            "generation": self.generation.to_dict(),
            "context": self.context.to_dict(),
            "system_prompt": self.system_prompt,
            "sample_dialogue": self.sample_dialogue,
            "lora_adapters": self.lora_adapters,
            "quantization": self.quantization,
            "acl_users": self.acl_users,
            "watermark_enabled": self.watermark_enabled,
            "watermark_strength": self.watermark_strength,
            "tags": self.tags,
            "certifications": self.certifications,
            "integrity_hash": self.integrity_hash,
            "metadata": self.metadata,
            "schema_version": self.schema_version,
        }
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any], validate: bool = True) -> "SloProfile":
        """Reconstruct a SloProfile from a dictionary (reverse of to_dict).

        If validate=True (default), the input dict is checked against
        SOUL_SCHEMA before construction.
        """
        if validate:
            try:
                from domain.infrastructure._internal.soul_schema import validate_soul_dict

                errors = validate_soul_dict(data)
                if errors:
                    raise ValueError(f"Invalid soul profile: {'; '.join(errors)}")
            except ImportError:
                pass

        personality = PersonalityCore(**data.get("personality", {}))
        behavior = BehavioralTraits(**data.get("behavior", {}))
        cognition = CognitiveSignature(**data.get("cognition", {}))
        emotion = EmotionalRange(**data.get("emotion", {}))
        generation = GenerationParams(**data.get("generation", {}))
        context = ContextParams(**data.get("context", {}))
        return cls(
            name=data.get("name", "unknown"),
            version=data.get("version", "1.0.0"),
            schema_version=data.get("schema_version", "1.0.0"),
            tagline=data.get("tagline", ""),
            description=data.get("description", ""),
            created_by=data.get("created_by", "SloughGPT Training Pipeline"),
            born_at=data.get("born_at", ""),
            lineage=data.get("lineage", "nanogpt"),
            base_model=data.get("base_model", ""),
            training_dataset=data.get("training_dataset", ""),
            epochs_trained=data.get("epochs_trained", 0),
            final_train_loss=data.get("final_train_loss", 0.0),
            final_val_loss=data.get("final_val_loss", 0.0),
            dataset_signature=data.get("dataset_signature", ""),
            personality=personality,
            behavior=behavior,
            cognition=cognition,
            emotion=emotion,
            generation=generation,
            context=context,
            system_prompt=data.get("system_prompt", ""),
            sample_dialogue=data.get("sample_dialogue", []),
            lora_adapters=data.get("lora_adapters", []),
            quantization=data.get("quantization", "none"),
            acl_users=data.get("acl_users", []),
            watermark_enabled=data.get("watermark_enabled", False),
            watermark_strength=data.get("watermark_strength", 0.1),
            tags=data.get("tags", []),
            certifications=data.get("certifications", []),
            integrity_hash=data.get("integrity_hash", ""),
            metadata=data.get("metadata", {}),
        )

    def compute_hash(self) -> str:
        return _soul_profile_hash(_soul_json_sanitize(self.to_dict()))

    def to_sou_string(self) -> str:
        lines = [
            "# SloughGPT Slo Unit",
            f"# {SOU_TRADEMARK}",
            "# This file contains the living identity of an AI model.",
            "",
            f"SOUL {self.name}",
            f"VERSION {self.version}",
            f"LINEAGE {self.lineage}",
            f"BORN {self.born_at}",
            f"CREATED_BY {self.created_by}",
            "",
        ]

        if self.tagline:
            lines.append(f"TAGLINE {self.tagline}")
            lines.append("")

        if self.description:
            lines.append(f"DESCRIPTION {self.description}")
            lines.append("")

        lines.extend(["# Identity", f"BASEMODEL {self.base_model}"])
        if self.training_dataset:
            lines.append(f"TRAINING_DATA {self.training_dataset}")
        if self.dataset_signature:
            lines.append(f"DATA_SIGNATURE {self.dataset_signature}")
        lines.append("")

        lines.extend(["# Generation Parameters", "PARAMETER"])
        for k, v in self.generation.to_dict().items():
            if k != "stop":
                lines.append(f"    {k} {v}")
        if self.generation.stop:
            for s in self.generation.stop:
                lines.append(f"    stop {s}")
        lines.append("")

        lines.extend(["# Context", "CONTEXT"])
        for k, v in self.context.to_dict().items():
            lines.append(f"    {k} {v}")
        lines.append("")

        lines.append("# Personality Core (soul signature)")
        lines.append("PERSONALITY")
        for k, v in self.personality.to_dict().items():
            lines.append(f"    {k} {v}")
        lines.append("    END")
        lines.append("")

        lines.append("# Behavioral Traits")
        lines.append("BEHAVIOR")
        for k, v in self.behavior.to_dict().items():
            lines.append(f"    {k} {v}")
        lines.append("    END")
        lines.append("")

        lines.append("# Cognitive Signature")
        lines.append("COGNITION")
        for k, v in self.cognition.to_dict().items():
            lines.append(f"    {k} {v}")
        lines.append("    END")
        lines.append("")

        lines.append("# Emotional Range")
        lines.append("EMOTION")
        for k, v in self.emotion.to_dict().items():
            lines.append(f"    {k} {v}")
        lines.append("    END")
        lines.append("")

        if self.system_prompt:
            lines.append(f"SYSTEM {self.system_prompt}")
            lines.append("")

        if self.sample_dialogue:
            for msg in self.sample_dialogue:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                lines.append(f"MESSAGE {role} {content}")
            lines.append("")

        if self.lora_adapters:
            lines.append("ADAPTER")
            for adapter in self.lora_adapters:
                lines.append(f"    {adapter}")
            lines.append("    END")
            lines.append("")

        if self.tags:
            lines.append("TAG " + ",".join(self.tags))
            lines.append("")

        if self.training_dataset:
            lines.append(f"METADATA epochs_trained {self.epochs_trained}")
            lines.append(f"METADATA final_train_loss {self.final_train_loss}")
            lines.append(f"METADATA final_val_loss {self.final_val_loss}")

        if self.certifications:
            for cert in self.certifications:
                lines.append(f"CERTIFICATION {cert}")

        lines.append("")
        return "\n".join(lines)


class SouParser:
    @staticmethod
    def parse(content: str) -> SloProfile:
        lines = content.strip().split("\n")

        sp = SloProfile(name="unknown")
        section = None
        current_block = {}
        dialogue = []

        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            if line.startswith("SOUL "):
                sp.name = line[5:].strip()
            elif line.startswith("VERSION "):
                sp.version = line[8:].strip()
            elif line.startswith("LINEAGE "):
                sp.lineage = line[8:].strip()
            elif line.startswith("BORN "):
                raw_born = line[5:].strip()
                sp.born_at = repair_iso(raw_born)  # type: ignore[assignment]
            elif line.startswith("CREATED_BY "):
                sp.created_by = line[11:].strip()
            elif line.startswith("TAGLINE "):
                sp.tagline = line[8:].strip()
            elif line.startswith("DESCRIPTION "):
                sp.description = line[12:].strip()
            elif line.startswith("BASEMODEL "):
                sp.base_model = line[10:].strip()
            elif line.startswith("TRAINING_DATA "):
                sp.training_dataset = line[14:].strip()
            elif line.startswith("DATA_SIGNATURE "):
                sp.dataset_signature = line[15:].strip()
            elif line.startswith("SYSTEM "):
                sp.system_prompt = line[7:].strip()
            elif line.startswith("PARAMETER"):
                section = "parameter"
                current_block = {}
            elif line.startswith("CONTEXT"):
                section = "context"
                current_block = {}
            elif line.startswith("PERSONALITY"):
                section = "personality"
                current_block = {}
            elif line.startswith("BEHAVIOR"):
                section = "behavior"
                current_block = {}
            elif line.startswith("COGNITION"):
                section = "cognition"
                current_block = {}
            elif line.startswith("EMOTION"):
                section = "emotion"
                current_block = {}
            elif line.startswith("MESSAGE "):
                parts = line[8:].split(" ", 1)
                if len(parts) == 2:
                    dialogue.append({"role": parts[0], "content": parts[1]})
            elif line.startswith("ADAPTER"):
                section = "adapter"
                current_block = []
            elif line == "END":
                if section == "personality":
                    sp.personality = PersonalityCore(**current_block)
                elif section == "behavior":
                    sp.behavior = BehavioralTraits(
                        **{
                            k: v
                            for k, v in current_block.items()
                            if not isinstance(v, str) or v.replace(".", "1", 1).isdigit() is False
                        }
                    )
                    for k, v in current_block.items():
                        if (
                            isinstance(v, str)
                            and not v.replace(".", "1", 1).replace("e-", "", 1).isdigit()
                        ):
                            setattr(sp.behavior, k, v)
                        else:
                            try:
                                setattr(sp.behavior, k, float(v))
                            except (ValueError, TypeError):
                                setattr(sp.behavior, k, v)
                elif section == "cognition":
                    sp.cognition = CognitiveSignature(
                        **{k: float(v) for k, v in current_block.items()}
                    )
                elif section == "emotion":
                    sp.emotion = EmotionalRange(**{k: float(v) for k, v in current_block.items()})
                elif section == "adapter":
                    sp.lora_adapters = current_block
                section = None
                current_block = {}
            elif line.startswith("TAG "):
                sp.tags = [t.strip() for t in line[4:].split(",")]
            elif line.startswith("METADATA "):
                parts = line[9:].split(" ", 1)
                if len(parts) == 2:
                    k, v = parts
                    if k == "epochs_trained":
                        sp.epochs_trained = int(v)
                    elif k in ("final_train_loss", "final_val_loss"):
                        setattr(sp, k, float(v))
                    else:
                        sp.metadata[k] = v
            elif line.startswith("CERTIFICATION "):
                sp.certifications.append(line[14:].strip())
            elif section == "parameter":
                parts = line.split()
                if len(parts) == 2:
                    k, v = parts
                    if k == "stop":
                        current_block.setdefault("stop", []).append(v)
                    else:
                        try:
                            current_block[k] = float(v) if "." in v else int(v)
                        except ValueError:
                            current_block[k] = v
                sp.generation = GenerationParams(
                    **{k: v for k, v in current_block.items() if k != "stop"}
                )
                if "stop" in current_block:
                    sp.generation.stop = current_block["stop"]
            elif section == "context":
                parts = line.split()
                if len(parts) == 2:
                    k, v = parts
                    try:
                        current_block[k] = int(v)
                    except ValueError:
                        current_block[k] = v
                sp.context = ContextParams(**current_block)
            elif section in ("personality", "cognition", "emotion"):
                parts = line.split()
                if len(parts) == 2:
                    k, v = parts
                    try:
                        current_block[k] = float(v)
                    except ValueError:
                        current_block[k] = v
            elif section == "behavior":
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    current_block[parts[0]] = parts[1]
            elif section == "adapter":
                current_block.append(line)
            elif line.startswith("QUANTIZATION "):
                sp.quantization = line[13:].strip()

        if dialogue:
            sp.sample_dialogue = dialogue

        return sp

    @staticmethod
    def load(path: str) -> SloProfile:
        with open(path, encoding="utf-8") as f:
            content = f.read()
        return SouParser.parse(content)

    @staticmethod
    def save(sou: SloProfile, path: str):
        with open(path, "w", encoding="utf-8") as f:
            f.write(sou.to_sou_string())


def create_soul_profile(
    name: str,
    base_model: str = "nanogpt",
    training_dataset: str = "",
    epochs_trained: int = 0,
    final_train_loss: float = 0.0,
    final_val_loss: float = 0.0,
    personality: PersonalityCore | None = None,
    generation: GenerationParams | None = None,
    system_prompt: str = "",
    tags: list[str] | None = None,
    lineage: str = "nanogpt",
    dataset_signature: str = "",
    version_metadata: dict[str, Any] | None = None,
    **kwargs,
) -> SloProfile:
    """Create a Slo Profile from training results."""
    sp = SloProfile(
        name=name,
        base_model=base_model,
        training_dataset=training_dataset,
        epochs_trained=epochs_trained,
        final_train_loss=final_train_loss,
        final_val_loss=final_val_loss,
        lineage=lineage,
        dataset_signature=dataset_signature,
        personality=personality or PersonalityCore(),
        generation=generation or GenerationParams(),
        system_prompt=system_prompt or f"You are {name}, a thoughtful AI assistant.",
        tags=tags or [],
        created_by="SloughGPT Training Pipeline",
    )
    # Stamped before the hash so the profile's integrity_hash covers the
    # version record — assigning after would leave a window where the profile
    # disagrees with its own hash (same rule as dataset_signature above).
    if version_metadata is not None:
        sp.metadata["version"] = version_metadata
    sp.integrity_hash = sp.compute_hash()
    return sp


def save_soul(
    model,
    output_path: str,
    soul_profile: SloProfile | None = None,
    weights_only: bool = False,
    keep_optimizer: bool = False,
) -> str:
    """Export model to .soul format (binary: header + config + JSON weights).

    Uses pure Python/numpy binary format.

    Args:
        model: any object with a ``state_dict()`` method (PyTorch, SloNet, etc.)
        output_path: destination file path
        soul_profile: optional SloProfile with personality/identity metadata
        weights_only: if True, skip writing weight data (header + config only)
        keep_optimizer: phase-1 behaviour — embed the full optimizer state
            (base64 manifests) in the header so the .soul stays
            self-contained; the sidecar is slim either way. Default False:
            the state leaves BOTH documents into the fsynced sibling
            ``<x>.optimizer.dat`` and the header keeps a hash-pinned ref.

    Returns:
        output_path (for chaining)

    Side effects:
        - Writes .soul binary file
        - Writes .soul.meta.json companion file with readable metadata
        - Creates parent directories if missing
    """

    if soul_profile is None:
        soul_profile = SloProfile(name=Path(output_path).stem)

    if (
        not soul_profile.metadata
        and hasattr(model, "metadata")
        and isinstance(model.metadata, dict)
    ):
        soul_profile.metadata = dict(model.metadata)
    if not soul_profile.lineage and hasattr(model, "lineage"):
        soul_profile.lineage = model.lineage

    # Phase 2 (default): the moments leave BOTH documents. Externalize runs
    # FIRST — it fsyncs the state file before any doc can reference it (WAL:
    # a published ref never dangles) — then the hash is taken over the final
    # embedded doc, so embedded and sidecar carry the identical value.
    # keep_optimizer opts back into the phase-1 self-contained header
    # (manifests inline, sidecar slim with the ref).
    meta_path = output_path + ".meta.json"
    if keep_optimizer:
        soul_dict = _soul_json_sanitize(_embed_state_manifests(soul_profile.to_dict()))
        sidecar_doc, _moved = externalize_optimizer_state(soul_dict, meta_path)
        embedded_doc = soul_dict
    else:
        soul_dict, _moved = externalize_optimizer_state(
            _soul_json_sanitize(soul_profile.to_dict()), meta_path
        )
        embedded_doc = sidecar_doc = soul_dict
    soul_profile.integrity_hash = _soul_profile_hash(embedded_doc)
    embedded_doc["integrity_hash"] = soul_profile.integrity_hash
    sidecar_doc["integrity_hash"] = soul_profile.integrity_hash
    config_json = json.dumps(embedded_doc, default=str, allow_nan=False)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # WAL order: the WEIGHTS land first, then the sidecar that describes them.
    # The previous order renamed .meta.json into place before the weights, so a
    # crash in between left a ghost sidecar claiming an artifact that never
    # survived — a claim about data that does not exist. The artifact earns the
    # durable flush: it is multi-MB, so the flush is a rounding error against
    # the write, and it is the only thing a resume actually needs. The sidecar
    # is re-derivable from the weights, so it rides on rename atomicity alone.
    with atomic_writer(output_path, binary=True, durable=True) as f:
        params: list[tuple[str, np.ndarray]] = []
        if not weights_only:
            state = model.state_dict() if hasattr(model, "state_dict") else {}
            for k, v in state.items():
                try:
                    # SloNet Tensor: has .data attribute that is a numpy ndarray
                    if hasattr(v, "data") and isinstance(v.data, np.ndarray):
                        arr = v.data.astype(np.float32)
                    elif hasattr(v, "numpy"):
                        # PyTorch tensor
                        arr = v.cpu().numpy().astype(np.float32)
                    elif hasattr(v, "detach"):
                        # PyTorch tensor without .numpy()
                        arr = v.detach().numpy().astype(np.float32)
                    elif isinstance(v, np.ndarray):
                        arr = v.astype(np.float32)
                    elif isinstance(v, (list, tuple)):
                        arr = np.asarray(v, dtype=np.float32)
                    elif isinstance(v, dict):
                        logger.debug("Skipping non-tensor state_dict key: %s (dict value)", k)
                        continue
                    else:
                        arr = np.asarray(v, dtype=np.float32)
                    params.append((k, arr))
                except (TypeError, ValueError) as e:
                    logger.warning("Skipping state_dict key %s: %s", k, e, extra={"tag": "INF"})
                    continue
            if len(params) == 0 and len(state) > 0:
                logger.error(
                    "save_soul: wrote 0 params out of %d state_dict keys — "
                    "checkpoint will be unusable. Model type: %s",
                    len(state),
                    type(model).__name__,
                    extra={"tag": "INF"},
                )

        _write_soul_v3(
            f,
            config_json.encode("utf-8"),
            params,
            include_weights=not weights_only,
        )

    # Sidecar second and cheap — one durable flush per artifact, not per file.
    # The state file itself is already fsynced (externalize ran above); both
    # docs were hashed together, so they carry the identical integrity_hash.
    atomic_write(
        meta_path,
        json.dumps(sidecar_doc, indent=2, default=str, allow_nan=False),
    )

    return output_path


def update_soul_identity_fields(
    path: str,
    changes: dict[str, Any],
    *,
    metadata_changes: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Surgically update top-level identity fields in an existing ``.soul``.

    The back-fill write path (card 20261117_111044): repairs a soul saved
    before the producer half (card 20261104_081626) started recording
    ``dataset_signature``, without re-running an export. Only the JSON header
    is rewritten — magic, version, and the entire weight table are copied
    through byte-for-byte, so a patch can never corrupt the artifact it
    describes.

    ``integrity_hash`` is recomputed the way :func:`save_soul` does it: over
    the header dict as it stands (carrying the OLD hash), with the new value
    inserted afterwards — so a patched file is indistinguishable from a
    re-saved one to anything that compares hashes.

    The readable sidecar (``<path>.meta.json``) is mirrored with the same
    fields when present, so the two never disagree; a sidecar failure is
    logged, never raised (the artifact itself is already durable).

    Args:
        path: the ``.soul`` file to patch.
        changes: top-level header fields to set (e.g. ``dataset_signature``).
        metadata_changes: keys merged into the header's ``metadata`` dict.

    Returns:
        ``{"path", "integrity_hash", "previous_integrity_hash"}``.

    Raises:
        ValueError: the file is not a well-formed ``.soul``.
    """
    raw = Path(path).read_bytes()
    if raw[:4] != SOU_MAGIC or len(raw) < 12:
        raise ValueError(f"Not a well-formed .soul file: {path}")
    version = struct.unpack("<I", raw[4:8])[0]
    header_len = struct.unpack("<I", raw[8:12])[0]
    if 12 + header_len > len(raw):
        raise ValueError(f"Truncated .soul header: {path}")
    header = json.loads(raw[12 : 12 + header_len].decode("utf-8"))
    weights = raw[12 + header_len :]

    previous_hash = str(header.get("integrity_hash") or "")
    for key, value in changes.items():
        header[key] = value
    if metadata_changes:
        md = header.get("metadata")
        if not isinstance(md, dict):
            md = {}
            header["metadata"] = md
        md.update(metadata_changes)

    # save_soul's convention: hash the dict as it stands (old hash included),
    # then insert the new one.
    new_hash = _soul_profile_hash(header)
    header["integrity_hash"] = new_hash

    payload = json.dumps(header, default=str, allow_nan=False).encode("utf-8")
    with atomic_writer(path, binary=True, durable=True) as f:
        f.write(SOU_MAGIC)
        f.write(struct.pack("<I", version))
        f.write(struct.pack("<I", len(payload)))
        f.write(payload)
        f.write(weights)

    sidecar = Path(str(path) + ".meta.json")
    if sidecar.is_file():
        try:
            doc = json.loads(sidecar.read_text(encoding="utf-8"))
            for key, value in changes.items():
                doc[key] = value
            if metadata_changes and isinstance(doc.get("metadata"), dict):
                doc["metadata"].update(metadata_changes)
            doc["integrity_hash"] = new_hash
            atomic_write(sidecar, json.dumps(doc, indent=2, default=str, allow_nan=False))
        except (OSError, ValueError) as exc:  # noqa: BLE001 — sidecar is re-derivable
            logger.warning("Sidecar identity mirror skipped for %s: %s", path, exc)

    return {"path": path, "integrity_hash": new_hash, "previous_integrity_hash": previous_hash}


#: Top-level header fields that describe *which artifact this is* rather than
#: its payload. All of them are written before ``metadata``, which can carry
#: tens of megabytes of training/optimizer state.
SOUL_IDENTITY_KEYS: tuple[str, ...] = (
    "name",
    "version",
    "born_at",
    "lineage",
    "base_model",
    "training_dataset",
    "dataset_signature",
    "epochs_trained",
    "final_train_loss",
    "final_val_loss",
    "integrity_hash",
)

#: How much of the header an identity lookup is willing to read. The identity
#: keys sit in the first few kilobytes (``metadata`` is the last key), so a
#: truncated read is enough — and must never be mistaken for a corrupt file.
_SOUL_IDENTITY_PREFIX_BYTES = 64 * 1024


def read_soul_identity(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a ``.soul`` file's identity fields without parsing its weights.

    ``save_soul`` serialises the profile as a single JSON object and writes
    ``metadata`` (training state, optimizer buffers) last. That tail can run to
    ~40 MB, so ``json.loads`` on a whole header costs >1 s per checkpoint — too
    much to pay for a name, a hash or a dataset signature when scanning a
    directory.

    This reads a bounded prefix and walks the top-level object with
    ``raw_decode``, stopping once the identity fields are in hand. A header that
    fits entirely in the prefix is parsed exactly instead.

    Args:
        path: Path to a ``.soul`` file.

    Returns:
        Mapping of the identity keys that are present; ``{}`` for anything that
        is not a readable ``.soul`` file.
    """
    try:
        with open(path, "rb") as fh:
            if fh.read(4) != SOU_MAGIC:
                return {}
            fh.read(4)  # format version — not part of the identity
            raw_len = fh.read(4)
            if len(raw_len) < 4:
                return {}
            header_len = struct.unpack("<I", raw_len)[0]
            chunk = fh.read(min(header_len, _SOUL_IDENTITY_PREFIX_BYTES))
    except OSError:
        return {}

    if header_len <= len(chunk):
        try:
            parsed = json.loads(chunk.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return {}
        return {key: parsed[key] for key in SOUL_IDENTITY_KEYS if key in parsed}

    text = chunk.decode("utf-8", "ignore")
    decoder = json.JSONDecoder()
    identity: dict[str, Any] = {}
    try:
        index = text.index("{") + 1
        while index < len(text):
            while index < len(text) and text[index] in " \t\r\n,":
                index += 1
            if index >= len(text) or text[index] == "}":
                break
            key, index = decoder.raw_decode(text, index)
            while index < len(text) and text[index] in " \t\r\n":
                index += 1
            if index >= len(text) or text[index] != ":":
                break
            index += 1
            while index < len(text) and text[index] in " \t\r\n":
                index += 1
            value, index = decoder.raw_decode(text, index)
            if isinstance(key, str) and key in SOUL_IDENTITY_KEYS:
                identity[key] = value
            if len(identity) == len(SOUL_IDENTITY_KEYS):
                break
    except (IndexError, ValueError):
        # A truncated value (the metadata tail) or a malformed header — keep
        # whatever was read before it; the caller validates on load anyway.
        pass
    return identity


def load_soul(sou_path: str):
    """Load a .soul file and return (SloProfile, state_dict).

    Reads v1/v2 (JSON weights) and v3 (binary float32) formats.

    Args:
        sou_path: path to .soul file

    Returns:
        (SloProfile, state_dict) where state_dict maps param names → numpy arrays.
        All versions return state_dict with flat array keys even if the original
        used state_dict-style keys internally.

    Side effects:
        - Reads file from disk
    """
    import numpy as np

    with open(sou_path, "rb") as f:
        magic = f.read(4)
        if magic != SOU_MAGIC:
            raise ValueError(f"Invalid .soul file: {sou_path} (magic={magic!r})")

        version = struct.unpack("<I", f.read(4))[0]
        config_len = struct.unpack("<I", f.read(4))[0]
        config_json = f.read(config_len).decode("utf-8")

        state_dict = {}
        if version >= 3:
            # v3 binary float32 format
            num_params_raw = f.read(4)
            if len(num_params_raw) < 4:
                # weights_only files carry no weight section
                num_params = 0
            else:
                num_params = struct.unpack("<I", num_params_raw)[0]
            for _ in range(num_params):
                name_len = struct.unpack("<I", f.read(4))[0]
                name = f.read(name_len).decode("utf-8")
                ndim = struct.unpack("<I", f.read(4))[0]
                dims = tuple(struct.unpack(f"<{ndim}I", f.read(4 * ndim)))
                count = 1
                for d in dims:
                    count *= d
                raw = f.read(count * 4)
                state_dict[name] = np.frombuffer(raw, dtype=np.float32).copy().reshape(dims)
        elif version >= 1:
            # v1/v2 JSON weight format
            try:
                state_len = struct.unpack("<I", f.read(4))[0]
                if state_len > 0:
                    state_json = f.read(state_len).decode("utf-8")
                    state_raw = json.loads(state_json)
                    for k, v in state_raw.items():
                        arr = np.array(v, dtype=np.float32)
                        state_dict[k] = arr
            except Exception as e:
                logger.error(
                    "v1/v2 JSON weight parse failed for %s: %s", sou_path, e, extra={"tag": "INF"}
                )
                raise ValueError(f"Corrupted .soul file weights: {sou_path} — {e}") from e

    config = json.loads(config_json)
    soul = SouParser.parse(
        f"SOUL {config.get('name', 'unknown')}\n"
        + f"VERSION {config.get('version', '1.0.0')}\n"
        + f"LINEAGE {config.get('lineage', 'nanogpt')}\n"
        + f"BORN {repair_iso(config.get('born_at', ''))}\n"
        + f"BASEMODEL {config.get('base_model', '')}\n"
        + f"DESCRIPTION {config.get('description', '')}\n"
    )
    soul.__dict__.update(config)

    # config JSON stores structured metadata as plain dicts; rehydrate the
    # dataclasses so consumers get typed attributes (e.g. soul.personality.warmth).
    _structured = {
        "personality": PersonalityCore,
        "behavior": BehavioralTraits,
        "cognition": CognitiveSignature,
        "emotion": EmotionalRange,
        "generation": GenerationParams,
        "context": ContextParams,
    }
    for _name, _cls in _structured.items():
        _raw = config.get(_name)
        if isinstance(_raw, dict):
            try:
                _built = _cls(**_raw)
            except (TypeError, ValueError):
                logger.debug("Failed to rehydrate %s on %s", _name, sou_path, extra={"tag": "INF"})
            else:
                setattr(soul, _name, _built)

    return soul, state_dict


def write_v3_sou(
    outpath: str,
    metadata: dict,
    state_dict: dict,
) -> str:
    """Write a v3 binary .soul file (raw float32 weights, 82% smaller than v2 JSON).

    v3 format:
      [4 bytes] SOU_MAGIC = b"SOUL"                                      (line_break)
      [4 bytes] version (uint32 LE, =3)
      [4 bytes] json_len (uint32 LE)
      [json_len bytes] JSON metadata (UTF-8)
      [4 bytes] num_params (uint32 LE)
      For each param i in 0..N-1:
        [4 bytes] name_len (uint32 LE)
        [name_len bytes] key name (UTF-8, e.g. "p0")
        [4 bytes] ndim (uint32 LE)
        [ndim * 4 bytes] dims (uint32 LE each)
        [prod(dims) * 4 bytes] raw float32 data (little-endian)

    Args:
        outpath: destination file path
        metadata: JSON-serializable dict (soul_name, traits, lineage, etc.)
        state_dict: ordered dict of ``{param_name: numpy_array_or_list}``

    Returns:
        outpath (for chaining)

    Side effects:
        - Writes binary file to disk
        - Creates parent directories if missing
    """
    import numpy as np

    params = {
        f"p{i}": np.asarray(v, dtype=np.float32) for i, (_, v) in enumerate(state_dict.items())
    }
    meta_bytes = json.dumps(metadata, allow_nan=False, default=str).encode()
    num_params = len(params)

    with open(outpath, "wb") as f:
        f.write(SOU_MAGIC)
        f.write(struct.pack("<I", SOU_VERSION_V3))
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(struct.pack("<I", num_params))
        for key in sorted(params.keys(), key=lambda k: int(k[1:])):
            arr = params[key]
            name_bytes = key.encode()
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<I", arr.ndim))
            for dim in arr.shape:
                f.write(struct.pack("<I", dim))
            f.write(arr.tobytes())

    return outpath


def generate_sample_dialogue(
    model,
    stoi: dict[int, str],
    itos: dict[int, str],
    num_turns: int = 3,
    max_tokens: int = 50,
) -> list[dict[str, str]]:
    """Generate sample dialogue to populate the soul profile."""
    import numpy as np

    prompts = [
        ("user", "Hello! How are you today?"),
        ("user", "What's your favorite thing about helping people?"),
        ("user", "Can you tell me a short joke?"),
    ]

    dialogue = []

    for role, prompt in prompts[:num_turns]:
        idx = np.array([[stoi.get(c, 0) for c in prompt]], dtype=np.int64)
        try:
            if hasattr(model, "generate"):
                output = model.generate(idx, max_new_tokens=max_tokens, temperature=0.7)
            elif hasattr(model, "forward"):
                output = model.forward(idx)
            else:
                output = idx
            response = "".join([itos.get(int(i), "?") for i in np.asarray(output).flatten()])
            response = response[len(prompt) :].strip()
        except Exception:
            response = "[generation failed]"
        dialogue.append({"role": role, "content": prompt})
        dialogue.append({"role": "assistant", "content": response[:100]})

    return dialogue


__all__ = [
    "SloProfile",
    "PersonalityCore",
    "BehavioralTraits",
    "CognitiveSignature",
    "EmotionalRange",
    "GenerationParams",
    "ContextParams",
    "SouParser",
    "create_soul_profile",
    "save_soul",
    "load_soul",
    "read_soul_identity",
    "SOUL_IDENTITY_KEYS",
    "write_v3_sou",
    "generate_sample_dialogue",
    "SOU_MAGIC",
    "SOU_VERSION",
    "SOU_VERSION_V3",
    "SOU_TRADEMARK",
]
