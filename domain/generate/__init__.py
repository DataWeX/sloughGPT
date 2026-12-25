"""generate — the model's toolset and request pipeline: pack a request as
structured messages/tool specs, run it through the provider (with tool and
function calls), and pack the result as the response.

Public API:
    VectorStoreType, VectorEntry, QueryResult, VectorStore
    InMemoryVectorStore, MogDBVectorStore, simple_embed
    SloProfile, PersonalityCore, BehavioralTraits, CognitiveSignature, EmotionalRange
    GenerationParams, ContextParams, SouParser, create_soul_profile
    save_soul, load_soul, write_v3_sou, generate_sample_dialogue
    train_embedder, SloTextEmbedder
    create_vector_store, get_slo_manager, PDFVLMProcessor, _ngram_embed
    ContextPart, BudgetedContext, budget_parts, render_context_block, estimate_tokens
    DEFAULT_KNOWLEDGE_BUDGET, LAYER_PRIORITY
    analyze_image, ImageAnalysis
    generation: LanguageClient, hosted, soul, engine, extract_json
"""

from __future__ import annotations

from domain.generate._internal.context_contract import (
    DEFAULT_KNOWLEDGE_BUDGET,
    LAYER_PRIORITY,
    BudgetedContext,
    ContextPart,
    budget_parts,
    estimate_tokens,
    render_context_block,
)
from domain.generate._internal.slo_format import (
    BehavioralTraits,
    CognitiveSignature,
    ContextParams,
    EmotionalRange,
    GenerationParams,
    PersonalityCore,
    SloProfile,
    SouParser,
    create_soul_profile,
    generate_sample_dialogue,
    load_soul,
    save_soul,
    write_v3_sou,
)
from domain.generate._internal.vector_store import (
    InMemoryVectorStore,
    MogDBVectorStore,
    QueryResult,
    VectorEntry,
    VectorStore,
    VectorStoreType,
    simple_embed,
)

__all__ = [
    "VectorStoreType",
    "VectorEntry",
    "QueryResult",
    "VectorStore",
    "InMemoryVectorStore",
    "MogDBVectorStore",
    "simple_embed",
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
    "write_v3_sou",
    "generate_sample_dialogue",
    "train_embedder",
    "SloTextEmbedder",
    "create_vector_store",
    "get_slo_manager",
    "PDFVLMProcessor",
    "_ngram_embed",
    "SloNetChatProvider",
    "get_engine",
    "configure_api_provider",
    "ContextPart",
    "BudgetedContext",
    "budget_parts",
    "render_context_block",
    "estimate_tokens",
    "DEFAULT_KNOWLEDGE_BUDGET",
    "LAYER_PRIORITY",
    "analyze_image",
    "ImageAnalysis",
    "ResponseCache",
    "get_response_cache",
    "reset_response_cache_for_tests",
]


def __getattr__(name):
    _lazy = {
        "train_embedder": "domain.generate._internal.slo_embedder",
        "SloTextEmbedder": "domain.generate._internal.slo_embedder",
        "_EMBEDDER_PATH": "domain.generate._internal.slo_embedder",
        "create_vector_store": "domain.generate._internal.vector_store",
        "_ngram_embed": "domain.generate._internal.vector_store",
        "get_slo_manager": "domain.generate._internal.slo_manager",
        "PDFVLMProcessor": "domain.generate._internal.pdf_vlm",
        "SloNetChatProvider": "domain.generate._internal.slonet_provider",
        "VectorEntry": "domain.generate._internal.vector_store",
        "PineconeVectorStore": "domain.generate._internal.vector_stores.pinecone_store",
        "configure_api_provider": "domain.generate._internal.api_provider",
        "get_engine": "domain.generate._internal.native.engine",
        "analyze_image": "domain.generate._internal.image_capability",
        "ImageAnalysis": "domain.generate._internal.image_capability",
        "LanguageClient": "domain.generate.generation",
        "hosted": "domain.generate.generation",
        "soul": "domain.generate.generation",
        "engine": "domain.generate.generation",
        "extract_json": "domain.generate.generation",
        "ResponseCache": "domain.generate._internal.response_cache",
        "get_response_cache": "domain.generate._internal.response_cache",
        "reset_response_cache_for_tests": "domain.generate._internal.response_cache",
    }
    if name in _lazy:
        import importlib

        mod = importlib.import_module(_lazy[name])
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
