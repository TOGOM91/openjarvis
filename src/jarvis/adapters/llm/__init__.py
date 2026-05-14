"""Adapters LLM.

L'interface ``LLMClient`` est le contrat stable que toutes les couches
supérieures consomment. Les implémentations concrètes (Ollama, vLLM, OpenAI…)
sont interchangeables.
"""

from jarvis.adapters.llm.base import (
    EmbeddingResponse,
    FinishReason,
    GenerationOptions,
    LLMClient,
    LLMResponse,
    Message,
    Role,
    StreamChunk,
    ToolCall,
    ToolDefinition,
)

__all__ = [
    "LLMClient",
    "Message",
    "Role",
    "LLMResponse",
    "StreamChunk",
    "EmbeddingResponse",
    "FinishReason",
    "GenerationOptions",
    "ToolCall",
    "ToolDefinition",
]
