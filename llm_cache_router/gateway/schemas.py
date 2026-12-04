from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ChatRole = Literal["system", "developer", "user", "assistant", "tool"]


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_usage: bool = False


class ChatMessageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: ChatRole
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def _validate_message_content(self) -> ChatMessageInput:
        if self.content is None and not self.tool_calls:
            raise ValueError("Message content cannot be null unless tool_calls are provided")
        return self


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1)
    messages: list[ChatMessageInput] = Field(..., min_length=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stop: str | list[str] | None = None
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    seed: int | None = None
    n: int = Field(default=1, ge=1)
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None

    @model_validator(mode="after")
    def _validate_request(self) -> ChatCompletionRequest:
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options is only supported when stream=true")
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("Provide either max_tokens or max_completion_tokens, not both")
        if isinstance(self.stop, list) and len(self.stop) > 4:
            raise ValueError("stop supports at most 4 sequences")
        if self.response_format is not None:
            fmt_type = self.response_format.get("type")
            if fmt_type not in {"text", "json_object", "json_schema"}:
                raise ValueError(
                    "response_format.type must be one of 'text', 'json_object', or 'json_schema'"
                )
            if fmt_type == "json_schema" and not isinstance(
                self.response_format.get("json_schema"), dict
            ):
                raise ValueError(
                    "response_format.json_schema must be an object when type='json_schema'"
                )
        return self


class CompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionChoiceMessage(BaseModel):
    role: str = "assistant"
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatCompletionChoiceMessage
    finish_reason: str | None = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: CompletionUsage | None = None


class ChatCompletionChunkDelta(BaseModel):
    role: str | None = None
    content: str | None = None


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: ChatCompletionChunkDelta
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: CompletionUsage | None = None


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class ReadinessInfo(BaseModel):
    cache_backend: str
    cache_ready: bool
    cache_detail: str
    providers_configured: int
    models_available: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str = "inferroute-gateway"
    version: str
    liveness: Literal["ok"] = "ok"
    readiness: ReadinessInfo


class OpenAIErrorDetail(BaseModel):
    message: str
    type: str
    param: str | None = None
    code: str | None = None


class OpenAIErrorResponse(BaseModel):
    error: OpenAIErrorDetail
