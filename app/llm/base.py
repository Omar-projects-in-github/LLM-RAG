from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal


MessageRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: MessageRole
    content: str


@dataclass(frozen=True)
class GenerationConfig:
    temperature: float = 0.2
    max_tokens: int = 512
    context_window: int = 4096


@dataclass(frozen=True)
class ModelInfo:
    name: str
    family: str
    parameter_size: str
    quantization: str


class BaseLLMProvider(ABC):
    @abstractmethod
    def generate(
        self,
        messages: Sequence[ChatMessage],
        config: GenerationConfig | None = None,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    def generate_stream(
        self,
        messages: Sequence[ChatMessage],
        config: GenerationConfig | None = None,
    ) -> Iterator[str]:
        raise NotImplementedError

    @abstractmethod
    def health_check(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def get_model_info(self) -> ModelInfo:
        raise NotImplementedError