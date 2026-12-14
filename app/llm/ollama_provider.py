from collections.abc import Iterator, Sequence

from ollama import Client

from app.llm.base import (
    BaseLLMProvider,
    ChatMessage,
    GenerationConfig,
    ModelInfo,
)


class OllamaProvider(BaseLLMProvider):
    def __init__(
        self,
        model: str = "qwen2.5:3b",
        base_url: str = "http://127.0.0.1:11434",
    ) -> None:
        self.model = model
        self._client = Client(host=base_url)

    def _build_options(
        self,
        config: GenerationConfig | None,
    ) -> dict[str, float | int]:
        active_config = config or GenerationConfig()
        return {
            "temperature": active_config.temperature,
            "num_predict": active_config.max_tokens,
            "num_ctx": active_config.context_window,
        }

    def _build_messages(
        self,
        messages: Sequence[ChatMessage],
    ) -> list[dict[str, str]]:
        return [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in messages
        ]

    def generate(
        self,
        messages: Sequence[ChatMessage],
        config: GenerationConfig | None = None,
    ) -> str:
        response = self._client.chat(
            model=self.model,
            messages=self._build_messages(messages),
            options=self._build_options(config),
        )
        return response.message.content

    def generate_stream(
        self,
        messages: Sequence[ChatMessage],
        config: GenerationConfig | None = None,
    ) -> Iterator[str]:
        stream = self._client.chat(
            model=self.model,
            messages=self._build_messages(messages),
            options=self._build_options(config),
            stream=True,
        )
        for chunk in stream:
            content = chunk.message.content
            if content:
                yield content

    def health_check(self) -> bool:
        response = self._client.list()
        return any(model.model == self.model for model in response.models)

    def get_model_info(self) -> ModelInfo:
        response = self._client.show(self.model)
        details = response.details

        if details is None:
            raise RuntimeError(
                f"Ollama returned no details for model {self.model!r}."
            )

        return ModelInfo(
            name=self.model,
            family=details.family,
            parameter_size=details.parameter_size,
            quantization=details.quantization_level,
        )