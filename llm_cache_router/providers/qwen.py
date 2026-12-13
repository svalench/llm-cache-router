from llm_cache_router.providers.base import ProviderConfig
from llm_cache_router.providers.openai import OpenAIProvider
from llm_cache_router.providers.registry import register_provider


class QwenProvider(OpenAIProvider):
    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._base_url = (
            config.base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ).rstrip("/")


register_provider("qwen", QwenProvider)
