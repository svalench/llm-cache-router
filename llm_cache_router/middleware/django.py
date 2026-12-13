"""Opt-in Django ASGI middleware. Configure settings.LLM_ROUTER with one router per worker."""

from typing import Any

from llm_cache_router import LLMRouter


def get_router() -> LLMRouter:
    from django.conf import settings

    router = getattr(settings, "LLM_ROUTER", None)
    if not isinstance(router, LLMRouter):
        raise ValueError("Set Django settings.LLM_ROUTER to an LLMRouter instance")
    return router


class LLMRouterMiddleware:
    sync_capable = False
    async_capable = True

    def __init__(self, get_response: Any):
        from asgiref.sync import markcoroutinefunction

        self.get_response = get_response
        self.router = get_router()
        markcoroutinefunction(self)

    async def __call__(self, request: Any) -> Any:
        request.llm_router = self.router
        return await self.get_response(request)
