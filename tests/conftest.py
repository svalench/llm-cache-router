from __future__ import annotations

import socket
import sys
import threading
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock

import pytest

from llm_cache_router.pricing.manager import get_pricing_manager


def _is_loopback_address(address: object) -> bool:
    return isinstance(address, tuple) and len(address) >= 2 and address[0] in ("127.0.0.1", "::1")


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests must use fake clients/MockTransport, never live services."""
    original_connect = socket.socket.connect
    self_pipe_scope = threading.local()

    def blocked_connect(sock: socket.socket, address: object) -> None:
        if getattr(self_pipe_scope, "active", False) and _is_loopback_address(address):
            original_connect(sock, address)
            return
        pytest.fail("Network access is disabled in unit tests; use a fake client or MockTransport")

    def blocked(*args: object, **kwargs: object) -> None:
        pytest.fail("Network access is disabled in unit tests; use a fake client or MockTransport")

    def wrap_make_self_pipe(original: Callable[[Any], None]) -> Callable[[Any], None]:
        def _wrapped(loop: Any) -> None:
            prev = getattr(self_pipe_scope, "active", False)
            self_pipe_scope.active = True
            try:
                original(loop)
            finally:
                self_pipe_scope.active = prev

        return _wrapped

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)

    if sys.platform == "win32":
        import asyncio.proactor_events
        import asyncio.selector_events

        monkeypatch.setattr(
            asyncio.proactor_events.BaseProactorEventLoop,
            "_make_self_pipe",
            wrap_make_self_pipe(asyncio.proactor_events.BaseProactorEventLoop._make_self_pipe),
        )
        monkeypatch.setattr(
            asyncio.selector_events.BaseSelectorEventLoop,
            "_make_self_pipe",
            wrap_make_self_pipe(asyncio.selector_events.BaseSelectorEventLoop._make_self_pipe),
        )


@pytest.fixture(autouse=True)
def bundled_pricing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Router tests share this singleton. Dedicated PricingManager tests create
    # their own instances, so refresh/TTL/error behavior remains under test.
    monkeypatch.setattr(get_pricing_manager(), "ensure_fresh", AsyncMock())
