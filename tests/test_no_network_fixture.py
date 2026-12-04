from __future__ import annotations

import asyncio
import socket

import pytest


def test_asyncio_event_loop_initializes_under_no_network() -> None:
    loop = asyncio.new_event_loop()
    try:
        assert loop.run_until_complete(asyncio.sleep(0, result="ok")) == "ok"
    finally:
        loop.close()


@pytest.mark.asyncio
async def test_async_pytest_execution_succeeds_under_no_network() -> None:
    await asyncio.sleep(0)
    assert True


def test_external_network_connect_remains_blocked() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(pytest.fail.Exception, match="Network access is disabled"):
            sock.connect(("93.184.216.34", 443))
    finally:
        sock.close()


def test_loopback_tcp_connect_and_connect_ex_remain_blocked() -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    _, port = listener.getsockname()

    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(pytest.fail.Exception, match="Network access is disabled"):
            client.connect(("127.0.0.1", port))
        with pytest.raises(pytest.fail.Exception, match="Network access is disabled"):
            client.connect_ex(("127.0.0.1", port))
    finally:
        client.close()
        listener.close()


def test_dns_resolution_remains_blocked() -> None:
    with pytest.raises(pytest.fail.Exception, match="Network access is disabled"):
        socket.getaddrinfo("example.com", 443)
    with pytest.raises(pytest.fail.Exception, match="Network access is disabled"):
        socket.getaddrinfo("localhost", 6379)
