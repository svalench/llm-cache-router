from __future__ import annotations

import asyncio

import pytest

from llm_cache_router.providers.base import ProviderError
from llm_cache_router.retry import RetryConfig, with_retry


@pytest.mark.asyncio
async def test_retry_succeeds_on_second_attempt() -> None:
    call_count = 0

    async def flaky() -> str:
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            raise Exception("temporary error")
        return "ok"

    result = await with_retry(flaky, RetryConfig(attempts=3, base_delay_sec=0.01, jitter=False))
    assert result == "ok"
    assert call_count == 2


@pytest.mark.asyncio
async def test_retry_raises_after_exhaustion() -> None:
    async def always_fail() -> str:
        raise Exception("permanent error")

    with pytest.raises(Exception, match="permanent error"):
        await with_retry(always_fail, RetryConfig(attempts=3, base_delay_sec=0.01, jitter=False))


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
@pytest.mark.asyncio
async def test_no_retry_on_permanent_4xx_provider_error(status_code: int) -> None:
    call_count = 0

    async def bad_request() -> str:
        nonlocal call_count
        call_count += 1
        raise ProviderError(f"http {status_code}", status_code=status_code)

    with pytest.raises(ProviderError) as exc_info:
        await with_retry(bad_request, RetryConfig(attempts=3, base_delay_sec=0.01, jitter=False))

    assert exc_info.value.status_code == status_code
    assert call_count == 1


@pytest.mark.parametrize("status_code", [408, 429, 500, 502, 503, 504])
@pytest.mark.asyncio
async def test_retries_transient_status_codes_on_provider_error(status_code: int) -> None:
    call_count = 0

    async def transient_then_ok() -> str:
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            raise ProviderError(f"http {status_code}", status_code=status_code)
        return "recovered"

    result = await with_retry(
        transient_then_ok, RetryConfig(attempts=3, base_delay_sec=0.001, jitter=False)
    )
    assert result == "recovered"
    assert call_count == 2


@pytest.mark.asyncio
async def test_retry_respects_retry_after_capped_by_max_delay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        recorded_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    attempts = 0

    async def rate_limited() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ProviderError("rate limited", status_code=429, retry_after=1.5)
        if attempts == 2:
            raise ProviderError("rate limited", status_code=429, retry_after=99.0)
        return "ok"

    result = await with_retry(
        rate_limited,
        RetryConfig(attempts=3, base_delay_sec=0.1, max_delay_sec=5.0, jitter=False),
    )
    assert result == "ok"
    assert recorded_delays == [1.5, 5.0]


@pytest.mark.asyncio
async def test_non_retryable_provider_error_fails_fast() -> None:
    call_count = 0

    async def blocked() -> str:
        nonlocal call_count
        call_count += 1
        raise ProviderError("safety block", retryable=False)

    with pytest.raises(ProviderError, match="safety block"):
        await with_retry(blocked, RetryConfig(attempts=3, base_delay_sec=0.01, jitter=False))

    assert call_count == 1
