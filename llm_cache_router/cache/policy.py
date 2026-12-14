"""Limit failure handling to known transient cache transport errors."""

import httpx


def transient(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, httpx.TimeoutException, httpx.NetworkError)):
        return True
    try:
        from redis import exceptions as redis_errors
    except ImportError:
        pass
    else:
        if isinstance(exc, (redis_errors.AuthenticationError, redis_errors.AuthorizationError)):
            return False
        if isinstance(exc, (redis_errors.ConnectionError, redis_errors.TimeoutError)):
            return True
    try:
        from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
    except ImportError:
        return False
    if isinstance(exc, ResponseHandlingException):
        return isinstance(exc.source, (httpx.NetworkError, httpx.TimeoutException))
    return isinstance(exc, UnexpectedResponse) and exc.status_code in {429, 500, 502, 503, 504}
