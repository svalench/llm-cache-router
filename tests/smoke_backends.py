"""Run against ephemeral Redis and Qdrant servers with python -m tests.smoke_backends.

Requires docker, redis-server, and the redis and qdrant extras. Uses only loopback ports.
"""

import asyncio
import socket
import subprocess
import time
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx

from llm_cache_router import CacheConfig, LLMResponse
from llm_cache_router.cache.qdrant import QdrantSemanticCache
from llm_cache_router.cache.redis import RedisSemanticCache


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def msg(i):
    return [{"role": "user", "content": f"Question number {i}"}]


def answer(i):
    return LLMResponse(content=str(i), model_used="m", provider_used="fixture")


async def exercise(cls, config):
    first = cls(config)
    second = cls(config)
    try:
        for i in range(2):
            await first.set(msg(i), answer(i), model="m", scope="one")
        hit, _ = await second.get(msg(1), model="m", scope="one")
        assert hit and hit.response.content == "1"
        assert not (await second.get(msg(1), model="m", scope="two"))[0]
        assert not (await second.get(msg(1), model="another", scope="one"))[0]
        await first.set(msg(2), answer(2), model="m", scope="one")
        assert not (await second.get(msg(0), model="m", scope="one"))[0]
        assert await second.invalidate(model="m") == 2
        await first.set(msg(4), answer(4))
        await asyncio.sleep(2.1)
        assert not (await second.get(msg(4)))[0]
        await second.clear()
        await second.set(msg(5), answer(5))
        assert (await first.get(msg(5)))[0]
        await first.set(msg(6), answer(6))
        await first.set(msg(7), answer(7))
        assert not (await first.get(msg(5)))[0]
        print(cls.__name__, "exact" if config.exact_match else "semantic", "PASS", flush=True)
    finally:
        await first.close()
        await second.close()


async def cold_start(url):
    cfg = CacheConfig(exact_match=True, qdrant_url=url, qdrant_collection="qa" + uuid4().hex)
    clients = [QdrantSemanticCache(cfg) for _ in range(4)]
    try:
        results = await asyncio.gather(
            *(client.set(msg(i), answer(i)) for i, client in enumerate(clients)),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, Exception):
                raise result
        for i in range(len(clients)):
            hit, _ = await clients[0].get(msg(i))
            assert hit and hit.response.content == str(i)
        print("Qdrant concurrent startup PASS")
    finally:
        await asyncio.gather(*(client.close() for client in clients))


async def check(port, url):
    jobs = [cold_start(url)]
    for exact in (True, False):
        for cls in (RedisSemanticCache, QdrantSemanticCache):
            name = "qa" + uuid4().hex
            config = CacheConfig(
                exact_match=exact,
                embedding_model="hash",
                threshold=0.999,
                ttl=2,
                max_entries=2,
                redis_url=f"redis://127.0.0.1:{port}/0",
                redis_namespace=name,
                qdrant_url=url,
                qdrant_collection=name,
            )
            jobs.append(exercise(cls, config))
    results = await asyncio.gather(*jobs, return_exceptions=True)
    failures = [exc for exc in results if isinstance(exc, Exception)]
    if failures:
        raise ExceptionGroup("Backend regressions", failures)


def main():
    with ExitStack() as cleanup:
        folder = cleanup.enter_context(TemporaryDirectory())
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            redis_port = sock.getsockname()[1]
        redis = subprocess.Popen(
            [
                "redis-server",
                "--bind",
                "127.0.0.1",
                "--port",
                str(redis_port),
                "--save",
                "",
                "--appendonly",
                "no",
            ],
            cwd=folder,
            stdout=subprocess.DEVNULL,
        )
        cleanup.callback(redis.wait, timeout=10)
        cleanup.callback(redis.terminate)
        container = docker(
            "run",
            "--rm",
            "-d",
            "-p",
            "127.0.0.1::6333",
            "-e",
            "QDRANT__TELEMETRY_DISABLED=true",
            "qdrant/qdrant:v1.19.1",
        )
        cleanup.callback(docker, "stop", "--time", "3", container)
        url = "http://" + docker("port", container, "6333/tcp")
        with httpx.Client(timeout=1, trust_env=False) as client:
            for _ in range(100):
                try:
                    if client.get(url + "/readyz").is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("Qdrant failed to start")
        assert redis.poll() is None
        asyncio.run(check(redis_port, url))


if __name__ == "__main__":
    main()
