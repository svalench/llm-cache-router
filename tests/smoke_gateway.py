"""Installed wheel smoke: python -I tests/smoke_gateway.py (requires gateway, redis, openai, redis-server)."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import yaml
from openai import AsyncOpenAI


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class MockLLM(BaseHTTPRequestHandler):
    calls = []

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.calls.append(req["model"])
        time.sleep(0.10)
        self.send_response(200)
        usage = {"prompt_tokens": 15, "completion_tokens": 2}
        if req.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for item in [
                {"choices": [{"delta": {"content": "streamed"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "usage": usage},
            ]:
                self.wfile.write(f"data: {json.dumps(item)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {"choices": [{"message": {"content": "fixture"}}], "usage": usage}
                ).encode()
            )


def stop(process):
    process.terminate()
    process.wait(timeout=10)


async def exercise(base):
    async with AsyncOpenAI(
        base_url=base + "/v1",
        api_key="test-a",
        max_retries=0,
        http_client=httpx.AsyncClient(trust_env=False),
    ) as client:
        assert {m.id for m in (await client.models.list()).data} == {"auto", "small", "large"}

        async def call(user="u", **extra):
            return await client.chat.completions.create(
                model="auto",
                messages=[{"role": "user", "content": "Translate a title"}],
                user=user,
                **extra,
            )

        results = await asyncio.gather(*(call() for _ in range(20)))
        assert all(
            r.model == "small" and r.choices[0].message.content == "fixture" for r in results
        )
        assert MockLLM.calls == ["small"], MockLLM.calls
        await call()
        assert len(MockLLM.calls) == 1
        await call(user="other")
        await call(temperature=0.5)
        await call(max_tokens=12)
        assert len(MockLLM.calls) == 4
        stream = await client.chat.completions.create(
            model="auto",
            messages=[{"role": "user", "content": "Implement a parser"}],
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks = [c async for c in stream]
        assert chunks[-1].usage.total_tokens == 17
        assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "streamed"
        assert MockLLM.calls[-1] == "large"
    print(
        "OpenAI client, real HTTP, smart routes, 20:1 coalescing, Redis hits, user isolation, parameter changes, SSE and usage passed"
    )


def main():
    with ExitStack() as stack:
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        upstream = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), MockLLM))
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        stack.callback(upstream.shutdown)
        redis_port = port()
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
        stack.callback(stop, redis)
        gateway_port = port()
        base = f"http://127.0.0.1:{gateway_port}"
        cfg = {
            "keys": {"tenant": "test-a"},
            "providers": {
                "openai_compatible": {
                    "base_url": f"http://127.0.0.1:{upstream.server_port}/v1",
                    "models": ["small", "large"],
                }
            },
            "strategy": "smart",
            "cache": {
                "backend": "redis",
                "redis_url": f"redis://127.0.0.1:{redis_port}/0",
                "exact_match": True,
            },
        }
        (folder / "router.yaml").write_text(yaml.safe_dump(cfg))
        env = {**os.environ, "NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1"}
        gateway = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-m",
                "llm_cache_router.cli",
                "serve",
                "--port",
                str(gateway_port),
            ],
            cwd=folder,
            env=env,
            stdout=subprocess.DEVNULL,
        )
        stack.callback(stop, gateway)
        with httpx.Client(trust_env=False, timeout=2) as client:
            for _ in range(150):
                assert gateway.poll() is None and redis.poll() is None
                try:
                    if client.get(base + "/health").status_code == 200:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(0.1)
            assert client.get(base + "/v1/models").status_code == 401
        asyncio.run(exercise(base))


if __name__ == "__main__":
    main()
