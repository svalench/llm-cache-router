"""Loopback HTTP load check for an installed gateway. Uses no external models."""

import asyncio
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import httpx
import yaml


class Server(ThreadingHTTPServer):
    request_queue_size = 128


class Provider(BaseHTTPRequestHandler):
    calls = 0
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/chat/completions"
        with Provider.lock:
            Provider.calls += 1
            reply = f"{data['model']}-{Provider.calls}"
        time.sleep(0.015)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {
                    "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 9},
                }
            ).encode()
        )


async def exercise():
    samples = []
    received = {}
    hits = 0
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8898", trust_env=False, timeout=10
    ) as client:
        for _ in range(150):
            try:
                if (await client.get("/health")).is_success:
                    break
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.1)
        else:
            raise RuntimeError("Gateway failed to start")

        async def send(i):
            nonlocal hits
            question = i % 10
            tenant = i // 50 % 2
            user = i // 10 % 5
            tag = (tenant, user, question)
            model = "big" if question % 2 else "small"
            prompt = ("Implement a parser " if question % 2 else "Translate a title ") + str(
                question
            )
            start = time.perf_counter()
            result = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer test{tenant}"},
                json={
                    "model": "auto",
                    "user": str(user),
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            samples.append(1000 * (time.perf_counter() - start))
            result.raise_for_status()
            body = result.json()
            assert body["model"] == model
            val = body["choices"][0]["message"]["content"]
            assert received.setdefault(tag, val) == val
            hits += int(result.headers["x-cache"] == "HIT")

        for group in range(0, 1000, 40):
            await asyncio.gather(*(send(i) for i in range(group, group + 40)))
    assert len(set(received.values())) == len(received) == Provider.calls == 100 and hits == 900
    print(
        json.dumps(
            {
                "requests": len(samples),
                "max_concurrent": 40,
                "provider_calls": Provider.calls,
                "hits": hits,
                "median_ms": round(median(samples), 2),
                "p95_ms": round(sorted(samples)[949], 2),
            }
        )
    )


def main():
    with TemporaryDirectory() as work, Server(("127.0.0.1", 0), Provider) as server:
        config = {
            "keys": {"tenantA": "test0", "tenantB": "test1"},
            "strategy": "smart",
            "providers": {
                "openai_compatible": {
                    "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                    "models": ["small", "big"],
                }
            },
        }
        Path(work, "router.yaml").write_text(yaml.safe_dump(config))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        gateway = subprocess.Popen(
            [sys.executable, "-I", "-m", "llm_cache_router.cli", "serve", "--port", "8898"],
            cwd=work,
            stdout=subprocess.DEVNULL,
        )
        try:
            asyncio.run(exercise())
        finally:
            gateway.terminate()
            gateway.wait(timeout=10)
            server.shutdown()


if __name__ == "__main__":
    main()
