from __future__ import annotations

import argparse
import asyncio
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="llm-cache-router")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run an offline stub-provider cache demo (no API key)")
    commands.add_parser("pricing-sync", help="Fetch remote pricing and update bundled pricing.json")
    from llm_cache_router.evaluation import DEFAULT_ENCODER

    evaluate = commands.add_parser(
        "evaluate", help="Replay labeled JSONL locally against isolated caches"
    )
    evaluate.add_argument("--input", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--thresholds", default="0.90,0.92,0.95")
    evaluate.add_argument("--encoder", default=DEFAULT_ENCODER)
    evaluate.add_argument("--exact-only", action="store_true")
    serve = commands.add_parser("serve", help="Serve the OpenAI-compatible chat gateway")
    serve.add_argument("--config", type=Path, default=Path("router.yaml"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()

    if args.command == "evaluate":
        import json
        import os

        # Keep native CPU thread pools bounded during serial, offline replay.
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from llm_cache_router.evaluation import evaluate_file

        try:
            if args.output and (
                args.output.resolve() == args.input.resolve()
                or (args.output.exists() and args.output.samefile(args.input))
            ):
                raise ValueError("Choose an output path distinct from the input")
            thresholds = [] if args.exact_only else [float(x) for x in args.thresholds.split(",")]
            report = asyncio.run(evaluate_file(args.input, thresholds, args.encoder))
            encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
            if args.output:
                args.output.write_text(encoded + "\n", encoding="utf-8")
            else:
                print(encoded)
        except (ValueError, RuntimeError, OSError) as exc:
            parser.error(str(exc))
    elif args.command == "serve":
        try:
            import uvicorn

            from llm_cache_router.gateway import create_app, load_config
        except ImportError:
            parser.error("Install llm-cache-router[gateway]")
        try:
            app = create_app(load_config(args.config))
        except Exception as exc:
            # Validation errors can contain credential-bearing configuration.
            parser.error(
                f"Cannot load {args.config} ({type(exc).__name__}). Check provider, key and environment settings."
            )
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.command == "demo":
        from llm_cache_router.demo import main as demo_main

        demo_main()
    elif args.command == "pricing-sync":
        from llm_cache_router.pricing.manager import get_pricing_manager

        try:
            asyncio.run(get_pricing_manager().sync_and_save())
        except (RuntimeError, OSError) as exc:
            parser.error(str(exc))
        print("pricing.json synced successfully")


if __name__ == "__main__":
    main()
