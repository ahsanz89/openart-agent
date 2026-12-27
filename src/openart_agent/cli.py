import argparse
import logging
import sys
from pathlib import Path

from .config import Settings
from .schemas import GenerationRequest, GenerationType, JobStatus


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="openart-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the REST API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("models", help="list models and whether each can run here")
    fetch = sub.add_parser("download", help="fetch a model and the safety models before serving")
    fetch.add_argument("model")
    paint = sub.add_parser("paint", help="make one painting from the command line")
    paint.add_argument("photos", nargs="+", type=Path)
    paint.add_argument("--style", default="classic_oil")
    paint.add_argument("--pose")
    paint.add_argument("--subjects", default="", help="comma-separated labels, one per photo")
    paint.add_argument("--background", default="auto")
    paint.add_argument("--model")
    paint.add_argument("--seed", type=int)
    paint.add_argument("--resolution", default="standard", choices=["draft", "standard", "high"])
    paint.add_argument("--adults-confirmed", action="store_true")
    paint.add_argument("-o", "--output", type=Path, default=Path("painting.png"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    settings = Settings()

    if args.command == "serve":
        import uvicorn

        from .api import create_app

        if args.host not in {"127.0.0.1", "localhost", "::1"} and not settings.api_key_set:
            print("Set OPENART_API_KEYS before listening on a public address.", file=sys.stderr)
            return 2
        uvicorn.run(create_app(settings), host=args.host, port=args.port)
        return 0

    from .agent import Agent

    agent = Agent(settings)
    if args.command == "models":
        for spec in agent.library.models.values():
            state = agent.registry.get(spec.id).health()
            print(f"{'ready ' if state.ok else 'no    '} {spec.id:32} {spec.license:12} {state.detail}")
        return 0

    if args.command == "download":
        provider = agent.registry.get(args.model) if args.model in agent.library.models else None
        if not hasattr(provider, "download"):
            print(f"'{args.model}' is not a model that can be downloaded.", file=sys.stderr)
            return 2
        provider.download()
        print("Safety models:", "ready" if agent.safety.active else "not available")
        print("Face counting:", "ready" if agent.quality.counts_faces else "not available")
        print(f"{args.model} is ready.")
        return 0

    request = GenerationRequest(
        type=GenerationType.COMPOSITION if args.pose else GenerationType.SINGLE,
        style=args.style,
        pose=args.pose,
        background=args.background,
        model=args.model,
        seed=args.seed,
        resolution=args.resolution,
        subjects=[s for s in args.subjects.split(",") if s],
        adults_confirmed=args.adults_confirmed,
    )
    job, _ = agent.submit(request, [p.read_bytes() for p in args.photos])
    agent.run(job.id)
    job = agent.store.get(job.id)
    if job.status is not JobStatus.COMPLETED:
        print(f"{job.status}: {job.error_message}", file=sys.stderr)
        return 1
    args.output.write_bytes(agent.store.result_path(job.id).read_bytes())
    agent.store.delete(job.id)
    print(f"Saved {args.output} ({job.model_id}, seed {job.seed}, {job.generation_seconds}s)")
    for note in job.warnings:
        print("Note:", note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
