"""Train and evaluate generative models of medical images."""

from __future__ import annotations

import argparse
import json

from .data import SOURCES, download, load
from .train import RUNS, train


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="medgen", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", default="data", help="dataset cache folder")
    shared.add_argument("--models", default="models", help="folder with trained models")
    shared.add_argument("--seed", type=int, default=0)

    commands.add_parser("download", parents=[shared], help="fetch both datasets (40 MB)")
    command = commands.add_parser("train", parents=[shared], help="train one model, or all")
    command.add_argument("model", choices=[*RUNS, "all"])
    command.add_argument("--epochs", type=int)
    command.add_argument("--batch-size", type=int)
    command = commands.add_parser("evaluate", parents=[shared], help="score on the test splits")
    command.add_argument("--out", default="results/metrics.json")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "download":
        for name in SOURCES:
            print(download(name, args.data))
    elif args.command == "train":
        for name in RUNS if args.model == "all" else [args.model]:
            print(f"--- {name}", flush=True)
            data = load(RUNS[name].dataset, args.data)
            train(name, data, args.models, args.epochs, args.batch_size, args.seed)
    elif args.command == "evaluate":
        from .evaluate import evaluate_blood, evaluate_xray, write_metrics

        metrics = {
            "xray": evaluate_xray(load("xray", args.data), args.models),
            "blood": evaluate_blood(load("blood", args.data), args.models, args.seed),
        }
        write_metrics(metrics, args.out)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
