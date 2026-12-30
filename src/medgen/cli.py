"""Train, evaluate and sample generative models of medical images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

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
    command = commands.add_parser("figures", parents=[shared], help="draw the README figures")
    command.add_argument("--metrics", default="results/metrics.json")
    command.add_argument("--out", default="results/figures")
    command = commands.add_parser("sample", parents=[shared], help="generate blood cells")
    command.add_argument("cell", choices=SOURCES["blood"].classes)
    command.add_argument("-n", type=int, default=16)
    command.add_argument("--out", help="output PNG (default: <cell>.png)")
    return parser


def _sample(args) -> None:
    from PIL import Image

    from .figures import tile
    from .store import load_model

    if args.n < 1:
        raise SystemExit("-n must be at least 1")
    gan = load_model("blood-gan", args.models)
    noise = np.random.default_rng(args.seed).standard_normal((args.n, gan.noise_dim))
    images = gan.generate(np.full(args.n, SOURCES["blood"].classes.index(args.cell)), noise)
    sheet = Image.fromarray(tile(images, columns=min(args.n, 8)))
    path = Path(args.out or f"{args.cell.replace(' ', '_')}.png")
    sheet.resize((sheet.width * 4, sheet.height * 4), Image.NEAREST).save(path)
    print(f"wrote {path}")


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
    elif args.command == "figures":
        from .figures import make_all

        metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
        xray, blood = load("xray", args.data), load("blood", args.data)
        make_all(xray, blood, metrics, args.models, args.out, args.seed)
        print(f"wrote figures to {args.out}")
    else:
        _sample(args)


if __name__ == "__main__":
    main()
