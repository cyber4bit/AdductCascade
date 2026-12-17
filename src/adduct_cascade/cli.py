"""Local command-line entry points. Paths are supplied by the caller."""

import argparse
import json
from pathlib import Path

import torch
from .demo import write_demo
from .evaluate import evaluate
from .inputs import PeakVectors, read_records
from .pipeline import Classifier, train


def main():
    ap = argparse.ArgumentParser(prog="adduct-cascade")
    tools = ap.add_subparsers(dest="command", required=True)
    demo = tools.add_parser("demo", help="write simulated inputs and a toy vocabulary")
    demo.add_argument("directory")
    train_cmd = tools.add_parser("train", help="train and calibrate one configuration")
    for cmd in [demo, train_cmd]:
        cmd.add_argument("--task", choices=["POS4", "POS7", "NEG"], default="POS7")
    train_cmd.add_argument("--mode", choices=["2D", "4D"], default="4D")
    train_cmd.add_argument("--arm", choices=["A", "B"])
    train_cmd.add_argument("--seed", type=int, default=42)
    train_cmd.add_argument("--train", required=True)
    train_cmd.add_argument("--validation", required=True)
    train_cmd.add_argument("--augment", type=int, help="POS7 examples to add (study default 3000)")
    train_cmd.add_argument(
        "--short", action="store_true", help="3 boosting rounds and 1 neural epoch"
    )
    pred = tools.add_parser("predict", help="apply a trusted local model to JSON Lines")
    for cmd in [train_cmd, pred]:
        cmd.add_argument("--vectors", required=True)
        cmd.add_argument("--model", required=True)
        cmd.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        cmd.add_argument("--threads", type=int, default=1)
    pred.add_argument("--input", required=True)
    pred.add_argument("--output", required=True)
    pred.add_argument("--rt-map", nargs=2, type=float, metavar=("SLOPE", "INTERCEPT"))
    pred.add_argument(
        "--joint", action="store_true", help="POS7 4D, one or more preassembled windows"
    )
    pred.add_argument("--adjust", choices=["fixed", "group", "full"], default="fixed")
    pred.add_argument(
        "--lr", action="store_true", help="low-resolution input flag disables prior adjustment"
    )
    pred.add_argument(
        "--closed", action="store_true", help="disable rejection on known negative ions"
    )
    pred.add_argument("--evaluate", action="store_true", help="include scores for labeled rows")
    pred.add_argument("--draws", type=int, default=499, help="single-feature bootstrap draws")
    args = ap.parse_args()
    if args.command == "demo":
        write_demo(args.directory, args.task)
        return
    torch.set_num_threads(args.threads)
    encoder = PeakVectors.load(args.vectors)
    if args.command == "train":
        clf = train(
            read_records(args.train),
            read_records(args.validation),
            encoder,
            args.task,
            args.mode,
            args.arm,
            args.seed,
            device=args.device,
            augment=args.augment,
            short=args.short,
            threads=args.threads,
        )
        clf.save(args.model)
    else:
        clf = Classifier.load(args.model, device=args.device, threads=args.threads)
        rows = read_records(args.input)
        result = clf.predict(
            rows,
            encoder,
            rt_map=args.rt_map,
            joint=args.joint,
            adjustment=args.adjust,
            low_resolution=args.lr,
            reject=not args.closed,
        )
        if args.evaluate:
            result["evaluation"] = evaluate(rows, result, draws=args.draws, joint=args.joint)
        Path(args.output).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
