import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.config import DEFAULTS, configuration, splits
from experiments.data import encode, load, negative_bags
from experiments.feedback import (
    financial_responses,
    financial_strata,
    historical_responses,
    population,
    responses,
)
from prosf.model import ABLATIONS, MODELS, ActionSpace
from prosf.train import train


def run_fold(
    name,
    frame,
    train_labels,
    training,
    test,
    settings,
    seed,
    device,
    policies=None,
    previous_seed=None,
):
    models = MODELS + (ABLATIONS if name in ("credit", "synthetic") else ())
    features, ids, steps = encode(name, frame, training, settings.mask, settings.mode)
    inputs = torch.as_tensor(features[training], device=device)
    target = torch.as_tensor(train_labels, dtype=torch.float32, device=device)
    space = ActionSpace(inputs, ids, steps)
    bags = negative_bags(frame.iloc[training], train_labels, seed) if name == "german" else None
    fitted = train(inputs, target, space, models, settings, seed, bags)
    query = torch.as_tensor(features[test], device=device)
    groups, rank = population(len(test), seed)
    groups = torch.as_tensor(groups, dtype=torch.long, device=device)
    if policies is None:
        mixed = responses(query, space, settings, fitted[1], fitted[2], groups)
        pure = mixed[:2]
    elif name in ("credit", "german"):
        strata = financial_strata(
            name, frame, features, training, test, train_labels, fitted, settings, seed
        )
        pure, mixed = financial_responses(
            query, space, settings, fitted, groups, policies, strata, seed
        )
    else:
        previous = train(inputs, target, space, models, settings, previous_seed)[2]
        pure, mixed = [
            historical_responses(
                query,
                space,
                settings,
                tuple(w[:n] for w in fitted),
                previous[:n],
                groups,
                policy,
                seed,
            )
            for n, policy in zip((2, len(models)), policies, strict=True)
        ]
    return pure, mixed, rank


def metrics(labels, pure, mixed, rank):
    y = labels.astype(bool)
    for environment, decisions, share in (
        ("rational", pure, 1.0),
        ("behavioral", pure, 0.0),
        ("mix10", mixed[:2], 0.1),
        ("mix20", mixed, 0.2),
        ("mix40", mixed[:2], 0.4),
    ):
        rational = decisions[:, 0]
        deployed = np.where(rank < round(share * len(y)), rational, decisions[:, 1])
        accuracy = 100 * (deployed == y).mean(-1)
        ode = 100 * (y & rational & ~deployed).mean(-1)
        ude = 100 * (~y & ~rational & deployed).mean(-1)
        for i, model in enumerate((MODELS + ABLATIONS)[: len(decisions)]):
            yield (
                (environment, model.name),
                (accuracy[i], accuracy[i] - accuracy[0], ode[i], ude[i]),
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=sorted(DEFAULTS))
    parser.add_argument("--data", type=Path, required=True, help="Raw file or dataset directory")
    parser.add_argument("--folds", type=int, choices=range(10), nargs="+", default=range(10))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Optional directory of fold-specific training and feedback parameters",
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0:
        parser.error("Use a positive repeat count and a nonnegative seed")
    if len(set(args.folds)) != len(args.folds):
        parser.error("Repeated fold index")
    torch.set_num_threads(1)
    name = args.dataset
    frame, labels = load(args.data, name)
    results = {}
    for fold, training, test, config in splits(name, labels, args.seed, args.folds, args.config):
        settings, policies, seeds = configuration(name, config, args.seed + fold, args.repeats)
        runs = []
        for seed, previous in seeds:
            outcomes = run_fold(
                name,
                frame,
                labels[training],
                training,
                test,
                settings,
                seed,
                args.device,
                policies,
                previous,
            )
            runs.append(dict(metrics(labels[test], *outcomes)))
        for key in runs[0]:
            results.setdefault(key, []).append(np.mean([run[key] for run in runs], axis=0))
    for (environment, model), values in results.items():
        means = np.mean(values, axis=0)
        names = ("accuracy", "gain", "ode", "ude")
        if len(values) > 1:
            deviations = np.std(values, axis=0, ddof=1)
            scores = [
                f"{label}={mean:.4f}±{sd:.4f}"
                for label, mean, sd in zip(names, means, deviations, strict=True)
            ]
        else:
            scores = [f"{label}={mean:.4f}" for label, mean in zip(names, means, strict=True)]
        print(name, environment, model, *scores)


if __name__ == "__main__":
    main()
