import hashlib
import json
from dataclasses import fields, replace

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from prosf.train import Settings

DEFAULTS = {
    "adult": Settings("focus", 4.70548, 0.08009, 0.85, 0.5, 20, 800, ridge=0.00005),
    "credit": Settings(
        "broad", 4.75, 0.0741, 1.08, 0.42, 12, 2400, "quota", 0.0005, 1.0, 0.9, mode="log_delay"
    ),
    "diabetes": Settings(
        "editable", 2.74372, 0.04975, 1.1785, 0.75, 16, 800, "quota", train_tau=1.30639
    ),
    "german": Settings(
        "credit",
        4.5,
        0.066,
        0.0,
        1.0,
        16,
        1800,
        "boundary",
        0.002,
        1.0,
        correction=0.91,
        historical_prior=1.16,
    ),
    "spam": Settings("broad", 2.19252, 0.02056, 1.6, 1.0, 24, 2400, ridge=0.001, rate=0.1),
    "synthetic": Settings(
        "broad",
        1.62,
        0.074,
        1.122,
        0.75,
        8,
        1200,
        "ledger_1024",
        0.001,
        pre_balance=1.08,
        train_tau=0.75,
    ),
}


def row_hash(rows):
    return hashlib.sha256(np.sort(rows).astype("<i8").tobytes()).hexdigest()


def splits(name, labels, seed, folds, folder):
    splitter = StratifiedKFold(10, shuffle=True, random_state=seed)
    for fold, (outer, test) in enumerate(splitter.split(labels, labels)):
        if fold not in folds:
            continue
        training = outer
        config = None
        if folder is not None:
            config = json.loads((folder / f"fold{fold}.json").read_bytes())
            if config["dataset"] != name or config["fold"] != fold:
                raise ValueError("Wrong dataset or fold in configuration")
            if name != "german":
                training, _ = train_test_split(
                    outer, test_size=0.15, random_state=seed + fold, stratify=labels[outer]
                )
            if row_hash(training) != config["train_sha"] or row_hash(test) != config["test_sha"]:
                raise ValueError("Fold mismatch. Check the input data and --seed")
            if name == "spam":
                training = outer
        yield fold, training, test, config


def configuration(name, config, seed, repeats):
    settings = DEFAULTS[name]
    if config is None:
        return settings, None, [(seed + 10 * i, None) for i in range(repeats)]
    if name in ("german", "credit"):
        (entry,) = (e for e in config["entries"] if e["tag"] == "core")
        policies = entry["pure"], entry["mixed"]
        seeds = [(seed + offset, None) for offset in config["offsets"][:repeats]]
        if len(seeds) != repeats:
            raise ValueError("Insufficient repeat seeds in configuration")
    else:
        entry = config
        policies = tuple(entry["policies"][key]["lottery"] for key in ("pure", "mixed"))
        seeds = [
            (seed + 2_711_000 + i * 11_000, seed + 2_101_000 + i * 11_000) for i in range(repeats)
        ]
    record = entry["record"]
    values = {**record, **record["setup"]}
    settings = replace(
        settings, **{f.name: values[f.name] for f in fields(settings) if f.name in values}
    )
    return settings, policies, seeds
