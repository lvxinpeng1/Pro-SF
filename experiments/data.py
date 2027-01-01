from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

FILES = {
    "adult": "adult.zip",
    "credit": "default of credit card clients.xls",
    "diabetes": "diabetes_binary_health_indicators_*.csv",
    "german": "german.data",
    "spam": "spambase.data",
    "synthetic": "PS_*_log.csv",
}

MASKS = {
    "adult": {
        "focus": ("education_num", "hours_per_week", "capital_gain"),
        "editable": ("education_num", "hours_per_week", "capital_gain", "capital_loss"),
    },
    "credit": {
        "broad": (
            "LIMIT_BAL",
            "PAY_0",
            *(f"PAY_{i}" for i in range(2, 7)),
            *(f"PAY_AMT{i}" for i in range(1, 7)),
        ),
    },
    "diabetes": {
        "focus": ("BMI", "PhysActivity", "Fruits", "Veggies"),
        "editable": ("BMI", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"),
    },
    "german": {"credit": tuple(f"attr_{i}" for i in (1, 2, 5, 6, 8, 10, 16))},
    "spam": {
        "focus": tuple(f"f_{i}" for i in range(54)),
        "broad": tuple(f"f_{i}" for i in range(48)),
    },
    "synthetic": {
        "broad": ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")
    },
}


def locate(root, name):
    root = Path(root)
    if root.is_file():
        return root
    folder = root / name.capitalize()
    files = list((folder if folder.is_dir() else root).glob(FILES[name]))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one {FILES[name]} under {root}")
    return files[0]


def load(root, name):
    path = locate(root, name)
    positive, negative = 0, 1
    if name == "adult":
        columns = [
            "age",
            "workclass",
            "fnlwgt",
            "education",
            "education_num",
            "marital_status",
            "occupation",
            "relationship",
            "race",
            "sex",
            "capital_gain",
            "capital_loss",
            "hours_per_week",
            "native_country",
            "income",
        ]
        parts = []
        with ZipFile(path) as archive:
            for member in ("adult.data", "adult.test"):
                with archive.open(member) as stream:
                    parts.append(
                        pd.read_csv(
                            stream, names=columns, skipinitialspace=True, comment="|", na_values="?"
                        )
                    )
        frame = pd.concat(parts, ignore_index=True)
        target = frame.pop("income").str.strip().str.rstrip(".")
        positive, negative = ">50K", "<=50K"
    elif name == "credit":
        frame = pd.read_excel(path, header=1, engine="xlrd")
        frame.columns = frame.columns.str.strip()
        frame = frame.drop(columns="ID")
        target = frame.pop("default payment next month")
    elif name == "diabetes":
        frame = pd.read_csv(path, dtype=np.float32)
        target = frame.pop("Diabetes_binary")
    elif name == "german":
        frame = pd.read_csv(path, sep=r"\s+", names=[f"attr_{i}" for i in range(1, 22)])
        target = frame.pop("attr_21")
        positive, negative = 1, 2
    elif name == "spam":
        frame = pd.read_csv(path, names=[f"f_{i}" for i in range(57)] + ["spam"])
        target = frame.pop("spam")
    elif name == "synthetic":
        columns = [
            "step",
            "type",
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "isFraud",
        ]
        types = dict.fromkeys(columns, np.float32)
        types.update(type="category", isFraud=np.int8, step=np.int16)
        frame = pd.read_csv(path, usecols=columns, dtype=types)
        target = frame.pop("isFraud")
    else:
        raise ValueError(name)
    if not target.isin([positive, negative]).all() or target.nunique() != 2:
        raise ValueError(f"Invalid labels in {path}")
    return frame, (target == positive).to_numpy(dtype=np.int64)


def german_features(frame, loan="term", liquid=True):
    def column(i):
        return frame[f"attr_{i}"]

    def flag(i, *codes):
        return column(i).isin(codes).astype(float)

    duration = column(2).clip(6, 54)
    amount = column(5).clip(1300, 14500)
    if loan == "term":
        duration = np.log(duration)
        amount = np.maximum(amount - 1800, 0.0)
    elif loan == "bands":
        duration = np.digitize(duration, [9, 14, 21, 26, 38])
        amount = np.digitize(amount, [2000, 3100, 5000, 7600])
    elif loan == "sqrt":
        duration = np.maximum(duration - 8, 0)
        amount = np.sqrt(amount)
    else:
        raise ValueError(loan)
    status = column(1).map({"A11": 0, "A12": 1, "A13": 3 if liquid else 2, "A14": 4})
    savings = (
        flag(6, "A63", "A64", "A65")
        if liquid
        else column(6).map({"A61": 0, "A62": 1, "A63": 2, "A64": 3, "A65": 2})
    )
    return pd.DataFrame(
        {
            "attr_1": status,
            "attr_2": duration,
            "attr_3": flag(3, "A34") - flag(3, "A30", "A31"),
            "attr_5": amount,
            "attr_6": savings,
            "attr_7": flag(7, "A74", "A75") - flag(7, "A72"),
            "attr_8": np.maximum(2, column(8)) if liquid else column(8),
            "attr_10": flag(10, "A103") if liquid else flag(10, "A103") - flag(10, "A102"),
            "attr_13": np.maximum(32 - column(13), 0),
            "attr_14": flag(14, "A143"),
            "attr_16": column(16),
            "purpose": flag(4, "A41", "A43") - flag(4, "A40", "A46", "A48"),
            "attr_11": column(11),
            "attr_18": column(18),
            "attr_20": flag(20, "A202"),
            "own": flag(15, "A152"),
            "asset": flag(12, "A121") - flag(12, "A124"),
            "delay": flag(3, "A33"),
            "stable": flag(7, "A74"),
            "borrower": flag(9, "A93"),
            "under26": (column(13) <= 25).astype(float),
            "used": flag(4, "A41"),
            "study": flag(4, "A46", "A48"),
            "job": flag(17, "A174"),
            "renter": flag(15, "A151"),
            "new": flag(4, "A40"),
        }
    )


def standardize(values, train):
    sample = values[train]
    if not np.isfinite(values).all():
        finite = sample[np.isfinite(sample)]
        if not len(finite):
            raise ValueError("No finite training values")
        values = np.where(np.isfinite(values), values, np.median(finite))
        sample = values[train]
    scale = float(sample.std()) or 1.0
    return (values - float(sample.mean())) / scale, scale


def encode(name, frame, train, mask, mode):
    if name == "german":
        frame = german_features(frame)
    numeric = frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    levels = {}
    for col in frame.columns:
        if col not in numeric:
            values = frame[col]
            if values.isna().any():
                values = values.astype("string").fillna("__missing__")
            levels[col] = (values, sorted(values.iloc[train].unique().tolist()))
    width = len(numeric) + sum(len(categories) for _, categories in levels.values())
    x = np.empty((len(frame), width), dtype=np.float32)
    steps = np.zeros(len(numeric))
    for j, key in enumerate(numeric):
        values = frame[key].to_numpy(dtype=np.float64, na_value=np.nan)
        discrete = np.equal(values[train], np.rint(values[train])).all()
        if name == "credit":
            if key.startswith("PAY_") and "AMT" not in key:
                values = (values >= 2).astype(float)
            elif key.startswith(("BILL_AMT", "PAY_AMT", "LIMIT_BAL")):
                values = np.sign(values) * np.log1p(np.abs(values))
                discrete = False
        if name == "diabetes" and mode == "clip":
            if key == "BMI":
                values = values.clip(15, 50)
            elif key in ("MentHlth", "PhysHlth"):
                values = np.digitize(values, [1, 7, 15])
        x[:, j], scale = standardize(values, train)
        if discrete:
            steps[j] = 1 / scale
    j = len(numeric)
    for values, categories in levels.values():
        codes = pd.Categorical(values, categories=categories).codes
        for category in range(len(categories)):
            x[:, j] = codes == category
            j += 1
    if name == "german":
        primary = set(MASKS["german"]["credit"]) | {
            "attr_3",
            "attr_7",
            "attr_13",
            "attr_14",
            "purpose",
        }
        for j, key in enumerate(numeric):
            if key not in primary:
                x[:, j] *= 0.55 * 0.65
    if name == "synthetic":
        if len(levels["type"][1]) != 5:
            raise ValueError("Expected five training transaction types")
        bins = frame["step"].to_numpy(dtype=np.int32) % 24 + 24 * x[:, len(numeric) :].argmax(1)
        freq = np.bincount(bins[train], minlength=120)
        x[:, 0], _ = standardize(np.log(freq[bins] + 0.5), train)
    if name == "diabetes" and mask == "extended":
        columns = [v for v in numeric if v not in ("Age", "Sex")]
    else:
        columns = MASKS[name][mask]
    ids = [numeric.index(col) for col in columns]
    return x, ids, steps[ids]


def negative_bags(frame, y, seed, bags=3):
    negatives = np.flatnonzero(y == 0)
    missing = int(y.sum()) - len(negatives)
    original = np.arange(len(y))
    if missing <= 0:
        return original[None]
    if not len(negatives):
        raise ValueError("No negative training samples")
    if len(negatives) == 1:
        return np.r_[original, np.repeat(negatives, missing)][None]
    features = german_features(frame)
    scores = np.empty(len(y))
    splitter = StratifiedKFold(min(5, len(negatives)), shuffle=True, random_state=seed + 772)
    for k, (fit, hold) in enumerate(splitter.split(original, y)):
        x = np.column_stack(
            [standardize(col.to_numpy(dtype=float), fit)[0] for _, col in features.items()]
        ).astype(np.float32)
        pool = fit[y[fit] == 0]
        additional = max(0, len(fit) - 2 * len(pool))
        ensemble = []
        for j in range(4):
            rng = np.random.default_rng(seed + 9012 + k + 1009 * j)
            draw = np.r_[fit, rng.choice(pool, additional, replace=True)]
            clf = LogisticRegression(C=0.055, max_iter=400, tol=1.0e-6).fit(x[draw], y[draw])
            ensemble.append(clf.decision_function(x[hold]))
        scores[hold] = np.mean(ensemble, axis=0)
    weights = 0.08 + np.exp(-np.abs(scores[negatives]))
    weights /= weights.sum()
    draws = []
    for i in range(bags):
        rng = np.random.default_rng(seed + 3881 + 1009 * i)
        perm = rng.permutation(len(negatives))
        points = (np.arange(missing) + rng.random()) / missing
        cdf = np.cumsum(weights[perm])
        cdf[-1] = 1.0
        chosen = negatives[perm[np.searchsorted(cdf, points)]]
        draws.append(np.r_[original, rng.permutation(chosen)])
    return np.stack(draws)
