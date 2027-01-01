from dataclasses import replace

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments.data import german_features
from prosf.model import BEHAVIOR_GROUPS, MODELS, prospect, rational


def population(size, seed):
    rng = np.random.default_rng(seed + 300)
    return rng.integers(0, len(BEHAVIOR_GROUPS), size, dtype=np.int8), rng.permutation(size)


def responses(x, space, settings, history, weights, groups, uniform=None, tau=0.0):
    batch = max(1, min(65536, 12000000 // ((settings.grid + 1) * len(space.ids) * len(weights))))
    decisions = []
    for start in range(0, len(x), batch):
        part = slice(start, start + batch)
        _, cost, logits, valid, accepted = space.candidates(x[part], history, settings, weights)
        loss, gamma = x.new_tensor(BEHAVIOR_GROUPS)[groups[part]].split(1, 1)
        u = rational(logits, cost, settings.lam)
        v = prospect(logits, cost, settings.lam, MODELS[1], loss, gamma)
        r = u.masked_fill(~valid, -torch.inf).argmax(-1, keepdim=True)
        if tau == 0:
            b = v.masked_fill(~valid, -torch.inf).argmax(-1, keepdim=True)
        else:
            cdf = torch.softmax((tau * v).masked_fill(~valid, -torch.inf), -1).double().cumsum(-1)
            cdf = cdf / cdf[..., -1:]
            draws = x.new_tensor(uniform[part]).view(1, -1, 1).clamp_max(1.0 - 1.0e-7)
            b = (cdf <= draws).sum(-1, keepdim=True)
        indices = torch.cat((r, b), dim=-1)
        decisions.append(accepted.gather(-1, indices).transpose(1, 2))
    return torch.cat(decisions, -1).cpu().numpy()


def select_codes(probabilities, uniform):
    weights = np.asarray(probabilities, dtype=float)
    if not np.all(weights > 0) or not np.isclose(weights.sum(), 1.0, atol=1.0e-6, rtol=0.0):
        raise ValueError("Invalid feedback probabilities")
    cumulative = (weights / weights.sum()).cumsum()
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, uniform, side="right")


def historical_responses(x, space, settings, fitted, previous, groups, policy, seed):
    initial, history, weights = fitted
    if len(policy["groups"]) == 1:
        strata = torch.zeros(len(x), dtype=torch.long, device=x.device)
    elif policy["strata"] == "transaction":
        strata = x[:, -5:].argmax(1)
    elif policy["strata"] == "initial":
        logits = x.double() @ initial[0, :-1].double() + initial[0, -1].double()
        strata = (5 * logits.sigmoid()).floor().long().clamp(0, 4)
    else:
        raise ValueError("Invalid history strata")
    strata = strata.cpu().numpy()
    profiles = {}
    assignment = np.full(len(x), -1, dtype=int)
    for k, options in enumerate(policy["groups"]):
        rng = np.random.default_rng(seed + 928873 + k * 103)
        rows = rng.permutation(np.flatnonzero(strata == k))
        if not len(rows):
            continue
        for item in options:
            if profiles.setdefault(item["code"], item["choice"]) != item["choice"]:
                raise ValueError("Conflicting history profiles")
        levels = (np.arange(len(rows)) + rng.random()) / len(rows)
        selected = select_codes([item["mass"] for item in options], levels)
        assignment[rows] = np.array([item["code"] for item in options])[selected]
    if (assignment < 0).any():
        raise ValueError("Incomplete history profile")
    uniform = np.random.default_rng(seed + 600).random(len(x))
    output = np.empty((len(weights), 2, len(x)), dtype=bool)
    for code in np.unique(assignment):
        rows = np.flatnonzero(assignment == code)
        profile = profiles[code]
        h = profile["history"]
        belief = h * history + (1 - h) * previous
        belief[:, -1] += profile["offset"]
        cfg = replace(settings, temperature=profile["temperature"])
        output[:, :, rows] = responses(
            x[rows], space, cfg, belief, weights, groups[rows], uniform[rows], profile["tau"]
        )
    return output


def german_prior(frame, train, test, y, seed):
    features = np.column_stack(
        [
            german_features(frame, loan, liquid).to_numpy(float)
            for loan, liquid in (("term", False), ("bands", False), ("sqrt", True))
        ]
    )
    scaler = StandardScaler().fit(features[train])
    x = scaler.transform(features[train])
    query = scaler.transform(features[test])
    rng = np.random.default_rng(seed + 3881)
    negatives = np.flatnonzero(y == 0)
    missing = max(0, int(y.sum()) - len(negatives))
    cycles, remainder = divmod(missing, len(negatives))
    pool = rng.permutation(negatives)
    estimates = []
    for i in range(3):
        part = pool[(np.arange(remainder) + i * remainder) % len(pool)]
        extra = rng.permutation(np.r_[np.tile(negatives, cycles), part])
        ids = np.r_[np.arange(len(y)), extra]
        model = LogisticRegression(C=0.018, tol=1.0e-6, max_iter=400).fit(x[ids], y[ids])
        estimates.append(np.r_[model.decision_function(x), model.decision_function(query)])
    values = np.mean(estimates, axis=0)
    return values[: len(train)], values[len(train) :]


def credit_strata(training, initial, history, training_history, width):
    levels = np.arange(1, width) / width
    cut = np.quantile(training, levels)
    train_ids = np.searchsorted(cut, training)
    test_ids = np.searchsorted(cut, initial)
    bins = np.stack(
        [np.quantile(training_history[:, train_ids == i], levels) for i in range(width)]
    )
    return test_ids[None] * width + (history[..., None] > bins[test_ids][None]).sum(-1)


def german_strata(training, initial, history, prior, correction):
    before, after = prior
    before = before + correction
    after = after + correction
    base = np.searchsorted(np.quantile(before, [0.25, 0.5, 0.75]), after)
    movement = expit(after + (history - initial)) - expit(after)
    pure = 5 * base[None] + np.searchsorted([-0.12, -0.035, 0.035, 0.12], movement)
    cut = np.quantile(0.5 * training + 0.5 * before, np.arange(1, 12) / 12)
    mixed = np.searchsorted(cut, 0.5 * initial + 0.5 * after)
    return pure, np.broadcast_to(mixed, history.shape)


def financial_strata(name, frame, features, train, test, y, fitted, settings, seed):
    initial, history = [w.cpu().numpy().astype(float) for w in fitted[:2]]

    def predict(w, rows):
        return w[:, :-1] @ features[rows].astype(float).T + w[:, -1:]

    training = predict(initial[:1], train).ravel()
    baseline = predict(initial[:1], test).ravel()
    lag = predict(history, test)
    if name == "credit":
        selected = np.r_[0, 1, len(MODELS) : len(history)]
        training_history = predict(history[selected], train)
        ids = credit_strata(training, baseline, lag, training_history, 12)
        return ids, ids
    prior = german_prior(frame, train, test, y, seed)
    correction = settings.historical_prior * np.log(y.sum() / (len(y) - y.sum()))
    return german_strata(training, baseline, lag, prior, correction)


def profile_codes(strata, policy, seed):
    draws = []
    for side, distribution in enumerate(policy):
        uniform = np.random.default_rng(seed + 928873 + 317 * side).random(strata.shape[1])
        selected = np.full(strata.shape, -1, dtype=int)
        for k, options in enumerate(distribution):
            indices, probs = zip(*options, strict=True)
            models, people = np.nonzero(strata == k)
            selected[models, people] = np.asarray(indices)[select_codes(probs, uniform[people])]
        if (selected < 0).any():
            raise ValueError("Missing feedback stratum")
        draws.append(selected)
    if len(draws) == 1:
        draws = divmod(draws[0], PROFILE_COUNT)
    if len(draws) != 2 or np.max(draws) >= PROFILE_COUNT:
        raise ValueError("Invalid response profile")
    return np.stack(draws, axis=1)


SHIFTS = (
    (0.0, 1.0),
    (-0.6, 1.0),
    (0.6, 1.0),
    (-1.5, 1.0),
    (1.5, 1.0),
    (-3.0, 1.0),
    (3.0, 1.0),
    (0.0, 0.55),
    (0.0, 1.7),
)
THRESHOLDS = (
    (0.16, 1.0),
    (0.38, 1.0),
    (0.6, 1.0),
    (0.84, 1.0),
    (0.16, 1.8),
    (0.46, 1.8),
    (0.78, 1.8),
)
STARTS = (
    (-3.2, 1.0),
    (-1.6, 1.0),
    (-0.7, 1.0),
    (0.0, 1.0),
    (0.7, 1.0),
    (-2.2, 1.8),
    (-0.7, 1.8),
    (0.1, 1.8),
)
HISTORY = (0.0, 0.5, 1.0)
PROFILE_COUNT = len(HISTORY) * (len(SHIFTS) + len(THRESHOLDS) + len(STARTS))


def signals(logits, temperature):
    relative = logits - logits[..., :1]
    span = relative.amax(-1, keepdim=True)
    for offset, slope in SHIFTS:
        yield logits * slope + offset / temperature, False
    for fraction, slope in THRESHOLDS:
        yield (relative - fraction * span) * slope, False
    for start, slope in STARTS:
        yield relative * slope + start, True


def financial_responses(x, space, settings, fitted, groups, policies, strata, seed):
    initial, history, weights = fitted
    codes = [
        profile_codes(ids, policy["policy"], seed)
        for ids, policy in zip(strata, policies, strict=True)
    ]
    loss, gamma = x.new_tensor(BEHAVIOR_GROUPS)[groups].split(1, 1)
    rational_choices = []
    behavioral_choices = []
    for level in HISTORY:
        belief = initial + level * (history - initial)
        _, distance, logits, valid, accepted = space.candidates(x, belief, settings, weights)
        for signal, probability in signals(logits, settings.temperature):
            u = (
                signal.sigmoid() - settings.lam * distance
                if probability
                else rational(signal, distance, settings.lam)
            )
            v = prospect(signal, distance, settings.lam, MODELS[1], loss, gamma)
            for utility, choices in ((u, rational_choices), (v, behavioral_choices)):
                best = utility.masked_fill(~valid, -torch.inf).argmax(-1, keepdim=True)
                choices.append(accepted.gather(-1, best).squeeze(-1))
    choices = (
        torch.stack([torch.stack(part, 1) for part in (rational_choices, behavioral_choices)], 1)
        .cpu()
        .numpy()
    )
    pure, mixed = [
        np.take_along_axis(choices, index[:, :, None, :], axis=2).squeeze(2) for index in codes
    ]
    return pure[:2], mixed
