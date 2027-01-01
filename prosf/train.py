from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Settings:
    mask: str
    radius: float
    lam: float
    balance: float
    temperature: float
    grid: int
    steps: int
    sampler: str = "control"
    ridge: float = 0.0
    rate: float = 0.0
    pre_balance: float | None = None
    train_tau: float = 0.0
    mode: str = "raw"
    correction: float = 0.0
    historical_prior: float = 0.0


def shuffled_batches(n, batch, steps, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    size = steps * batch
    draws = [
        torch.randperm(n, device=device, generator=generator) for _ in range((size + n - 1) // n)
    ]
    return torch.cat(draws)[:size].view(steps, batch)


def transaction_batches(x, y, counts, steps, seed):
    types = x[:, 6:].argmax(1)
    rng = np.random.default_rng(seed + 127251)
    orders = []
    for label, batch in enumerate(counts):
        rows = torch.where(y == label)[0]
        groups = types[rows]
        frequencies = torch.bincount(groups, minlength=5).cpu().numpy()
        limits = np.ceil(
            np.cumsum(frequencies).astype(float) * (batch * steps) / len(rows) - rng.random()
        ).astype(np.int64)
        parts = []
        for group, n in enumerate(np.diff(np.r_[0, limits])):
            if not n:
                continue
            ids = rows[groups == group]
            order = shuffled_batches(
                len(ids), int(n), 1, seed + 8765 + 199 * label + 11171 * group, y.device
            )
            parts.append(ids[order[0]])
        orders.append(torch.cat(parts).view(batch, steps).T)
    generator = torch.Generator(device=y.device).manual_seed(seed + 87373)
    permutation = torch.randperm(steps, generator=generator, device=y.device)
    return torch.cat(orders, 1).index_select(0, permutation)


def batches(x, y, steps, seed, sampler):
    batch = 8192 if len(y) > 1000000 else min(512, max(64, len(y) // 16))
    if sampler == "control":
        return shuffled_batches(len(y), batch, steps, seed, y.device), None
    if sampler == "ledger_1024":
        negatives = max(1, batch // 8)
        order = transaction_batches(x, y, (negatives, batch - negatives), steps, seed)
    elif sampler in ("quota", "stratified"):
        negatives = (
            round(batch * int((y == 0).sum()) / len(y)) if sampler == "quota" else batch // 2
        )
        negatives = max(1, min(batch - 1, negatives))
        parts = []
        for label, n in enumerate((negatives, batch - negatives)):
            ids = torch.where(y == label)[0]
            order = shuffled_batches(len(ids), n, steps, seed + 8765 + 199 * label, y.device)
            parts.append(ids[order])
        order = torch.cat(parts, 1)
    else:
        raise ValueError(f"Unknown sampler: {sampler}")
    return order, (negatives / batch, 1 - negatives / batch)


def fit_logistic(x, y, order, balance, ridge, sampling):
    weights = x.new_zeros((len(x), x.shape[-1] + 1))
    first = torch.zeros_like(weights)
    second = torch.zeros_like(weights)
    step = x.new_zeros(())
    frequency = torch.stack((1 - y.mean(), y.mean()))
    class_weight = frequency[None, :].pow(-x.new_full((len(x), 1), balance))
    class_weight /= (class_weight * frequency).sum(1, keepdim=True)
    if sampling is not None:
        class_weight *= frequency / x.new_tensor(sampling)
    penalty = x.new_full((len(x), 1), ridge)

    def update(indices):
        features = x.index_select(1, indices)
        labels = y[indices].unsqueeze(0)
        logits = torch.bmm(features, weights[:, :-1, None]).squeeze(-1) + weights[:, -1:]
        error = (logits.sigmoid() - labels) * (
            class_weight[:, :1] + labels * (class_weight[:, 1:] - class_weight[:, :1])
        )
        gradient = (
            torch.cat(
                (torch.bmm(error[:, None, :], features).squeeze(1), error.sum(1, keepdim=True)), 1
            )
            / indices.numel()
        )
        gradient[:, :-1].addcmul_(weights[:, :-1], penalty)
        step.add_(1)
        first.lerp_(gradient, 0.1)
        second.mul_(0.999).addcmul_(gradient, gradient, value=0.001)
        weights.sub_(
            0.001 * (first / (1 - 0.9**step)) / ((second / (1 - 0.999**step)).sqrt() + 1.0e-8)
        )

    if x.is_cuda:
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            buffer = order[0].clone()
            for _ in range(3):
                update(buffer)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            update(buffer)
        for tensor in (first, second, step, weights):
            tensor.zero_()
        for indices in order.unbind():
            buffer.copy_(indices)
            graph.replay()
    else:
        for indices in order.unbind():
            update(indices)
    if not torch.isfinite(weights).all():
        raise FloatingPointError("Non-finite model coefficients")
    return weights


def train(x, y, space, models, settings, seed, bags=None):
    if bags is not None:
        labels = y.cpu().numpy().astype(np.int64)
        draws = torch.as_tensor(bags, device=x.device)
        if not torch.equal(y[draws], y[draws[0]].expand_as(draws)):
            raise ValueError("Inconsistent resampling")
        shift = (
            float(np.log(labels.sum() / (len(labels) - labels.sum())))
            if len(bags[0]) > len(y)
            else 0.0
        )

    def fit(features, initial):
        steps = 2400 if initial else settings.steps
        batch_seed = seed if initial else seed + 11
        if bags is None:
            order, sampling = batches(x, y, steps, batch_seed, settings.sampler)
            balance = (
                settings.pre_balance
                if initial and settings.pre_balance is not None
                else settings.balance
            )
            return fit_logistic(features, y, order, balance, settings.ridge, sampling)
        n = draws.shape[1]
        paired = features.index_select(1, draws.flatten()).reshape(
            len(features) * len(draws), n, x.shape[1]
        )
        target = y[draws[0]]
        order, _ = batches(x, target, steps, batch_seed, "control")
        coef = fit_logistic(paired, target, order, 0.0, settings.ridge, None)
        coef[:, -1] += (settings.historical_prior if initial else settings.correction) * shift
        return coef.view(len(features), len(draws), -1).mean(1)

    initial = fit(x[None], True).expand(len(models), -1)
    history = initial
    if settings.rate:
        intermediate = fit(space.transform(x, initial, settings, models), False)
        history = initial + settings.rate * (intermediate - initial)
    final = fit(space.transform(x, history, settings, models), False)
    return initial, history, final
