from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Preference:
    name: str
    alpha: float = 0.8
    beta: float = 0.7
    loss: float = 2.25
    gamma: float = 0.7
    bins: int = 5
    prelec: bool = False
    reference: bool = True


MODELS = (
    Preference("rational"),
    Preference("prosf"),
    Preference("tk_065", gamma=0.65),
    Preference("tk_080", gamma=0.8),
    Preference("prelec_065", gamma=0.65, prelec=True),
    Preference("prelec_068", gamma=0.68, prelec=True),
    Preference("prelec_075", gamma=0.75, prelec=True),
    Preference("loss_low", loss=1.75),
    Preference("loss_high", loss=2.75),
    Preference("alpha_085_beta_075", alpha=0.85, beta=0.75),
    Preference("alpha_080_beta_080", beta=0.8),
    Preference("bins_3", bins=3),
    Preference("bins_4", bins=4),
)

ABLATIONS = (
    Preference("ref_prob", loss=1.0),
    Preference("ref_loss", gamma=1.0),
    Preference("prob_loss", reference=False),
    Preference("ref", gamma=1.0, loss=1.0),
    Preference("prob", reference=False, loss=1.0),
    Preference("loss", reference=False, gamma=1.0),
)

BEHAVIOR_GROUPS = ((2.0, 0.7), (2.25, 0.75), (1.8, 0.65))


def prospect(logits, distance, cost, pref, loss=None, gamma=None):
    if loss is None:
        loss = pref.loss
    if gamma is None:
        gamma = pref.gamma
    p = logits.sigmoid()
    if pref.reference:
        reference = torch.floor(p[..., :1].clamp_max(1 - 1.0e-7) * pref.bins) / pref.bins
    else:
        reference = torch.zeros_like(p[..., :1])
    gain = (1 - reference).pow(pref.alpha)
    if pref.prelec:
        up = torch.exp(-(-F.logsigmoid(logits)).pow(gamma))
        down = torch.exp(-(-F.logsigmoid(-logits)).pow(gamma))
        value = up * gain - loss * down * reference.pow(pref.beta)
    else:
        up, down = p.pow(gamma), (1 - p).pow(gamma)
        value = (up * gain - loss * down * reference.pow(pref.beta)) / (up + down).pow(1 / gamma)
    return value - loss * cost * distance.pow(pref.beta)


def rational(logits, distance, cost):
    return 2 * (logits >= 0).float() - 1 - cost * distance


class ActionSpace:
    def __init__(self, x, indices, steps):
        self.ids = torch.as_tensor(indices, device=x.device)
        self.step = x.new_tensor(steps)
        features = x.index_select(1, self.ids)
        self.lower = features.amin(0)
        self.upper = features.amax(0)
        cov = torch.cov(features.T.double()).reshape(len(indices), len(indices))
        eye = torch.eye(len(indices), device=x.device)
        self.cov = (0.95 * cov + 0.05 * cov.diag().diag() + 0.001 * eye).float()
        self.precision = torch.linalg.inv(self.cov)

    def candidates(self, x, belief, settings, weights=None):
        coef = belief.index_select(-1, self.ids)
        projected = coef @ self.cov
        direction = projected / (coef * projected).sum(-1, keepdim=True).clamp_min(1.0e-20).sqrt()
        levels = torch.arange(settings.grid + 1, device=x.device, dtype=x.dtype)
        grid, radius, temperature = x.new_tensor(
            [settings.grid, settings.radius, settings.temperature]
        ).unbind()
        offsets = levels[None, :, None] / grid * radius * direction[:, None, :]
        rounded = (offsets / self.step.clamp_min(1.0e-12)).round() * self.step
        offsets = torch.where(self.step > 0, rounded, offsets)
        base = x.index_select(1, self.ids)
        delta = torch.minimum(offsets[:, None], (self.upper - base).clamp_min(0)[None, :, None, :])
        delta = torch.maximum(delta, (self.lower - base).clamp_max(0)[None, :, None, :])
        distance = ((delta @ self.precision) * delta).sum(-1).clamp_min(0).sqrt()
        valid = torch.ones_like(distance, dtype=torch.bool)
        valid[..., 1:] = (delta[..., 1:, :] != delta[..., :-1, :]).any(-1)

        def score(model):
            if weights is None:
                return model[:, :-1] @ x.T + model[:, -1:]
            return model[:, :-1].double() @ x.T.double() + model[:, -1:].double()

        perceived = score(belief).unsqueeze(-1) + (delta * coef[:, None, None, :]).sum(-1)
        logits = (perceived / temperature).to(x.dtype)
        decisions = None
        if weights is not None:
            move = (delta * weights.index_select(1, self.ids)[:, None, None, :]).sum(-1)
            decisions = score(weights).unsqueeze(-1) + move >= 0
        return delta, distance, logits, valid, decisions

    def transform(self, x, belief, settings, models):
        changed = x[None].expand(len(models), -1, -1).clone()
        cost = x.new_tensor(settings.lam)
        shared = belief.stride(0) == 0
        batch = max(1, min(65536, 12500000 // (len(models) * len(self.ids) * (settings.grid + 1))))
        for start in range(0, len(x), batch):
            block = slice(start, start + batch)
            delta, distance, logits, valid, _ = self.candidates(
                x[block], belief[:1] if shared else belief, settings
            )
            shifts = []
            for j, pref in enumerate(models):
                i = 0 if shared else j
                if pref.name == "rational":
                    utility = rational(logits[i], distance[i], cost)
                else:
                    utility = prospect(logits[i], distance[i], cost, pref)
                utility = utility.masked_fill(~valid[i], -torch.inf)
                if settings.train_tau and pref.name != "rational":
                    probabilities = torch.softmax(settings.train_tau * utility, -1)
                    shift = (delta[i] * probabilities.unsqueeze(-1)).sum(1)
                else:
                    best = utility.argmax(-1, keepdim=True)
                    shift = (
                        delta[i]
                        .gather(1, best.unsqueeze(-1).expand(-1, -1, len(self.ids)))
                        .squeeze(1)
                    )
                shifts.append(shift)
            changed[:, block].index_add_(2, self.ids, torch.stack(shifts))
        return changed
