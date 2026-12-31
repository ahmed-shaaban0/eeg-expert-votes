"""Settings of a training run, its training set, the losses and the training itself."""

from dataclasses import dataclass, fields, replace

import numpy as np
import torch

from eegvotes import VOTE_COLUMNS, networks
from eegvotes.splits import patient_fold
from eegvotes.votes import draw_votes

FOLDS = 5  # patient groups 0 to 4, group 5 is the final test


@dataclass(frozen=True)
class Settings:
    """Everything that decides a run, apart from its seed and fold."""

    network: str = "small"  # or an image network of the timm package
    pretrained: bool = True  # for the image networks
    # training set
    rows: str = "all"  # all, many (at least ten votes) or few
    windows: int = 0  # draw this many windows, 0 keeps all
    votes: int = 0  # draw this many votes where a window has more, 0 keeps all
    weight: str = "equal"  # equal, or votes: a window counts as much as it has votes
    shuffled: bool = False  # leak test: votes are dealt out to other windows
    split: str = "patients"  # leak test: recordings lets a patient be on both sides
    # training
    loss: str = "kl"  # kl on the shares, or dirichlet: Dirichlet-multinomial of the counts
    epochs: int = 12
    steps: int = 0  # length of the first stage in steps instead of epochs
    second: int = 0  # epochs of a second stage, only on windows with many votes
    rate: float = 1e-3
    second_rate: float = 3e-4
    decay: float = 0.05
    batch: int = 64
    dropout: float = 0.2
    augment: bool = True
    # signals
    low: float = 0.5
    high: float = 20.0

    def __post_init__(self):
        for name, allowed in (
            ("rows", ("all", "many", "few")),
            ("weight", ("equal", "votes")),
            ("split", ("patients", "recordings")),
            ("loss", ("kl", "dirichlet")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} is one of {allowed}")


PRESETS = {
    "small": Settings(epochs=10, second=10),
    "image": Settings(
        network="tf_efficientnet_b0.ns_jft_in1k", epochs=4, second=5, batch=32, dropout=0.3
    ),
}


def read_settings(text):
    """Settings from a text such as `image,epochs=4,loss=dirichlet`: a preset and its changes."""
    preset, *changes = text.split(",")
    kinds = {f.name: f.type for f in fields(Settings)}
    values = {}
    for change in changes:
        name, value = change.split("=")
        if name not in kinds:
            raise ValueError(f"unknown setting {name}")
        if kinds[name] is bool:
            values[name] = {"yes": True, "no": False}[value]
        else:
            values[name] = kinds[name](value)
    return replace(PRESETS[preset], **values)


def held_out(table, fold, split="patients"):
    """Rows that the run may not learn from. Table without group 5."""
    if (table.patient_group >= FOLDS).any():
        raise ValueError("group 5 is for the final test")
    if split == "patients":
        return table.patient_group.to_numpy() == fold
    return patient_fold(table.eeg_id, FOLDS, salt="recordings") == fold


def training_set(table, settings, fold, seed):
    """Row positions and vote counts to learn from. Every seed and fold draws its own set."""
    rng = np.random.default_rng([seed, fold])
    use = ~held_out(table, fold, settings.split)
    if settings.rows != "all":
        use &= table.many.to_numpy(bool) == (settings.rows == "many")
    rows = np.flatnonzero(use)
    if settings.windows:
        if settings.windows > len(rows):
            raise ValueError(f"only {len(rows)} windows to draw from")
        rows = np.sort(rng.choice(rows, settings.windows, replace=False))
    votes = table[list(VOTE_COLUMNS)].to_numpy(int)[rows]
    if settings.votes:
        more = votes.sum(1) > settings.votes
        votes[more] = draw_votes(votes[more], settings.votes, rng)
    if settings.shuffled:
        votes = rng.permutation(votes)
    return rows, votes


def vote_loss(logits, votes, kind="kl"):
    """Loss of every window. The predicted shares are the softmax of the logits in both kinds.

    kl: cross-entropy against the vote shares, the KL score without its constant part.
    dirichlet: minus the log probability of the counts if every window has its own shares, drawn
    from a Dirichlet distribution with the parameters exp(logits). The sum of the parameters says
    how sure the network is. The multinomial coefficient does not depend on it and is left out.
    """
    logits, votes = logits.float(), votes.float()
    count = votes.sum(1)
    if kind == "kl":
        return -(votes * logits.log_softmax(1)).sum(1) / count
    alpha = logits.clamp(-10, 10).exp()
    total = alpha.sum(1)
    known = torch.lgamma(total + count) - torch.lgamma(total)
    return known - (torch.lgamma(alpha + votes) - torch.lgamma(alpha)).sum(1)


OTHER_SIDE = [*range(4, 8), *range(0, 4), *range(12, 16), *range(8, 12), 16, 17]


def augment(signals, generator):
    """Random changes that keep the label: other side, other sign, louder, weaker, lost channels."""
    n, channels, _ = signals.shape

    def chance(p, *shape):
        return torch.rand(n, *shape, device=signals.device, generator=generator) < p

    signals = torch.where(chance(0.5, 1, 1), signals[:, OTHER_SIDE], signals)
    signals = torch.where(chance(0.5, 1, 1), -signals, signals)
    louder = torch.randn(n, 1, 1, device=signals.device, generator=generator) * 0.2
    signals = signals * louder.exp()
    lost = chance(0.3, 1, 1) & chance(0.15, channels, 1)
    return signals.masked_fill(lost, 0)


def rate_at(step, steps, warm=0.1, last=0.01):
    """Share of the highest learning rate: a short rise and then half a cosine."""
    rise = max(1, int(warm * steps))
    if step < rise:
        return (step + 1) / rise
    done = (step - rise) / max(1, steps - rise)
    return last + (1 - last) * 0.5 * (1 + np.cos(np.pi * done))


def train_stage(model, signals, rows, votes, settings, steps, rate, seed):
    """Train for a number of steps and return the mean loss of each tenth of them."""
    device = signals.device
    rng = np.random.default_rng([seed, 1])
    generator = torch.Generator(device).manual_seed(seed)
    where, votes = torch.as_tensor(rows, device=device), torch.as_tensor(votes, device=device)
    count = votes.sum(1).float()
    weight = count / count.mean() if settings.weight == "votes" else torch.ones_like(count)
    optimiser = torch.optim.AdamW(model.parameters(), rate, weight_decay=settings.decay)
    fast = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=fast)
    model.train()
    losses, order = [], np.empty(0, int)
    for step in range(steps):
        while len(order) < settings.batch:
            order = np.r_[order, rng.permutation(len(rows))]
        batch, order = order[: settings.batch], order[settings.batch :]
        batch = torch.as_tensor(batch, device=device)
        for group in optimiser.param_groups:
            group["lr"] = rate * rate_at(step, steps)
        x = signals[where[batch]].float()
        if settings.augment:
            x = augment(x, generator)
        with torch.autocast(device.type, torch.float16, enabled=fast):
            logits = model(x)
        loss = (vote_loss(logits, votes[batch], settings.loss) * weight[batch]).mean()
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimiser)
        scaler.update()
        losses.append(loss.detach())
    losses = torch.stack(losses).cpu().numpy()
    if not np.isfinite(losses).all():
        raise FloatingPointError("the loss is not finite")
    return [float(part.mean()) for part in np.array_split(losses, min(10, steps))]


@torch.no_grad()
def predict(model, signals, rows, batch=128):
    """Logits of the given rows."""
    model.eval()
    device, found = signals.device, []
    for part in np.array_split(rows, max(1, int(np.ceil(len(rows) / batch)))):
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            found.append(model(signals[torch.as_tensor(part, device=device)].float()).float())
    return torch.cat(found).cpu().numpy()


def run(table, signals, settings, fold, seed):
    """Train one network and predict every held-out window.

    Returns the model, the held-out rows, their logits and a record of the training. Nothing is
    chosen on the held-out rows: the length of the training is fixed before.
    """
    rows, votes = training_set(table, settings, fold, seed)
    outside = np.flatnonzero(held_out(table, fold, settings.split))
    if np.intersect1d(rows, outside).size:
        raise AssertionError("a window is on both sides")
    shared = np.intersect1d(table.patient_id.to_numpy()[rows], table.patient_id.to_numpy()[outside])
    if settings.split == "patients" and shared.size:
        raise AssertionError("a patient is on both sides")
    number = 1000 * seed + fold  # own random numbers for every seed and fold
    torch.manual_seed(number)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    model = networks.build(settings.network, settings.dropout, settings.pretrained)
    model = model.to(signals.device, memory_format=torch.channels_last)
    steps = settings.steps or settings.epochs * len(rows) // settings.batch
    record = {
        "windows": len(rows),
        "votes": int(votes.sum()),
        "patients_on_both_sides": len(shared),
        "steps": steps,
        "loss": train_stage(model, signals, rows, votes, settings, steps, settings.rate, number),
    }
    if settings.second:
        many = table.many.to_numpy(bool)[rows]
        if not many.any():
            raise ValueError("the second stage needs windows with many votes")
        rows, votes, rate = rows[many], votes[many], settings.second_rate
        steps = settings.second * len(rows) // settings.batch
        record["second_steps"] = steps
        record["second_loss"] = train_stage(
            model, signals, rows, votes, settings, steps, rate, number + 500
        )
    return model, outside, predict(model, signals, outside), record
