"""Compare fusion heads on frozen, paired embeddings. CPU only."""
import argparse
import statistics
import torch
from torch import nn


def weighted_f1(labels, predictions, classes):
    cm = torch.bincount(labels * classes + predictions,
                        minlength=classes**2).reshape(classes, classes)
    support = cm.sum(1)
    f1 = 2 * cm.diag() / (support + cm.sum(0)).clamp_min(1)
    return (f1 * support).sum().item() / labels.numel()


def load_data(path):
    # Each row pairs a transcript and its corresponding audio clip.
    if path:
        return torch.load(path, weights_only=True, map_location="cpu")
    rng = torch.Generator().manual_seed(104)
    x, y = torch.randn(2, 160, 8, generator=rng)
    labels = (x[:, 0] - y[:, 0] > 0).long()
    return {"train": (x[:128], y[:128], labels[:128]),
            "valid": (x[128:], y[128:], labels[128:])}


def check(split):
    text, audio, target = split
    if text.ndim != 2 or text.shape != audio.shape or not text.numel():
        raise ValueError("Expected two nonempty N x D tensors with identical shapes")
    if target.shape != (len(text),) or target.dtype != torch.long or target.min() < 0:
        raise ValueError("Expected N nonnegative int64 class IDs")
    if not all(torch.isfinite(x).all() for x in (text, audio)):
        raise ValueError("Embeddings must be finite")
    return text.float(), audio.float(), target


def features(text, audio, mode):
    # Duplicate the mean to preserve input width and parameter count.
    if mode == "sum":
        shared = (text + audio) / 2
        return torch.cat((shared, shared), dim=1)
    if mode == "concat":
        return torch.cat((text, audio), dim=1)
    raise ValueError(f"Unknown fusion mode: {mode}")


def build_model(width, classes):
    return nn.Sequential(nn.Linear(2 * width, 64), nn.ReLU(), nn.Linear(64, classes))


def batches(inputs, labels, batch_size=64):
    for idx in torch.randperm(len(inputs)).split(batch_size):
        yield inputs[idx], labels[idx]


def run(train, valid, mode, seed, epochs):
    torch.manual_seed(seed)
    width = train[0].shape[1]
    classes = int(train[2].max()) + 1
    if valid[0].shape[1] != width or not torch.isin(valid[2], train[2]).all():
        raise ValueError("Validation dimensions and classes must match training")
    model = build_model(width, classes)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    xt, xv = (features(x, y, mode) for x, y, _ in (train, valid))
    for _ in range(epochs):
        for inputs, labels in batches(xt, train[2]):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(inputs), labels)
            loss.backward()
            opt.step()
    with torch.no_grad():
        return weighted_f1(valid[2], model(xv).argmax(1), classes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Trusted .pt file with train and valid splits")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(1)
    data = load_data(args.data)
    if not args.data:
        print("Synthetic smoke test only. These are NOT emergency-call results.")
    train, valid = check(data["train"]), check(data["valid"])
    for mode in ("sum", "concat"):
        scores = [run(train, valid, mode, seed, args.epochs) for seed in (7, 17, 27)]
        print(f"{mode} | seeds 7,17,27: {scores} | weighted F1 "
              f"{statistics.mean(scores):.4f} ± {statistics.stdev(scores):.4f}")

