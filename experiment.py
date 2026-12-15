"""Offline paired CPU study on frozen call features."""
import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from calls import CLASSES, MODES, CallNet, digest, normalize, partition, synthetic

BATCH_SIZE = 64
LEARNING_RATE = .003
DROP = .2
BOOTSTRAP_SEED = 119


def input_digest(data, rows):
    """Hash the effective inputs in canonical order without recording raw identifiers."""
    h = hashlib.sha256()
    for ids in rows.values():
        for idx in ids.split(512):
            mask = data["mask"][idx]
            tensors = [mask, *(data[t][idx] for t in CLASSES)]
            for j, name in enumerate(("text", "audio")):
                tensors.append(data[name][idx].float().masked_fill(~mask[:, j:j+1], 0))
            for tensor in tensors:
                h.update(str(tuple(tensor.shape)).encode())
                h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def metrics(cm):
    support = cm.sum(-1)
    tp = cm.diagonal(dim1=-2, dim2=-1)
    recall = tp / support.clamp_min(1)
    f1 = 2 * tp / (support + cm.sum(-2)).clamp_min(1)
    return f1.mean(-1), (f1 * support).sum(-1) / support.sum(-1), recall


def fit(xs, data, train, mode, tasks, seed, epochs, drop):
    if not 0 <= drop <= 1 or (drop and mode in ("text", "audio")):
        raise ValueError("Invalid modality dropout")
    if not len(train) or not data["mask"][train].all():
        raise ValueError("Training requires complete pairs")
    torch.manual_seed(seed)
    model = CallNet([x.size(1) for x in xs], mode, tasks)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    order = torch.Generator().manual_seed(seed)
    noise = torch.Generator().manual_seed(seed + 1)
    cosines = []
    for _ in range(epochs):
        for idx in train[torch.randperm(len(train), generator=order)].split(BATCH_SIZE):
            mask = data["mask"][idx]
            if drop:
                u = torch.rand(len(idx), generator=noise)
                mask[u < drop / 2, 0] = False
                mask[(u >= drop / 2) & (u < drop), 1] = False
            opt.zero_grad()
            logits, _ = model(xs[0][idx], xs[1][idx], mask)
            losses = [cross_entropy(logits[t], data[t][idx]) for t in tasks]
            if len(tasks) == 2:
                grads = [torch.autograd.grad(loss, model.shared[0].weight, retain_graph=True)[0]
                         .flatten() for loss in losses]
                cosines.append(torch.cosine_similarity(*grads, dim=0).item())
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            opt.step()
    return model.eval(), (statistics.mean(cosines) if cosines else None)


def conditions(mask, ids, mode):
    complete = ids[mask[ids].all(1)]
    yield "paired", complete, mask[complete]
    for j, name in enumerate(("text", "audio")):
        if mode == name:
            continue
        forced = mask[complete]
        forced[:, j] = False
        yield "hide_" + name, complete, forced
        missing = ids[~mask[ids, j]]
        if len(missing):
            yield "missing_" + name, missing, mask[missing]


def cluster_interval(left, right, y, groups, classes, repeats):
    # Resample entire incidents, keeping both models and every seed paired.
    lookup = {}
    g = torch.tensor([lookup.setdefault(i, len(lookup)) for i in groups])
    counts = []
    for predictions in (left, right):
        for p in predictions:
            index = g * classes**2 + y * classes + p
            counts.append(torch.bincount(index, minlength=len(lookup)*classes**2)
                          .reshape(len(lookup), -1))
    counts = torch.cat(counts, 1).float()
    rng = torch.Generator().manual_seed(BOOTSTRAP_SEED)
    diffs = []
    for start in range(0, repeats, 32):
        b = min(32, repeats - start)
        draws = torch.randint(len(lookup), (b, len(lookup)), generator=rng)
        w = torch.zeros(b, len(lookup)).scatter_add_(1, draws, torch.ones_like(draws).float())
        cm = (w @ counts).reshape(b, 2, len(left), classes, classes)
        scores = metrics(cm)[0].mean(2)
        diffs.append(scores[:, 1] - scores[:, 0])
    return torch.quantile(torch.cat(diffs), torch.tensor([.025, .975])).tolist()


def study(data, seeds, epochs, repeats, split="valid", allow_record=False):
    if split not in ("valid", "test") or min(epochs, repeats) < 1:
        raise ValueError("Use valid/test and positive epochs/bootstrap")
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= s < 2**63 for s in seeds):
        raise ValueError("Use distinct nonnegative 63-bit seeds")
    rows, unit = partition(data, allow_record)
    mask = data["mask"]
    train = rows["train"][mask[rows["train"]].all(1)]
    paired = rows[split][mask[rows[split]].all(1)]
    if not len(train) or not len(paired):
        raise ValueError("Need complete pairs in training and evaluation")
    for t, labels in CLASSES.items():
        if data[t][train].unique().numel() != len(labels):
            raise ValueError(f"Training pairs lack a class for {t}")
    xs = normalize(data, train)
    audit = {}
    for key, ids in rows.items():
        complete = ids[mask[ids].all(1)]
        audit[key] = dict(calls=len(ids), groups=len({data[unit][i] for i in ids.tolist()}),
                          missing=(~mask[ids]).sum(0).tolist(), paired=len(complete),
                          classes={t: torch.bincount(data[t][ids], minlength=len(v)).tolist()
                                   for t, v in CLASSES.items()},
                          paired_classes={t: torch.bincount(data[t][complete], minlength=len(v)).tolist()
                                          for t, v in CLASSES.items()})
    fingerprint = digest(json.dumps(sorted((data["record"][i], data[unit][i], k)
                                           for k, ids in rows.items() for i in ids.tolist())))
    report = dict(unit=unit, split=split, fingerprint=fingerprint, input_digest=input_digest(data, rows),
                  settings=dict(device="cpu", threads=torch.get_num_threads(), batch_size=BATCH_SIZE,
                                lr=LEARNING_RATE, dropout=DROP, bootstrap_seed=BOOTSTRAP_SEED),
                  audit=audit, seeds=seeds,
                  epochs=epochs, bootstrap=repeats, labels=CLASSES, runs=[], summary={}, deltas=[])
    preds = {}
    configs = [(m, ts, 0.) for m in MODES for ts in
               ([tuple(CLASSES)] if m == "task_gate" else [("emotion",), ("urgency",), tuple(CLASSES)])]
    configs.append(("task_gate", tuple(CLASSES), DROP))
    report["fits"] = len(configs) * len(seeds)
    for mode, tasks, drop in configs:
        model_id = mode + ("+drop" if drop else "") + ("/joint" if len(tasks) == 2 else "/single")
        for seed in seeds:
            model, cosine = fit(xs, data, train, mode, tasks, seed, epochs, drop)
            with torch.no_grad():
                for condition, ids, available in conditions(mask, rows[split], mode):
                    logits, gates = model(xs[0][ids], xs[1][ids], available)
                    for t in tasks:
                        if not torch.isfinite(logits[t]).all():
                            raise ValueError("Nonfinite logits")
                        pred = logits[t].argmax(1)
                        c = len(CLASSES[t])
                        cm = torch.bincount(data[t][ids]*c + pred, minlength=c*c).view(c, c)
                        macro, weighted, recall = metrics(cm)
                        key = f"{model_id}/{t}/{condition}"
                        if condition == "paired":
                            preds.setdefault((model_id, t), []).append(pred)
                        report["runs"].append(dict(key=key, seed=seed, n=len(ids), cm=cm.tolist(),
                            macro=macro.item(), weighted=weighted.item(), recall=[
                                r if n else None for r, n in zip(recall.tolist(), cm.sum(1).tolist())],
                            gate=gates[t].mean(0).tolist() if t in gates else None, cosine=cosine))
    by_key = defaultdict(list)
    for run in report["runs"]:
        by_key[run["key"]].append(run)
    for key, runs in sorted(by_key.items()):
        scores = [r["macro"] for r in runs]
        high = [r["recall"][-1] for r in runs] if "/urgency/" in key else []
        report["summary"][key] = dict(mean=statistics.mean(scores), sd=statistics.stdev(scores)
            if len(scores) > 1 else None, worst=min(scores), n=runs[0]["n"],
            high_recall=statistics.mean(high) if high and None not in high else None)
    for t, labels in CLASSES.items():
        comparisons = [(m+"/single", m+"/joint") for m in MODES[:-1]]
        comparisons += [(m+"/single", "concat/single") for m in ("text", "audio", "sum")]
        comparisons += [("concat/single", "late/single"), ("concat/joint", "late/joint"),
                        ("concat/single", "gate/single"), ("concat/joint", "gate/joint"),
                        ("gate/joint", "task_gate/joint"), ("gate/single", "task_gate/joint"),
                        ("task_gate/joint", "task_gate+drop/joint")]
        for a, b in comparisons:
            l, r = [report["summary"][f"{m}/{t}/paired"] for m in (a, b)]
            ci = cluster_interval(preds[a, t], preds[b, t], data[t][paired],
                                  [data[unit][i] for i in paired.tolist()], len(labels), repeats)
            report["deltas"].append(dict(task=t, baseline=a, candidate=b, macro=r["mean"]-l["mean"],
                ci95=ci, high_recall=None if l["high_recall"] is None else r["high_recall"]-l["high_recall"]))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true")
    src.add_argument("--data", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--record-only", action="store_true")
    p.add_argument("--split", choices=["valid", "test"], default="valid")
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output file")
    torch.set_num_threads(1)
    data = synthetic() if args.synthetic else torch.load(args.data, weights_only=True, map_location="cpu")
    try:
        report = study(data, args.seeds, args.epochs, args.bootstrap, args.split, args.record_only)
    except ValueError as exc:
        p.error(str(exc))
    report["source"] = "SYNTHETIC ONLY" if args.synthetic else "local features (unverified)"
    report["features"] = data.get("features", "synthetic" if args.synthetic else "unspecified")
    report["torch"] = str(torch.__version__)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False, indent=2)
    print(report["source"], report["unit"], args.split, args.out)
    for k, v in report["summary"].items():
        if k.endswith("/paired"):
            print(k, "macro", round(v["mean"], 4), "high recall", v["high_recall"])


if __name__ == "__main__":
    main()
