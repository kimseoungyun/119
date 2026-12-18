"""Offline paired CPU study on frozen call features."""
import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from calls import CLASSES, MODES, LAYER_MODES, CallNet, digest, feature_names, normalize, partition, synthetic

BATCH_SIZE = 64
LEARNING_RATE = .003
DROP = .2
BOOTSTRAP_SEED = 119
SUITES = ("legacy", "pair", "layers", "full")


def plan(suite):
    joint = tuple(CLASSES)
    separate = [("emotion",), ("urgency",)]
    if suite == "legacy":
        return [(m, ts, 0.) for m in MODES for ts in
                ([joint] if m == "task_gate" else separate + [joint])] + [("task_gate", joint, DROP)]
    if suite == "pair":
        return [("concat", joint, 0.), ("task_mix", joint, 0.)]
    if suite not in ("layers", "full"):
        raise ValueError("Invalid experiment suite")
    configs = [(m, ts, 0.) for m in ("text", "audio", "sum", "concat") for ts in separate + [joint]]
    configs += [(m, joint, 0.) for m in LAYER_MODES]
    configs += [("task_mix", ts, 0.) for ts in separate]
    if suite == "full":
        configs += [("gate", joint, 0.), ("task_gate", joint, 0.),
                    ("concat", joint, DROP), ("task_gate", joint, DROP)]
    return configs


def predict(model, xs, ids, mask):
    mid = xs[2][ids] if model.mode in LAYER_MODES else None
    return model(xs[0][ids], xs[1][ids], mask, mid)


def input_digest(data, rows):
    """Hash the effective inputs in canonical order without recording raw identifiers."""
    h = hashlib.sha256()
    for ids in rows.values():
        for idx in ids.split(512):
            mask = data["mask"][idx]
            tensors = [mask, *(data[t][idx] for t in CLASSES)]
            for name in feature_names(data):
                j = int(name != "text")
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


def fit(xs, data, train, mode, tasks, seed, epochs, drop, diagnostics=None):
    if not 0 <= drop <= 1 or (drop and mode in ("text", "audio")):
        raise ValueError("Invalid modality dropout")
    if not len(train) or not data["mask"][train].all():
        raise ValueError("Training requires complete pairs")
    torch.manual_seed(seed)
    model = CallNet([x.size(1) for x in xs[:2]], mode, tasks)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=.01)
    order = torch.Generator().manual_seed(seed)
    noise = torch.Generator().manual_seed(seed + 1)
    cosines = []
    shared_params = [model.shared[0].weight]
    if diagnostics is not None:
        shared_params += [enc[0].weight for enc in model.encoders]
    ratios = []
    for _ in range(epochs):
        for idx in train[torch.randperm(len(train), generator=order)].split(BATCH_SIZE):
            mask = data["mask"][idx]
            if drop:
                u = torch.rand(len(idx), generator=noise)
                mask[u < drop / 2, 0] = False
                mask[(u >= drop / 2) & (u < drop), 1] = False
            opt.zero_grad()
            logits, _ = predict(model, xs, idx, mask)
            losses = [cross_entropy(logits[t], data[t][idx]) for t in tasks]
            if len(tasks) == 2:
                grads = [torch.cat([g.flatten() for g in torch.autograd.grad(
                    loss, shared_params, retain_graph=True)]) for loss in losses]
                cosines.append(torch.cosine_similarity(*grads, dim=0).item())
                if diagnostics is not None:
                    ratios.append((grads[0].norm() / grads[1].norm().clamp_min(1e-12)).item())
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            opt.step()
    if diagnostics is not None and cosines:
        diagnostics.update(negative_fraction=statistics.mean(int(c < 0) for c in cosines),
                           emotion_urgency_norm_ratio=statistics.mean(ratios))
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


def cluster_interval(left, right, y, groups, classes, repeats, details=False):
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
    diffs, high, valid = [], [], []
    for start in range(0, repeats, 32):
        b = min(32, repeats - start)
        draws = torch.randint(len(lookup), (b, len(lookup)), generator=rng)
        w = torch.zeros(b, len(lookup)).scatter_add_(1, draws, torch.ones_like(draws).float())
        cm = (w @ counts).reshape(b, 2, len(left), classes, classes)
        macro, _, recall = metrics(cm)
        scores = macro.mean(2)
        valid.append((cm[:, 0, 0].sum(-1) > 0).all(-1))
        high.append((recall[:, 1, :, -1] - recall[:, 0, :, -1]).mean(1))
        diffs.append(scores[:, 1] - scores[:, 0])
    ok = torch.cat(valid)
    def interval(values):
        return torch.quantile(values, torch.tensor([.025, .975])).tolist() if len(values) else None
    if not details:
        return interval(torch.cat(diffs))
    return interval(torch.cat(diffs)[ok]), interval(torch.cat(high)[ok]), int((~ok).sum())


def study(data, seeds, epochs, repeats, split="valid", allow_record=False, suite="legacy",
          save_dir=None, load_dir=None):
    configs = plan(suite)
    features = data.get("features")
    if suite != "legacy" and isinstance(features, dict) and features.get("layers") != [8, 24]:
        raise ValueError("Expected cached layers [8, 24]")
    feature_digest = digest(json.dumps(features, sort_keys=True, allow_nan=False))
    if suite != "legacy" and "audio_mid" not in data:
        raise ValueError("Use extract_layers.py to prepare audio_mid and audio")
    if save_dir and load_dir:
        raise ValueError("Choose either training or checkpoint evaluation")
    if suite != "legacy" and split == "test" and not load_dir:
        raise ValueError("Use --load-dir with validation checkpoints for test")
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
    stats = {}
    xs = normalize(data, train, stats)
    audit = {}
    for key, ids in rows.items():
        complete = ids[mask[ids].all(1)]
        audit[key] = dict(calls=len(ids), groups=len({data[unit][i] for i in ids.tolist()}),
                          paired_groups={t: [len({data[unit][i] for i in
                              complete[data[t][complete] == label].tolist()}) for label in range(len(v))]
                              for t, v in CLASSES.items()},
                          missing=(~mask[ids]).sum(0).tolist(), paired=len(complete),
                          classes={t: torch.bincount(data[t][ids], minlength=len(v)).tolist()
                                   for t, v in CLASSES.items()},
                          paired_classes={t: torch.bincount(data[t][complete], minlength=len(v)).tolist()
                                          for t, v in CLASSES.items()})
    fingerprint = digest(json.dumps(sorted((data["record"][i], data[unit][i], k)
                                           for k, ids in rows.items() for i in ids.tolist())))
    report = dict(unit=unit, split=split, suite=suite, fingerprint=fingerprint, input_digest=input_digest(data, rows),
                  settings=dict(device="cpu", threads=torch.get_num_threads(), batch_size=BATCH_SIZE,
                                lr=LEARNING_RATE, weight_decay=.01,
                                dropout_by_mode={m+("+drop" if drop else ""): drop for m, _, drop in configs},
                                bootstrap_seed=BOOTSTRAP_SEED),
                  feature_digest=feature_digest, audit=audit, seeds=seeds,
                  epochs=epochs, bootstrap=repeats, labels=CLASSES, runs=[], summary={}, deltas=[])
    preds = {}
    report["fits"] = 0 if load_dir else len(configs) * len(seeds)
    report["evaluated"] = len(configs) * len(seeds)
    dims = [x.size(1) for x in xs[:2]]
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=False)
    for mode, tasks, drop in configs:
        model_id = mode + ("+drop" if drop else "") + ("/joint" if len(tasks) == 2 else "/single")
        for seed in seeds:
            name = f"{mode}{'_drop' if drop else ''}_{'_'.join(tasks)}_{seed}.pt"
            spec = dict(fingerprint=fingerprint, digest=report["input_digest"], dims=dims,
                        seed=seed, mode=mode, tasks=tasks, drop=drop, epochs=epochs, labels=CLASSES)
            if suite != "legacy":
                spec.update(feature_digest=feature_digest, batch_size=BATCH_SIZE, lr=LEARNING_RATE,
                            weight_decay=report["settings"]["weight_decay"])
            if load_dir:
                state = torch.load(load_dir / name, weights_only=True, map_location="cpu")
                if state["spec"] != spec or state["stats"].keys() != stats.keys() or any(
                    len(state["stats"][k]) != len(stats[k]) for k in stats
                ) or any(
                    not torch.equal(v, saved) for k in stats for v, saved in zip(stats[k], state["stats"][k])
                ):
                    raise ValueError("Checkpoint split, features or experiment mismatch")
                model = CallNet(dims, mode, tasks)
                model.load_state_dict(state["model"])
                model.eval()
                cosine = state["cosine"]
                diagnostics = state["diagnostics"]
            else:
                diagnostics = {} if suite != "legacy" else None
                model, cosine = fit(xs, data, train, mode, tasks, seed, epochs, drop, diagnostics)
                if save_dir:
                    torch.save(dict(model=model.state_dict(), spec=spec, stats=stats, cosine=cosine,
                                    diagnostics=diagnostics),
                               save_dir / name)
            with torch.no_grad():
                for condition, ids, available in conditions(mask, rows[split], mode):
                    logits, gates = predict(model, xs, ids, available)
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
                            mid_weight=float(model.mid_weight(t)) if mode in LAYER_MODES else None,
                            high_to_low=(cm[-1, 0]/cm[-1].sum()).item()
                            if t == "urgency" and cm[-1].sum() else None,
                            gate=gates[t].mean(0).tolist() if t in gates else None, cosine=cosine,
                            diagnostics=diagnostics))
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
        comparisons += [("concat/joint", m+"/joint") for m in LAYER_MODES]
        comparisons += [(m+"/joint", "task_mix/joint") for m in ("mid", "half", "shared_mix")]
        comparisons += [("half/joint", "shared_mix/joint"), ("task_mix/single", "task_mix/joint"),
                        ("concat/single", "task_mix/single"), ("concat/joint", "concat+drop/joint"),
                        ("concat+drop/joint", "task_gate+drop/joint")]
        for a, b in comparisons:
            if (a, t) not in preds or (b, t) not in preds:
                continue
            l, r = [report["summary"][f"{m}/{t}/paired"] for m in (a, b)]
            ci, high_ci, invalid = cluster_interval(preds[a, t], preds[b, t], data[t][paired],
                                  [data[unit][i] for i in paired.tolist()], len(labels), repeats, True)
            per_seed = [y["macro"] - x["macro"] for x, y in zip(
                by_key[f"{a}/{t}/paired"], by_key[f"{b}/{t}/paired"])]
            report["deltas"].append(dict(task=t, baseline=a, candidate=b, macro=r["mean"]-l["mean"],
                by_seed=per_seed, invalid=invalid, high_ci95=high_ci if t == "urgency" else None,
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
    p.add_argument("--bootstrap", type=int)
    p.add_argument("--suite", choices=SUITES, default="legacy")
    p.add_argument("--save-dir", type=Path)
    p.add_argument("--load-dir", type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output file")
    torch.set_num_threads(1)
    data = synthetic() if args.synthetic else torch.load(args.data, weights_only=True, map_location="cpu")
    if args.synthetic and args.suite != "legacy":
        data["audio_mid"] = torch.randn(data["audio"].shape, generator=torch.Generator().manual_seed(8))
    if args.bootstrap is None:
        args.bootstrap = 1000 if args.suite == "legacy" else 2000
    if args.save_dir and args.save_dir.exists():
        p.error("Use a new checkpoint directory")
    try:
        report = study(data, args.seeds, args.epochs, args.bootstrap, args.split, args.record_only,
                       args.suite, args.save_dir, args.load_dir)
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
