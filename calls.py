"""One row per call. Never use labels or identifiers as model inputs."""
import hashlib

import torch
from torch import nn

CLASSES = {"emotion": ("불안/걱정", "당황/난처", "중립", "기타부정"),
           "urgency": ("하", "중", "상")}
MODES = ("text", "audio", "sum", "concat", "late", "gate", "task_gate")
SPLITS = ("train", "valid", "test")
LAYER_MODES = ("mid", "half", "shared_mix", "task_mix")


def feature_names(data):
    return ("text", "audio", "audio_mid") if "audio_mid" in data else ("text", "audio")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def synthetic():
    rng = torch.Generator().manual_seed(119)
    n = 360
    text = torch.randn(n, 8, generator=rng)
    audio = torch.randn(n, 12, generator=rng)
    mask = torch.ones(n, 2, dtype=torch.bool)
    mask[::11, 0] = False
    mask[1::11, 1] = False
    return dict(text=text, audio=audio, mask=mask,
                emotion=(audio[:, :4] + .4 * text[:, :4]).argmax(1),
                urgency=(text[:, :3] + .3 * audio[:, :3]).argmax(1),
                record=[str(i) for i in range(n)],
                incident=[str(i // 2) for i in range(n)])


def partition(data, allow_record=False):
    records = data["record"]
    n = len(records)
    unit = "incident" if "incident" in data else "record"
    if unit == "record" and not allow_record:
        raise ValueError("Missing incident IDs. Use --record-only only for exploratory runs.")
    groups = data[unit]
    for ids in (records, groups):
        if (not isinstance(ids, (list, tuple)) or len(ids) != n
                or not all(isinstance(x, str) and x.strip() == x and x for x in ids)):
            raise ValueError("Expected one nonblank ID per call")
    if not n or len(set(records)) != n:
        raise ValueError("Duplicate record IDs or empty data")
    mask = data["mask"]
    if mask.dtype != torch.bool or mask.shape != (n, 2) or not mask.any(1).all():
        raise ValueError("Need N x 2 boolean mask and at least one input per call")
    for name in feature_names(data):
        j = int(name != "text")
        x = data[name]
        if name == "audio_mid" and x.shape != data["audio"].shape:
            raise ValueError("audio_mid and audio must have identical shapes")
        if x.ndim != 2 or x.shape[0] != n or not x.shape[1] or not x.is_floating_point():
            raise ValueError(f"Expected floating N x D {name}")
        if not torch.isfinite(x[mask[:, j]].float()).all():
            raise ValueError(f"Nonfinite present {name}")
    for name, labels in CLASSES.items():
        y = data[name]
        if y.shape != (n,) or y.dtype != torch.long or y.min() < 0 or y.max() >= len(labels):
            raise ValueError(f"Invalid {name} labels")
    assignment = {}
    given = data.get("split")
    if given is not None and len(given) != n:
        raise ValueError("Invalid split length")
    rows = {key: [] for key in SPLITS}
    for i, group in enumerate(groups):
        bucket = int(digest("119-v1:" + group)[:12], 16) % 10
        key = given[i] if given is not None else ("train" if bucket < 8 else SPLITS[bucket - 7])
        if key not in rows or assignment.setdefault(group, key) != key:
            raise ValueError("Invalid split or group leakage")
        rows[key].append(i)
    if not all(rows.values()):
        raise ValueError("Empty split. Supply a complete split manifest or more incidents.")
    # Canonical order also fixes the order of training shuffles and bootstrap draws.
    # Length first retains the original synthetic order ("2" before "10").
    for ids in rows.values():
        ids.sort(key=lambda i: (len(records[i]), records[i]))
    return {k: torch.tensor(v) for k, v in rows.items()}, unit


def normalize(data, train, stats=None):
    # Statistics only from training calls used for the paired comparison.
    xs = []
    for name in feature_names(data):
        j = int(name != "text")
        absent = ~data["mask"][:, j:j+1]
        x = data[name].float().masked_fill(absent, 0)
        sd, mean = torch.std_mean(x[train], dim=0, correction=0)
        scale = torch.where(sd > 1e-5, sd, torch.ones_like(sd))
        if stats is not None:
            stats[name] = (mean, scale)
        x = (x - mean) / scale
        x = x.masked_fill(absent, 0)
        if not torch.isfinite(x).all():
            raise ValueError(f"Nonfinite normalized {name}")
        xs.append(x)
    return xs


class CallNet(nn.Module):
    def __init__(self, dims, mode, tasks, width=32):
        super().__init__()
        if mode not in MODES + LAYER_MODES:
            raise ValueError(mode)
        if len(dims) != 2:
            raise ValueError("Pass text and audio widths. Both audio layers share a projection.")
        self.mode = mode
        self.encoders = nn.ModuleList(nn.Sequential(nn.Linear(d, width), nn.ReLU())
                                      for d in dims)
        self.shared = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU())
        # Initialize in fixed order so single and joint heads start identically.
        heads = {k: nn.Linear(width, len(v)) for k, v in CLASSES.items()}
        self.heads = nn.ModuleDict({k: heads[k] for k in tasks})
        self.theta = nn.ParameterDict()
        if mode in ("shared_mix", "task_mix"):
            for key in (["common"] if mode == "shared_mix" else tasks):
                self.theta[key] = nn.Parameter(torch.zeros(()))
        if mode == "late":
            self.audio_heads = nn.ModuleDict({k: nn.Linear(width, len(CLASSES[k])) for k in tasks})
        keys = list(tasks) if mode == "task_gate" else ["shared"] if mode == "gate" else []
        self.gates = nn.ModuleDict({k: nn.Linear(2 * width + 2, 2) for k in keys})
        for gate in self.gates.values():
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)

    def mid_weight(self, task):
        if self.mode == "shared_mix":
            return self.theta["common"].sigmoid()
        if self.mode == "task_mix":
            return self.theta[task].sigmoid()
        return {"mid": 1., "half": .5}.get(self.mode, 0.)

    def forward(self, text, audio, mask, audio_mid=None):
        if mask.dtype != torch.bool or mask.shape != (len(text), 2) or len(audio) != len(text):
            raise ValueError("Expected matching batches and N x 2 boolean mask")
        mask = mask.clone()
        if self.mode in ("text", "audio"):
            mask[:, 1 if self.mode == "text" else 0] = False
        if not mask.any(1).all():
            raise ValueError("No usable modality for this model")
        def clean(x, j):
            absent = ~mask[:, j:j+1]
            x = x.masked_fill(absent, 0)
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite present input")
            return x

        def project(x, j):
            return self.encoders[j](x).masked_fill(~mask[:, j:j+1], 0)

        txt = project(clean(text, 0), 0)
        audio = clean(audio, 1)
        if self.mode in LAYER_MODES:
            if audio_mid is None or audio_mid.shape != audio.shape:
                raise ValueError("Layer mixing requires matching audio_mid")
            mid = clean(audio_mid, 1)
            outputs = {}
            for task, head in self.heads.items():
                alpha = self.mid_weight(task)
                mixed = alpha * mid + (1 - alpha) * audio
                outputs[task] = head(self.shared(torch.cat([txt, project(mixed, 1)], 1)))
            return outputs, {}
        parts = [txt, project(audio, 1)]
        pair = torch.cat(parts, 1)
        outputs, weights = {}, {}
        for task, head in self.heads.items():
            if self.mode == "late":
                # Separate modality logits, trained together. No cross-modal hidden layer.
                zero = torch.zeros_like(parts[0])
                a = head(self.shared(torch.cat([parts[0], zero], 1)))
                b = self.audio_heads[task](self.shared(torch.cat([zero, parts[1]], 1)))
                outputs[task] = (a * mask[:, :1] + b * mask[:, 1:]) / mask.sum(1, keepdim=True)
                continue
            fused = pair
            if self.mode == "sum":
                mean = sum(parts) / mask.sum(1, keepdim=True)
                fused = torch.cat([mean, mean], 1)
            elif self.gates:
                gate = self.gates[task if self.mode == "task_gate" else "shared"]
                scores = gate(torch.cat([pair, mask.float()], 1))
                w = scores.masked_fill(~mask, -torch.inf).softmax(1)
                weights[task] = w
                # At initialization this matches concat on complete pairs.
                fused = torch.cat([x * w[:, j:j+1] for j, x in enumerate(parts)], 1)
                fused = fused * mask.sum(1, keepdim=True)
            outputs[task] = head(self.shared(fused))
        return outputs, weights
