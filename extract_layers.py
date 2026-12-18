"""Extract frozen KcELECTRA and XLS-R features without sending any call data."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from importlib.metadata import version

import numpy as np
import torch
from scipy.signal import resample_poly
from transformers import AutoTokenizer, ElectraModel, Wav2Vec2Model

from calls import partition
from prepare_calls import clips, decode_wav, manifest_rows, read_manifest

MODELS = {"text": "beomi/KcELECTRA-base", "audio": "facebook/wav2vec2-xls-r-300m"}
RATE = 16000
MAX_SAMPLES = 10 * RATE


def fetch_models(root):
    """Separate networked setup step. Resolve and pin one snapshot per encoder."""
    from huggingface_hub import model_info, snapshot_download
    for key, repo in MODELS.items():
        folder = root / key
        if (folder / "revision.txt").exists():
            print("Using existing snapshot", key)
            continue
        if folder.exists() and any(folder.iterdir()) and not (folder / ".cache").is_dir():
            raise ValueError(f"Use a new model directory for {key}")
        info = model_info(repo)
        files = {s.rfilename for s in info.siblings}
        weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
        if weights not in files:
            raise ValueError(f"Check weight layout for {repo}")
        snapshot_download(repo, revision=info.sha, local_dir=folder,
                          allow_patterns=[weights, "*.json", "*.txt", "*.model"])
        (folder / "revision.txt").write_text(info.sha, encoding="ascii")


def provenance(folder):
    hashes = {}
    for path in sorted(folder.iterdir()):
        if path.is_file():
            with path.open("rb") as f:
                hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    rev = folder / "revision.txt"
    return {"sha256": hashes, "revision": rev.read_text().strip() if rev.exists() else "local"}


def load_frozen(cls, folder, device):
    model, info = cls.from_pretrained(folder, local_files_only=True, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError(f"Missing or incompatible {cls.__name__} weights")
    return model.eval().requires_grad_(False).to(device)


def raw_manifest(labels, wav_root, groups, record_only):
    """Pair extracted AI Hub JSON/WAV by audioPath, with explicit incident mapping."""
    if not groups and not record_only:
        raise ValueError("Supply --groups or --record-only")
    mapping = {}
    if groups:
        with groups.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"recordId", "split" if record_only else "incidentId"}
            if not required.issubset(reader.fieldnames or []) or (
                    record_only and "incidentId" in reader.fieldnames):
                raise ValueError("Use recordId,split for record-only or recordId,incidentId for events")
            for item in reader:
                rid = item["recordId"].strip()
                if not rid or rid in mapping:
                    raise ValueError("Invalid or duplicate mapping key")
                mapping[rid] = item
    wavs = {}
    for path in wav_root.rglob("*"):
        if path.suffix.lower() == ".wav" and path.is_file():
            if path.name in wavs:
                raise ValueError("Ambiguous WAV basename")
            wavs[path.name] = path
    rows, spans = [], []
    for path in sorted(labels.rglob("*.json")):
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        rid = str(obj.get("recordId") or "").strip()
        if not rid or (groups and rid not in mapping):
            raise ValueError("Missing record or mapping")
        name = obj["audioPath"].replace(chr(92), "/").split("/")[-1]
        if name not in wavs:
            raise ValueError("Referenced WAV missing")
        turns = obj.get("utterances", obj.get("utterences"))
        if not isinstance(turns, list) or any(str(t.get("speaker")) not in ("0", "1") for t in turns):
            raise ValueError("Invalid utterance/speaker schema")
        caller = sorted((t for t in turns if str(t["speaker"]) == "1"), key=lambda t: int(t["startAt"]))
        segments = [(int(t["startAt"]), int(t["endAt"])) for t in caller]
        if not segments or any(a < 0 or b <= a or (i and a < segments[i-1][1])
                               for i, (a, b) in enumerate(segments)):
            raise ValueError("Check caller turns and millisecond timestamps")
        row = dict(recordId=rid, audio_path=name, text=" ".join(t["text"] or "" for t in caller),
                   sentiment=obj["sentiment"], urgencyLevel=obj["urgencyLevel"])
        if groups:
            if not record_only:
                row["incidentId"] = mapping[rid]["incidentId"]
            if "split" in mapping[rid]:
                row["split"] = mapping[rid]["split"]
        rows.append(row)
        spans.append(segments)
    if not rows or (groups and len(rows) != len(mapping)):
        raise ValueError("Empty or unmatched raw labels")
    rows, data, owner = manifest_rows(rows, "incidentId", record_only)

    def source():
        for name, i in owner.items():
            signal, sr = decode_wav(wavs[name].read_bytes())
            bounds = [(round(a*sr/1000), round(b*sr/1000)) for a, b in spans[i]]
            if bounds[-1][1] > len(signal):
                raise ValueError("Caller segment exceeds WAV duration")
            yield i, np.concatenate([signal[a:b] for a, b in bounds]), sr
    return rows, data, owner, source()


def validate_manifest(rows, data, owner, record_only):
    present = torch.zeros(len(rows), 2, dtype=torch.bool)
    present[:, 0] = torch.tensor([bool(r["text"].strip()) for r in rows])
    present[list(owner.values()), 1] = True
    data["mask"] = present
    dummy = torch.zeros(len(rows), 1)
    splits, unit = partition(dict(data, audio=dummy, text=dummy), record_only)
    for key, ids in splits.items():
        complete = ids[present[ids].all(1)]
        print(unit, key, len(ids), "paired", len(complete),
              "emotion", data["emotion"][complete].bincount(minlength=4).tolist(),
              "urgency", data["urgency"][complete].bincount(minlength=3).tolist())
        if not len(complete) or (key == "train" and
                (data["emotion"][complete].unique().numel() < 4 or
                 data["urgency"][complete].unique().numel() < 3)):
            raise ValueError("Check paired coverage and training labels")


@torch.inference_mode()
def encode_text(text, tokenizer, model):
    tokens = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
    if not tokens:
        raise ValueError("Nonempty text produced no tokens")
    size = 128 - tokenizer.num_special_tokens_to_add(pair=False)
    total = torch.zeros(model.config.hidden_size, device=model.device)
    for start in range(0, len(tokens), size):
        block = tokens[start:start+size]
        ids = tokenizer.build_inputs_with_special_tokens(block)
        # Electra/BERT adds CLS and SEP. Pool only the original token positions.
        if ids[1:-1] != block:
            raise ValueError("Unexpected KcELECTRA special tokens")
        hidden = model(torch.tensor([ids], device=model.device)).last_hidden_state
        total += hidden[0, 1:-1].float().sum(0)
    return (total / len(tokens)).cpu()


@torch.inference_mode()
def encode_audio(signal, sr, model):
    if sr != RATE:
        gcd = math.gcd(sr, RATE)
        signal = resample_poly(signal, RATE // gcd, sr // gcd)
    if len(signal) < 400:
        raise ValueError("Clip shorter than the 25 ms XLS-R receptive field")
    # Equal chunks keep the final fragment usable. No padding or frame truncation.
    total = torch.zeros(2, model.config.hidden_size, device=model.device)
    frames = 0
    for chunk in np.array_split(signal, math.ceil(len(signal)/MAX_SAMPLES)):
        x = torch.as_tensor(chunk, dtype=torch.float32, device=model.device)
        x = (x - x.mean()) * (x.var(correction=0) + 1e-7).rsqrt()
        states = model(x[None], output_hidden_states=True).hidden_states
        if states[8].shape != states[24].shape or not states[24].size(1):
            raise ValueError("Invalid or unequal audio frame counts")
        for i, layer in enumerate((8, 24)):
            total[i] += states[layer][0].float().sum(0)
        frames += states[24].size(1)
        del states
    return total.cpu(), frames


def extract(rows, data, source, root, device, record_only, scope, widths=(768, 1024)):
    opts = dict(local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(root / "text", **opts)
    text_net = load_frozen(ElectraModel, root / "text", device)
    if (text_net.config.num_hidden_layers, text_net.config.hidden_size) != (12, widths[0]):
        raise ValueError("Expected KcELECTRA-base dimensions")
    data["text"] = torch.zeros(len(rows), widths[0])
    for i, row in enumerate(rows):
        if data["mask"][i, 0]:
            data["text"][i] = encode_text(row["text"], tokenizer, text_net)
    del text_net
    audio_net = load_frozen(Wav2Vec2Model, root / "audio", device)
    if (audio_net.config.num_hidden_layers, audio_net.config.hidden_size) != (24, widths[1]):
        raise ValueError("Expected XLS-R 300M dimensions")
    sums = torch.zeros(len(rows), 2, widths[1])
    frames = torch.zeros(len(rows), dtype=torch.long)
    for counter, (i, signal, sr) in enumerate(source, 1):
        pooled, n = encode_audio(signal, sr, audio_net)
        sums[i] += pooled
        frames[i] += n
        if counter % 500 == 0:
            print("Encoded clips", counter, flush=True)
    if not torch.equal(frames > 0, data["mask"][:, 1]):
        raise ValueError("Missing audio after extraction")
    sums /= frames.clamp_min(1)[:, None, None]
    data["audio_mid"], data["audio"] = sums[:, 0].contiguous(), sums[:, 1].contiguous()
    data["features"] = dict(pipeline="caller-layers-v1", ids=MODELS, layers=[8, 24], scope=scope, sample_rate=RATE,
                            versions={p: version(p) for p in ("torch", "numpy", "scipy", "transformers")},
                            token_limit=128, chunk_samples=MAX_SAMPLES, device=device,
                            models={k: provenance(root / k) for k in MODELS})
    partition(data, record_only)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--fetch", action="store_true")
    src.add_argument("--csv", type=Path)
    src.add_argument("--labels", type=Path)
    p.add_argument("--tar", type=Path)
    p.add_argument("--wav-root", type=Path)
    p.add_argument("--groups", type=Path)
    p.add_argument("--record-only", action="store_true")
    p.add_argument("--scope", choices=["caller", "dialogue"])
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.fetch:
        if not args.models:
            p.error("Specify --models")
        return fetch_models(args.models)
    if not args.check_only and (not args.models or not args.out or args.out.exists()
                                or args.out.suffix != ".pt"):
        p.error("Provide --models and a new --out file ending in .pt")
    if args.csv:
        if not args.tar or not args.scope or args.groups or args.wav_root:
            p.error("CSV requires --tar and --scope, with incident mapping in CSV")
        rows, data, owner = read_manifest(args.csv, record_only=args.record_only)
        source = ((i, *decode_wav(raw)) for i, raw in clips(args.tar, owner))
    else:
        if not args.wav_root or args.tar or args.scope:
            p.error("Raw labels require --wav-root and always use caller turns")
        args.scope = "caller"
        rows, data, owner, source = raw_manifest(args.labels, args.wav_root, args.groups, args.record_only)
    validate_manifest(rows, data, owner, args.record_only)
    if args.check_only:
        for _, signal, sr in source:
            if len(signal) * RATE < sr * 400:
                raise ValueError("Clip too short")
        print("Manifest and WAV check passed")
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Check the server PyTorch build or choose cpu.")
    extract(rows, data, source, args.models, args.device, args.record_only, args.scope)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as out:
        torch.save(data, out)
    print("Saved", len(rows), "calls")
    if args.device == "cuda":
        print("Peak GPU MiB", round(torch.cuda.max_memory_allocated() / 2**20, 1))


if __name__ == "__main__":
    main()
