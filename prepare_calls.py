"""Local CSV + WAV TAR adapter. CPU features, no pretrained weights or network."""
import argparse
import ast
import csv
import io
import tarfile
import wave
from pathlib import Path

import numpy as np
import torch

from calls import CLASSES, digest, partition


def text_vector(text):
    text = " ".join(text.split())
    vec = np.zeros(1024, dtype=np.float32)
    for size in (1, 2, 3):
        for i in range(len(text) - size + 1):
            vec[int(digest(text[i:i+size])[:8], 16) % len(vec)] += 1
    return vec / max(1., np.linalg.norm(vec))


def decode_wav(raw):
    # Mean and standard deviation of 24 log spectrum bands below 4 kHz.
    with wave.open(io.BytesIO(raw), "rb") as wav:
        sr, channels, frames = wav.getframerate(), wav.getnchannels(), wav.getnframes()
        if wav.getsampwidth() != 2 or sr < 8000 or not frames:
            raise ValueError("Expected nonempty PCM16 WAV at >= 8 kHz")
        pcm = np.frombuffer(wav.readframes(frames), dtype="<i2")
        if pcm.size != frames * channels:
            raise ValueError("Truncated WAV")
        signal = pcm.reshape(-1, channels).mean(1) / 32768.
    return signal, sr


def audio_vector(raw):
    signal, sr = decode_wav(raw)
    width = round(.025 * sr)
    signal = np.pad(signal, (0, max(0, width - len(signal))))
    windows = np.lib.stride_tricks.sliding_window_view(signal, width)[::round(.01 * sr)]
    power = abs(np.fft.rfft(windows * np.hanning(width), axis=1))[:, :96] ** 2
    bands = np.log1p(power.reshape(len(windows), 24, 4).mean(2))
    return np.r_[bands.mean(0), bands.std(0)].astype("float32")


def paths(row):
    value = row.get("audio_split_list") or ""
    single = (row.get("audio_path") or "").strip()
    if value.strip() and single:
        raise ValueError("Use only one audio reference column per row")
    try:
        items = ast.literal_eval(value) if value.strip() else ([single] if single else [])
    except (ValueError, SyntaxError) as exc:
        raise ValueError("Invalid audio list") from exc
    if not isinstance(items, (list, tuple)) or not all(isinstance(x, str) and x.strip() for x in items):
        raise ValueError("Invalid audio list")
    return [x.replace(chr(92), "/").split("/")[-1] for x in items]


def read_manifest(csv_path, group_col="incidentId", record_only=False):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        if len(fields) != len(reader.fieldnames or []):
            raise ValueError("Duplicate CSV columns")
        if not record_only and group_col == "recordId":
            raise ValueError("Use --record-only for record IDs")
        required = {"recordId", "text", "sentiment", "urgencyLevel"}
        if not record_only:
            required.add(group_col)
        if not required <= fields or not fields.intersection({"audio_split_list", "audio_path"}):
            raise ValueError("Check required CSV columns and incident ID mapping")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty CSV")
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("CSV row length does not match header")
    return manifest_rows(rows, group_col, record_only)


def manifest_rows(rows, group_col, record_only):
    data = {}
    for key, col in (("record", "recordId"), ("incident", group_col)):
        if key == "incident" and record_only:
            continue
        values = [r[col].strip() for r in rows]
        if not all(values):
            raise ValueError(f"Blank {col}")
        data[key] = [digest(v) for v in values]
    if "split" in rows[0]:
        data["split"] = [r["split"].strip() for r in rows]
    for task, col in (("emotion", "sentiment"), ("urgency", "urgencyLevel")):
        labels = CLASSES[task]
        if any(r[col].strip() not in labels for r in rows):
            raise ValueError(f"Missing or unknown {col}")
        data[task] = torch.tensor([labels.index(r[col].strip()) for r in rows])
    owner = {}
    for i, row in enumerate(rows):
        for name in paths(row):
            if not name or name in owner:
                raise ValueError("Duplicate or empty WAV basename in CSV")
            owner[name] = i
    return rows, data, owner


def clips(tar_path, owner):
    seen = set()
    with tarfile.open(tar_path, "r|*") as archive:
        for item in archive:
            name = item.name.replace(chr(92), "/").split("/")[-1]
            if name not in owner:
                continue
            if name in seen or not item.isfile() or item.size > 128 * 1024**2:
                raise ValueError("Ambiguous or unsupported WAV member")
            seen.add(name)
            yield owner[name], archive.extractfile(item).read()
    if len(seen) != len(owner):
        raise ValueError(f"{len(owner) - len(seen)} referenced clips missing from archive")


def prepare(csv_path, tar_path, group_col="incidentId", record_only=False):
    rows, data, owner = read_manifest(csv_path, group_col, record_only)
    data["features"] = "char-hash-1024 + log-spectrum-48 v1"
    audio = np.zeros((len(rows), 48), dtype=np.float32)
    count = np.zeros(len(rows), dtype=int)
    for i, raw in clips(tar_path, owner):
        audio[i] += audio_vector(raw)
        count[i] += 1
    data["audio"] = torch.from_numpy(audio / np.maximum(count[:, None], 1)).float()
    data["text"] = torch.from_numpy(np.stack([text_vector(r["text"]) for r in rows]))
    data["mask"] = torch.stack([torch.tensor([bool(r["text"].strip()) for r in rows]),
                                torch.from_numpy(count > 0)], 1)
    partition(data, record_only)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--tar", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--group-col", default="incidentId")
    p.add_argument("--record-only", action="store_true")
    args = p.parse_args()
    if args.out.suffix != ".pt" or args.out.exists():
        p.error("Use a new .pt path")
    data = prepare(args.csv, args.tar, args.group_col, args.record_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        torch.save(data, f)
    print("Calls:", len(data["record"]), "Missing text/audio:", (~data["mask"]).sum(0).tolist())
