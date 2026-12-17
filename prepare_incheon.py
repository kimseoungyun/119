"""Prepare AI Hub 71768 Incheon ZIPs. Never infer an incident ID from a recording."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unicodedata
import zipfile

CATEGORIES = ("구급", "구조", "기타", "화재")
KEYS = {f"{prefix}_인천_{cat}.zip": str(start + offset)
        for prefix, start in (("TS", 539623), ("TL", 539687), ("VS", 539699), ("VL", 539711))
        for offset, cat in enumerate(CATEGORIES)}


def unpack(source, target, events=None):
    if target.exists():
        raise ValueError("Choose a new prepared directory")
    files = {}
    for f in source.rglob("*"):
        key = unicodedata.normalize("NFC", f.name)
        if key in KEYS and f.is_file():
            if key in files:
                raise ValueError(f"Duplicate archive {key}")
            files[key] = f
    missing = KEYS.keys() - files.keys()
    if missing:
        raise ValueError(f"Need these Incheon files: {sorted(missing)}")
    mapping = {}
    if events:
        with events.open(encoding="utf-8-sig", newline="") as stream:
            for item in csv.DictReader(stream):
                rid, group = item["recordId"].strip(), item["incidentId"].strip()
                if not group or not rid or rid in mapping:
                    raise ValueError("Check incident mapping")
                mapping[rid] = group
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        root = Path(temp) / "prepared"
        (root/"wav").mkdir(parents=True)
        (root/"labels").mkdir()
        calls, audio, matched, groups = {}, {}, set(), {}
        for key in sorted(files):
            sound = key[1] == "S"
            suffix = ".wav" if sound else ".json"
            directory = root / ("wav" if sound else "labels")
            count = 0
            with zipfile.ZipFile(files[key], metadata_encoding="cp949") as z:
                for entry in z.infolist():
                    name = entry.filename.replace(chr(92), "/").rsplit("/", 1)[-1]
                    if not name.lower().endswith(suffix) or name.startswith("._"):
                        continue
                    out = directory / name
                    if (not name.endswith(suffix) or ":" in name or out.exists()
                            or entry.file_size > 128 * 1024**2):
                        raise ValueError(f"Unexpected name, duplicate or oversized member in {key}")
                    with z.open(entry) as src, out.open("xb") as dst:
                        shutil.copyfileobj(src, dst, length=1024*1024)
                    count += 1
                    if sound:
                        audio[name] = key[0]
                        continue
                    obj = json.loads(out.read_text(encoding="utf-8-sig"))
                    rid = str(obj.get("recordId") or "").strip()
                    wav = obj["audioPath"].replace(chr(92), "/").split("/")[-1]
                    if not rid or rid in calls or wav in matched or (events and rid not in mapping):
                        raise ValueError("Missing mapping or duplicate recording/audio reference")
                    group = mapping[rid] if events else rid
                    if groups.setdefault(group, key[0]) != key[0]:
                        raise ValueError("Incident crosses official train and validation sets")
                    matched.add(wav)
                    calls[rid] = (group, wav, key[0])
            if not count:
                raise ValueError(f"No {suffix} in {key}")
            print(key, count, flush=True)
        if matched != audio.keys() or (events and mapping.keys() != calls.keys()):
            raise ValueError("Label, WAV or incident list does not match")
        with (root/"split.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["recordId", "incidentId", "split"] if events else ["recordId", "split"])
            for rid, (group, wav, origin) in sorted(calls.items()):
                if audio[wav] != origin:
                    raise ValueError("WAV and label are in different official sets")
                bucket = int(hashlib.sha256(("119-dev-v1:"+group).encode()).hexdigest(), 16) % 10
                split = "test" if origin == "V" else ("valid" if bucket == 0 else "train")
                writer.writerow([rid, group, split] if events else [rid, split])
        (root/"unit").write_text("incident" if events else "record", encoding="ascii")
        root.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--keys", action="store_true")
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path)
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--events", type=Path)
    kind.add_argument("--record-only", action="store_true")
    args = p.parse_args()
    if args.keys:
        print(",".join(KEYS.values()))
    elif not (args.source and args.out and (args.events or args.record_only)):
        p.error("Specify --source, --out and --events or --record-only")
    else:
        unpack(args.source, args.out, args.events)
