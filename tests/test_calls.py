import csv
import io
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import torch

from calls import CLASSES, MODES, CallNet, normalize, partition, synthetic
from experiment import cluster_interval, conditions, fit, metrics, study
from prepare_calls import paths, prepare
from report_calls import render


def fixture(root):
    table, archive = root / "calls.csv", root / "audio.tar"
    with table.open("w", newline="", encoding="utf8") as stream, tarfile.open(archive, "w") as tar:
        writer = csv.writer(stream)
        writer.writerow(["recordId", "incidentId", "text", "audio_split_list",
                         "sentiment", "urgencyLevel", "split"])
        for i in range(60):
            name = f"{i}.wav"
            split = "train" if i < 36 else "valid" if i < 48 else "test"
            writer.writerow([i, i//2, "가상 사례 " + str(i%5) if i != 36 else "",
                             repr([name] if i != 37 else []),
                             CLASSES["emotion"][i%4], CLASSES["urgency"][i%3], split])
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setparams((1, 2, 8000, 0, "NONE", ""))
                w.writeframes((np.sin(np.arange(800)*(.1+i*.01))*9000).astype("<i2").tobytes())
            item = tarfile.TarInfo("audio/" + name)
            item.size = buf.tell()
            buf.seek(0)
            tar.addfile(item, buf)
    return table, archive


class TestCalls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_groups(self):
        d = synthetic()
        rows, unit = partition(d)
        groups = [{d[unit][i] for i in ids.tolist()} for ids in rows.values()]
        self.assertEqual(sum(map(len, groups)), len(set(d[unit])))
        self.assertEqual(rows["valid"].tolist(), partition(d)[0]["valid"].tolist())
        d["split"] = ["train", "valid", "test"] * 120
        with self.assertRaisesRegex(ValueError, "leakage"):
            partition(d)
        del d["incident"]
        with self.assertRaisesRegex(ValueError, "incident"):
            partition(d)
        self.assertEqual(partition(d, True)[1], "record")
        d["record"][1] = d["record"][0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            partition(d, True)

    def test_validation_and_train_only_stats(self):
        d = synthetic()
        ids = partition(d)[0]["train"]
        train = ids[d["mask"][ids].all(1)]
        before = normalize(d, train)[0]
        d["text"][partition(d)[0]["valid"]] += 100
        torch.testing.assert_close(before[train], normalize(d, train)[0][train])
        for key, value in [("emotion", 4), ("urgency", -1), ("mask", False),
                           ("audio", float("nan"))]:
            bad = synthetic()
            bad[key][0] = value
            with self.assertRaises(ValueError):
                partition(bad)

    def test_masks_gradients_and_gate(self):
        x, y = torch.randn(6, 8), torch.randn(6, 12)
        for mode in MODES:
            with self.subTest(mode=mode):
                model = CallNet((8, 12), mode, CLASSES)
                mask = torch.ones(6, 2, dtype=torch.bool)
                if mode != "text":
                    mask[0, 0] = False
                if mode != "audio":
                    mask[1, 1] = False
                out, gates = model(x, y, mask)
                changed, _ = model(x.masked_fill(~mask[:, :1], float("nan")),
                                   y.masked_fill(~mask[:, 1:], float("nan")), mask)
                for k in CLASSES:
                    torch.testing.assert_close(out[k], changed[k])
                    self.assertEqual(out[k].shape, (6, len(CLASSES[k])))
                for w in gates.values():
                    torch.testing.assert_close(w.sum(1), torch.ones(6))
                    self.assertTrue((w[~mask] == 0).all())
                sum(v.square().mean() for v in out.values()).backward()
                for layer in [*model.heads.values(), *model.gates.values()]:
                    self.assertTrue(torch.isfinite(layer.weight.grad).all())
                    self.assertGreater(layer.weight.grad.abs().sum(), 0)
                with self.assertRaises(ValueError):
                    model(x, y, torch.zeros_like(mask))

    def test_metrics_and_cluster_pairing(self):
        cm = torch.tensor([[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        macro, weighted, recall = metrics(cm)
        self.assertAlmostEqual(macro.item(), (.5 + .8 + 2/3)/3)
        self.assertAlmostEqual(macro.item(), weighted.item())
        self.assertEqual(recall.tolist(), [.5, 1, .5])
        y = torch.tensor([0, 1, 2, 1])
        self.assertEqual(cluster_interval([y], [y], y, ["a","a","b","c"], 3, 20), [0., 0.])

    def test_single_input_and_initial_gate(self):
        x, y = torch.randn(5, 8), torch.randn(5, 12)
        mask = torch.ones(5, 2, dtype=torch.bool)
        def predict(mode, text, audio):
            torch.manual_seed(7)
            return CallNet((8, 12), mode, CLASSES)(text, audio, mask)[0]
        torch.testing.assert_close(predict("text", x, y), predict("text", x, y + 100))
        torch.testing.assert_close(predict("audio", x, y), predict("audio", x + 100, y))
        torch.testing.assert_close(predict("concat", x, y), predict("task_gate", x, y))

    def test_report(self):
        r = study(synthetic(), [7], 1, 8, split="test")
        r.update(source="SYNTHETIC ONLY", torch=str(torch.__version__))
        md = render(r)
        self.assertIn("합성 검증 전용", md)
        self.assertIn("hide_text", md)
        self.assertIn("missing_audio", md)
        self.assertIn("gate/joint → task_gate/joint", md)
        for task in CLASSES:
            comparisons = [(d["baseline"], d["candidate"]) for d in r["deltas"] if d["task"] == task]
            self.assertEqual(len(comparisons), 16)
            self.assertEqual(len(set(comparisons)), len(comparisons))

    def test_order_and_missing_payload_do_not_change_results(self):
        d = synthetic()
        first = study(d, [7], 1, 8)
        d["audio"][~d["mask"][:, 1]] = float("nan")
        d["text"][~d["mask"][:, 0]] = float("inf")
        reversed_data = {k: v.flip(0) if torch.is_tensor(v) else v[::-1] for k, v in d.items()}
        self.assertEqual(first, study(reversed_data, [7], 1, 8))
        d["audio"][0, 0] += 1
        changed = study(d, [7], 1, 8)
        self.assertEqual(first["fingerprint"], changed["fingerprint"])
        self.assertNotEqual(first["input_digest"], changed["input_digest"])
        for seeds in ([], [7, 7], [-1, 7]):
            with self.assertRaises(ValueError):
                study(d, seeds, 1, 8)

    def test_reject_broadcast_masks_and_corrupt_references(self):
        net = CallNet((8, 12), "concat", CLASSES)
        x, y = torch.ones(2, 8), torch.ones(2, 12)
        for mask in (torch.ones(1, 2, dtype=torch.bool), torch.ones(2, 2)):
            with self.assertRaises(ValueError):
                net(x, y, mask)
        with self.assertRaises(ValueError):
            net(x * float("inf"), y, torch.ones(2, 2, dtype=torch.bool))
        for value in ("['']", "['ok.wav', '  ']", "[bad"):
            with self.assertRaises(ValueError):
                paths({"audio_split_list": value})
        with self.assertRaises(ValueError):
            paths({"audio_split_list": "[]", "audio_path": "x.wav"})
        self.assertEqual(paths({"audio_split_list": "[]"}), [])

    @torch.no_grad()
    def test_cpu_reference_batch_for_device_comparison(self):
        # Match call_bench.py's synthetic reference without requiring OpenVINO or a device.
        d = synthetic()
        rows, _ = partition(d)
        train = rows["train"][d["mask"][rows["train"]].all(1)]
        xs = normalize(d, train)
        original = d["mask"].clone()
        for mode in ("concat", "task_gate"):
            with torch.enable_grad():
                net, _ = fit(xs, d, train, mode, tuple(CLASSES), 119, 30, .2)
            batches = list(conditions(d["mask"], rows["valid"], mode))
            self.assertEqual([(k, len(i)) for k, i, _ in batches], [
                ("paired", 28), ("hide_text", 28), ("missing_text", 3),
                ("hide_audio", 28), ("missing_audio", 5)])
            ids = torch.cat([i for _, i, _ in batches])
            mask = torch.cat([m for _, _, m in batches])
            self.assertEqual(len(ids.unique()), 36)
            self.assertTrue(mask.any(1).all())
            def logits(idx, available):
                outputs, _ = net(xs[0][idx], xs[1][idx], available.float() > .5)
                return torch.cat([outputs["emotion"], outputs["urgency"]], 1)
            together = logits(ids, mask)
            self.assertEqual(together.shape, (92, 7))
            self.assertTrue(torch.isfinite(together).all())
            separate = torch.cat([logits(i, m) for _, i, m in batches])
            torch.testing.assert_close(together, separate, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(original, d["mask"])

    def test_tar_to_full_grid(self):
        with tempfile.TemporaryDirectory() as path:
            table, archive = fixture(Path(path))
            with self.assertRaises(ValueError):
                prepare(table, archive, group_col="recordId")
            d = prepare(table, archive)
            self.assertEqual(d["mask"][36:38].tolist(), [[False, True], [True, False]])
            self.assertEqual(d["audio"].shape, (60, 48))
            report = study(d, [7, 17], 1, 8)
            self.assertEqual(report["fits"], 40)
            self.assertEqual(report["audit"]["valid"]["paired"], 10)
            summary = report["summary"]
            self.assertEqual(summary["gate/joint/emotion/hide_audio"]["n"], 10)
            self.assertEqual(summary["gate/joint/emotion/missing_audio"]["n"], 1)
            self.assertNotIn("audio/joint/emotion/hide_audio", summary)
            self.assertEqual(report, study(d, [7, 17], 1, 8))
            raw = table.read_text(encoding="utf8")
            for old, new in [("1.wav", "0.wav"), ("1.wav", "x.wav"), ("중립", "unknown")]:
                table.write_text(raw.replace(old, new, 1), encoding="utf8")
                with self.assertRaises(ValueError):
                    prepare(table, archive)
