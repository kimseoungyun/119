import csv
import importlib.util
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import torch

from calls import CLASSES, CallNet, normalize, partition, synthetic
from experiment import plan, study
from report_calls import render


class LayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_shared_projection_and_independent_gradients(self):
        torch.manual_seed(7)
        x, a, mid = torch.randn(9, 8), torch.randn(9, 12), torch.randn(9, 12)
        mask = torch.ones(9, 2, dtype=torch.bool)
        mask[0, 1] = False
        net = CallNet((8, 12), "task_mix", CLASSES)
        with self.assertRaises(ValueError):
            net(x, a, mask)
        expected = CallNet((8, 12), "concat", CLASSES)
        expected.load_state_dict(net.state_dict(), strict=False)
        logits, _ = net(x, a, mask, mid)
        torch.testing.assert_close(logits, expected(x, (mid + a) / 2, mask)[0])
        for task in CLASSES:
            net.zero_grad()
            logits[task].square().sum().backward(retain_graph=True)
            self.assertGreater(net.theta[task].grad.abs(), 0)
            self.assertIsNone(net.theta[next(k for k in CLASSES if k != task)].grad)
        with torch.no_grad():
            net.theta["emotion"].fill_(30.)
            net.theta["urgency"].fill_(-30.)
        mid[0] = float("nan")
        logits, _ = net(x, a, mask, mid)
        torch.testing.assert_close(logits["emotion"], expected(x, mid, mask)[0]["emotion"])
        torch.testing.assert_close(logits["urgency"], expected(x, a, mask)[0]["urgency"])
        self.assertEqual(len(CallNet((8, 12), "shared_mix", CLASSES).theta), 1)

    def test_train_only_normalization_and_checkpoint(self):
        d = synthetic()
        with self.assertRaisesRegex(ValueError, "audio_mid"):
            study(d, [7], 1, 8, suite="pair")
        d["audio_mid"] = d["audio"] * 7 + 3
        rows, _ = partition(d)
        ids = rows["train"][d["mask"][rows["train"]].all(1)]
        xs = normalize(d, ids)
        torch.testing.assert_close(xs[1], xs[2])
        d["audio_mid"][rows["test"]] += 2
        torch.testing.assert_close(normalize(d, ids)[2][ids], xs[2][ids])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"heads"
            r = study(d, [7], 1, 8, suite="layers", save_dir=out)
            self.assertEqual(r["fits"], 18)
            self.assertEqual(len(plan("full")), 22)
            self.assertEqual(len(list(out.glob("*.pt"))), 18)
            reread = study(d, [7], 1, 8, suite="layers", load_dir=out)
            self.assertEqual(r["runs"], reread["runs"])
            test = study(d, [7], 1, 8, "test", suite="pair", load_dir=out)
            self.assertEqual(test["fits"], 0)
            self.assertEqual(len(test["deltas"]), 2)
            self.assertIn("task_mix/joint", render(dict(test, torch="cpu", source="SYNTHETIC ONLY")))
            d["audio_mid"][0, 0] += 1
            with self.assertRaisesRegex(ValueError, "mismatch"):
                study(d, [7], 1, 8, "test", suite="pair", load_dir=out)

    def test_production_widths(self):
        inputs = torch.randn(4, 768), torch.randn(4, 1024), torch.ones(4, 2, dtype=torch.bool)
        for mode in ("concat", "task_mix"):
            net = CallNet((768, 1024), mode, CLASSES)
            outputs, _ = net(*inputs, torch.randn(4, 1024))
            self.assertEqual(outputs["urgency"].shape, (4, 3))
            self.assertEqual(outputs["emotion"].shape, (4, 4))
            self.assertEqual(sum(p.numel() for p in net.parameters()), 59719 + 2*(mode == "task_mix"))


@unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("scipy"),
                     "Install requirements-encoders.txt for offline encoder tests")
class EncoderTests(unittest.TestCase):
    def test_offline_transformers_and_raw_calls(self):
        from transformers import ElectraConfig, ElectraModel, ElectraTokenizerFast
        from transformers import Wav2Vec2Config, Wav2Vec2Model
        from extract_layers import raw_manifest, validate_manifest, extract, encode_audio, encode_text
        torch.set_num_threads(1)
        torch.manual_seed(119)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root/"labels"
            labels.mkdir()
            text = root/"text"
            text.mkdir()
            vocab = text/"vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n가\n나\n", encoding="utf8")
            tokenizer = ElectraTokenizerFast(vocab_file=str(vocab))
            tokenizer.save_pretrained(text)
            common = dict(hidden_size=8, intermediate_size=16, num_attention_heads=2)
            net = ElectraModel(ElectraConfig(**common, num_hidden_layers=12, embedding_size=8,
                                             vocab_size=len(tokenizer))).eval()
            net.save_pretrained(text)
            sentence = "가 " * 126 + "나"
            pooled = encode_text(sentence, tokenizer, net)
            reference = (126*encode_text("가 "*126, tokenizer, net) + encode_text("나", tokenizer, net))/127
            torch.testing.assert_close(pooled, reference)
            wav = Wav2Vec2Model(Wav2Vec2Config(**common, num_hidden_layers=24,
                conv_dim=(8,)*7, num_conv_pos_embedding_groups=2, num_conv_pos_embeddings=8,
                feat_extract_norm="layer", do_stable_layer_norm=True, mask_time_prob=0.)).eval()
            wav.save_pretrained(root/"audio")
            wav.requires_grad_(False)
            for length in (159999, 160000, 160001):
                wave_in = np.sin(np.arange(length)*.011)
                pooled, frames = encode_audio(wave_in, 16000, wav)
                pieces = [wave_in] if length <= 160000 else [wave_in[:80001], wave_in[80001:]]
                expected = []
                for piece in pieces:
                    x = torch.tensor(piece, dtype=torch.float32)
                    x = (x-x.mean())*(x.var(correction=0)+1e-7).rsqrt()
                    states = wav(x[None], output_hidden_states=True).hidden_states
                    expected.append(torch.stack([states[k][0] for k in (8, 24)]))
                self.assertEqual(frames, sum(1+(len(p)-400)//320 for p in pieces))
                torch.testing.assert_close(pooled/frames, torch.cat(expected, dim=1).mean(1))
            with self.assertRaisesRegex(ValueError, "shorter"):
                encode_audio(wave_in[:399], 16000, wav)
            signal = np.sin(np.arange(1600)*.1)
            pooled, frames = encode_audio(signal, 16000, wav)
            x = torch.tensor(signal, dtype=torch.float32)
            ref = wav(((x-x.mean())/(x.var(correction=0)+1e-7).sqrt())[None],
                      output_hidden_states=True).hidden_states
            for j, layer in enumerate([8, 24]):
                torch.testing.assert_close(pooled[j]/frames, ref[layer][0].mean(0))
            with (root/"groups.csv").open("w", newline="", encoding="utf8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["recordId", "incidentId", "split"])
                for i in range(12):
                    writer.writerow([i, i//2, "train" if i < 8 else "valid" if i < 10 else "test"])
                    obj = dict(recordId=str(i), audioPath=f"dir/{i}.wav",
                               sentiment=CLASSES["emotion"][i%4], urgencyLevel=CLASSES["urgency"][i%3],
                               utterances=[dict(startAt=0, endAt=100, text="나", speaker=0),
                                           dict(startAt=100, endAt=200, text="가", speaker=1)])
                    (labels/f"{i}.json").write_text(json.dumps(obj), encoding="utf8")
                    with wave.open(str(root/f"{i}.wav"), "wb") as f:
                        f.setparams((1, 2, 8000, 0, "NONE", ""))
                        f.writeframes((signal*1000).astype("<i2").tobytes())
            rows, d, owner, source = raw_manifest(labels, root, root/"groups.csv", False)
            with (root/"record.csv").open("w", newline="", encoding="utf8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["recordId", "split"])
                writer.writerows(zip([r["recordId"] for r in rows], d["split"]))
            rec_rows, rec_data, rec_owner, _ = raw_manifest(labels, root, root/"record.csv", True)
            validate_manifest(rec_rows, rec_data, rec_owner, True)
            self.assertEqual(rec_data["split"], d["split"])
            self.assertNotIn("incident", rec_data)
            self.assertTrue(all(row["text"] == "가" for row in rows))
            validate_manifest(rows, d, owner, False)
            clips = list(source)
            extra = np.cos(np.arange(4800)*.02)
            clips.append((0, extra, 16000))
            parts = [encode_audio(x, sr, wav) for i, x, sr in clips if i == 0]
            expected = sum(p for p, _ in parts) / sum(n for _, n in parts)
            extract(rows, d, clips, root, "cpu", False, "caller", widths=(8, 8))
            torch.testing.assert_close(torch.stack([d["audio_mid"][0], d["audio"][0]]), expected)
            self.assertEqual(d["audio"].shape, (12, 8))
            self.assertFalse(torch.equal(d["audio"], d["audio_mid"]))
            self.assertEqual(study(d, [7], 1, 8, suite="pair")["fits"], 2)
