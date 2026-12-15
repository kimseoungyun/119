import unittest

import torch
from torch.nn.functional import cross_entropy

import compare_fusion as fusion


class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_shuffled_pairs_and_partial_batch(self):
        # Unique row IDs let us recover both expected modalities after shuffling.
        ids = torch.arange(7)
        text = torch.stack((ids, ids + 10), dim=1).float()
        audio = text + 4
        mean = text + 2
        for mode, expected in (
            ("sum", torch.cat((mean, mean), dim=1)),
            ("concat", torch.cat((text, audio), dim=1)),
        ):
            with self.subTest(mode=mode):
                inputs = fusion.features(text, audio, mode)
                batches = list(fusion.batches(inputs, ids, batch_size=3))
                self.assertEqual([len(y) for _, y in batches], [3, 3, 1])
                seen = torch.cat([y for _, y in batches])
                torch.testing.assert_close(seen.sort().values, ids)
                for batch, labels in batches:
                    torch.testing.assert_close(batch, expected[labels])

    def test_logits_loss_and_gradients(self):
        text, audio, labels = fusion.check(fusion.load_data(None)["train"])
        for mode in ("sum", "concat"):
            with self.subTest(mode=mode):
                inputs = fusion.features(text[:5], audio[:5], mode)
                self.assertEqual(inputs.shape, (5, 16))
                model = fusion.build_model(width=8, classes=2)
                logits = model(inputs)
                self.assertEqual(logits.shape, (5, 2))
                self.assertEqual(logits.device.type, "cpu")
                loss = cross_entropy(logits, labels[:5])
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for name, param in model.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(torch.isfinite(param.grad).all(), name)
                    self.assertGreater(param.grad.abs().sum().item(), 0, name)

    def test_one_epoch(self):
        data = fusion.load_data(None)
        train = fusion.check(data["train"])
        valid = fusion.check(data["valid"])
        for mode in ("sum", "concat"):
            with self.subTest(mode=mode):
                score = fusion.run(train, valid, mode, seed=7, epochs=1)
                self.assertTrue(0 <= score <= 1)

    def test_reject_misaligned_rows(self):
        text, audio, labels = fusion.load_data(None)["valid"]
        with self.assertRaises(ValueError):
            fusion.check((text, audio[:-1], labels))
        with self.assertRaises(ValueError):
            fusion.check((text, audio, labels[:-1]))
