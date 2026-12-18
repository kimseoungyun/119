import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch

from calls import partition, synthetic
from experiment import cluster_interval, study
from report_calls import pair_screen


class AuditTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_common_cache(self):
        d = synthetic()
        d["audio_mid"] = d["audio"].flip(1)
        d["features"] = dict(scope="caller", layers=[8, 24], models={"text": {"sha256": {"vocab": "a"}}})
        with tempfile.TemporaryDirectory() as tmp:
            cache, heads = Path(tmp)/"features.pt", Path(tmp)/"heads"
            torch.save(d, cache)
            def run(data, **kwargs):
                return study(data, [7, 17, 27], 1, 32, suite="pair", **kwargs)
            trained = run(torch.load(cache, weights_only=True), save_dir=heads)
            self.assertEqual(trained["fits"], 6)
            fresh = torch.load(cache, weights_only=True)
            for key in ("audio", "audio_mid"):
                fresh[key][~fresh["mask"][:, 1]] = torch.nan
            reused = run(fresh, load_dir=heads)
            self.assertEqual(reused["fits"], 0)
            for key in ("runs", "deltas", "fingerprint", "feature_digest", "input_digest"):
                self.assertEqual(trained[key], reused[key])
            for change in ("scope", "vocab", "incident", "mask", "audio_mid", "layers"):
                x = deepcopy(d)
                if change == "scope":
                    x["features"]["scope"] = "dialogue"
                elif change == "vocab":
                    x["features"]["models"]["text"]["sha256"]["vocab"] = "b"
                elif change == "incident":
                    x["incident"][0] = "changed"
                elif change == "mask":
                    x["mask"][2, 1] = False
                elif change == "layers":
                    x["features"]["layers"].reverse()
                else:
                    x["audio_mid"][2, 0] = torch.nan
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "mismatch|Nonfinite|layers"):
                    run(x, load_dir=heads)
            d["split"] = ["train"]*300 + ["valid"]*30 + ["test"]*30
            d["incident"][-1] = d["incident"][0]
            with self.assertRaisesRegex(ValueError, "leakage"):
                partition(d)

    def test_cluster_resampling(self):
        # Each incident contains every class. Resampling calls separately could lose a class.
        y = torch.arange(3).repeat(2)
        ci, high, invalid = cluster_interval([y], [y], y, [0]*3+[1]*3, 3, 256, True)
        self.assertEqual((ci, high, invalid), ([0., 0.], [0., 0.], 0))
        self.assertEqual(cluster_interval([y], [y], y, list(range(6)), 4, 32, True), (None, None, 32))

    def test_numerical_screen_only(self):
        features = dict(scope="caller", layers=[8, 24],
                        models={k: {"sha256": {"file": "fixture"}} for k in ("text", "audio")})
        r = dict(source="fixture", unit="incident", features=features,
                 feature_digest="fixture", seeds=[7,17,27], epochs=10, bootstrap=2000, fits=6,
                 audit=dict.fromkeys(["valid","test"], dict(paired_groups=dict(
                     emotion=[30]*4, urgency=[30,30,100]))), split="valid",
                 runs=[dict(key=m+"/joint/urgency/paired", high_to_low=.1)
                       for m in ("concat", "task_mix") for _ in range(3)],
                 deltas=[dict(task=t, baseline="concat/joint", candidate="task_mix/joint",
                              macro=.01, by_seed=[.02,.01,0], high_recall=-.01, invalid=100,
                              ci95=[0.,.02], high_ci95=[-.01,0]) for t in ("emotion","urgency")])
        self.assertIn("파일럿 수치 충족", pair_screen(r))
        for edit in (dict(unit="record"), dict(source="SYNTHETIC ONLY"), dict(features=None)):
            self.assertIn("보류", pair_screen(dict(r, **edit)))
        r.update(split="test", fits=0)
        self.assertIn("보류", pair_screen(r))
        r["deltas"][1]["ci95"][0] = .001
        self.assertIn("평가 구간 기준 충족", pair_screen(r))
        r["runs"][-1]["high_to_low"] = .2
        self.assertIn("상→하", pair_screen(r))
        r["deltas"][0]["macro"] = -.011
        self.assertIn("중단", pair_screen(r))
        r["deltas"][1]["invalid"] = 101
        self.assertIn("무효", pair_screen(r))
        r["audit"]["test"]["paired_groups"]["urgency"][-1] = 99
        self.assertIn("사건 수 부족", pair_screen(r))
