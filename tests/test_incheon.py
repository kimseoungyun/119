import csv
import io
import json
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path

from prepare_incheon import KEYS, unpack


class IncheonTests(unittest.TestCase):
    def test_official_holdout_and_group_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"downloads"
            source.mkdir()
            buf = io.BytesIO()
            with wave.open(buf, "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(bytes(3200))
            ids = []
            for name in KEYS:
                rid = name[0] + name[2:-4]
                with zipfile.ZipFile(source/name, "w") as z:
                    if name[1] == "S":
                        z.writestr("folder/"+rid+".wav", buf.getvalue())
                    else:
                        ids.append(rid)
                        z.writestr(rid+".json", json.dumps(dict(recordId=rid, audioPath=rid+".wav")))
            self.assertEqual(len(set(KEYS.values())), 16)
            unpack(source, root/"record")
            with (root/"record"/"split.csv").open(encoding="utf8") as stream:
                rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 8)
                self.assertTrue(all((r["split"] == "test") == r["recordId"].startswith("V") for r in rows))
                self.assertNotIn("incidentId", rows[0])
            events = root/"events.csv"
            events.write_text("recordId,incidentId\n" + "".join(f"{rid},shared\n" for rid in ids), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "crosses"):
                unpack(source, root/"group", events)
            self.assertFalse((root/"group").exists())
            events.write_text("recordId,incidentId\n" + "".join(f"{rid},{rid}-event\n" for rid in ids), encoding="utf8")
            unpack(source, root/"group", events)
            self.assertEqual((root/"group"/"unit").read_text(), "incident")
