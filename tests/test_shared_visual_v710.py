# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""No archived models or private scenes required."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import motion_v710_run as cli
from experiments.motion_v710_run import study as s, v7


class DelayedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v7.engine.configure("cpu")
        cls.model = v7.engine.fresh(2).eval().requires_grad_(False)
        cls.pts, cls.d = s.public([s.SMOKE])
        cls.x = s.raster(cls.pts[:8])
        cls.c = cls.pts[:8, 4]
        cls.one = s.raster(cls.c+cls.d["left"][:8])
        cls.two = s.raster(cls.c+2*cls.d["left"][:8])

    def test_native_and_audit(self):
        with patch.object(cli, "archive", side_effect=AssertionError), redirect_stdout(StringIO()) as buf:
            cli.main([])
        checks = json.loads(buf.getvalue())
        self.assertEqual(checks["audit"]["strict_pairs_per_seed"], 2400)
        self.assertEqual(checks["optimizer_updates"], 0)

    def test_paired_prefix_and_permutation(self):
        states = s.fork(self.model, self.x, self.one)
        saved = {k: (v.memory.clone(), v.forecast.clone()) for k, v in states.items()}
        pred, margin = s.resolve(self.model, states, self.two)
        s.resolve(self.model, states, 1-self.two)
        for k, b in states.items():
            self.assertTrue(torch.equal(b.memory, saved[k][0]) and torch.equal(b.forecast, saved[k][1]))
        inv = s.fork(self.model, self.x.flip(0), self.one.flip(0))
        p, m = s.resolve(self.model, inv, self.two.flip(0))
        torch.testing.assert_close(m.flip(0), margin, rtol=0, atol=0)
        for k in p:
            self.assertTrue(torch.equal(pred[k], p[k].flip(0)))

    def test_evidence_switch_and_tie(self):
        states = s.fork(self.model, self.x, self.one)
        z = self.model.encode_frame(self.two)
        for key in ("restart", "skip"):
            states[key] = s.Branch(z if key == "restart" else -z, states[key].memory)
        pred, m = s.resolve(self.model, states, self.two)
        self.assertTrue((m > 0).all() and torch.equal(pred["delayed"], pred["restart"]))
        states["skip"] = s.Branch(z, states["skip"].memory)
        pred, m = s.resolve(self.model, states, self.two)
        self.assertTrue((m == 0).all() and torch.equal(pred["delayed"], pred["skip"]))
        altered = z.clone()
        altered[:, :4] += 23
        self.assertTrue(torch.equal(s.similarity(z, z), s.similarity(altered, z)))

    def test_visible_and_fake_shortcuts(self):
        a = s.fork(self.model, self.x, self.one)
        b = s.fork(self.model, self.x, self.two)
        self.assertTrue(torch.equal(a["skip"].forecast, b["skip"].forecast))
        altered = self.x.clone()
        altered[:, :-1] = 0.
        c = s.fork(self.model, altered, self.one)
        self.assertTrue(torch.equal(a["restart"].forecast, c["restart"].forecast))
        self.assertFalse(torch.equal(a["observe"].forecast, c["observe"].forecast))

    def test_double_hits_and_missing(self):
        x = torch.ones(4, 2)
        mask = torch.ones(4, dtype=torch.bool)
        pred = {k: x for k in ("restart", "observe", "skip", "delayed")}
        real = (x, x, pred, torch.ones(4))
        missing = x.clone()
        missing[0] = torch.nan
        fake = (x+1, x, dict(pred, delayed=missing), -torch.ones(4))
        r = s.summarize(dict(skip=x, restart=x+1), dict(real=real, fake=fake), mask)
        self.assertEqual(r["hits_or_double"]["delayed"], 3)
        self.assertIsNone(r["worlds"]["fake"]["t3"]["delayed"]["mae_m"])
        self.assertEqual(r["worlds"]["fake"]["correct_choice_miss"], 1)
        with self.assertRaisesRegex(ValueError, "ceiling"):
            s.summarize(dict(skip=x, restart=x), dict(real=real, fake=real), mask)

    def test_small_end_to_end_and_no_future_labels(self):
        probe = v7.v2.score.calibrate(self.model, [p[3:10] for p in v7.data.family(*s.SMOKE)])
        tiny = self.pts[:8], {k: v[:8] for k, v in self.d.items()}
        with patch.object(s, "public", return_value=tiny):
            results = s.evaluate(self.model, probe)
        self.assertEqual(s.assess(results)["strict_pairs"], 48)
        for r in results.values():
            self.assertEqual(r["all"]["hits_or_double"]["pixel"], 8)
        json.dumps(results, allow_nan=False)

    def test_primary_and_controls(self):
        def case(normal):
            counts = dict(delayed=60, skip=55, restart=54, observe=55)
            return dict(all=dict(n=100, hits_or_double=counts, delayed_minus={"observe": dict(net=5)},
                                 worlds={k:dict(t3=dict(delayed=dict(valid=95)))
                                         for k in (["normal"] if normal else ["real","fake"])}))
        cases = {a+"_"+b:case(b=="normal") for a in ("clean", "noisy") for b in s.EVENTS}
        rows = [dict(seed=i, assessment=s.assess(cases)) for i in range(1,6)]
        cases["clean_normal"]["all"]["delayed_minus"]["observe"]["net"] = -6
        rows[0]["assessment"] = s.assess(cases)
        self.assertTrue(s.screen(rows)["follow_up"])
        rows[1]["assessment"] = s.assess(cases)
        self.assertFalse(s.screen(rows)["follow_up"])
        with self.assertRaises(ValueError):
            s.screen(rows[:-1])

    def test_protected_paths_and_opt_in(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main(["run", "--root", "a", "--pins", "b", "--out", "c"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "new directory"):
                cli.run(root, root, root/"out")
            with self.assertRaisesRegex(ValueError, "pin"):
                cli.archive(root, root)

    def test_synthetic_archive_and_tamper(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("train","probes","score","pins"):
                (root/name).mkdir()
            def write(name, obj):
                v7.v1.save(root/name, obj)
                return v7.v1.digest(root/name)
            runs = []
            for seed, arm in v7.train.runs():
                name = v7.v2.filename(seed, arm)
                row = dict(seed=seed, arm=arm)
                if arm == "clear":
                    row.update(weights=write("train/"+name, [seed]), probe=write("probes/"+name, [seed]))
                runs.append(row)
            pins = dict(plan="f"*64)
            pins["frozen"] = write("frozen.json", dict(plan_pin=pins["plan"], runs=runs))
            pins["handoff"] = write("score/handoff.json", dict(commit=cli.BASE))
            pins["manifest"] = write("score/manifest.json", dict(plan_pin=pins["plan"],
                frozen_pin=pins["frozen"], files={"handoff.json": pins["handoff"]}))
            for key, value in pins.items():
                p = root/"pins"/(key+".sha256")
                p.write_text(value)
                p.chmod(0o400)
            with patch.object(cli,"PINS",pins):
                self.assertEqual(len(cli.archive(root, root/"pins")),5)
                (root/"probes"/"5-clear.pt").write_bytes(b"wrong")
                with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                    cli.archive(root, root/"pins")
