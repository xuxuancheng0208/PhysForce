import io
import json
import pickle
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physforce_metrics import cli
from physforce_metrics.aggregation import summarize


class SingleVideoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "output"
        self.manifest = self.root / "inputs.jsonl"
        for name in ("gt.mp4", "control.npz", "7.mp4", "8.mp4"):
            (self.root / name).touch()

    def prepare(self, kind, *args):
        argv = ["evaluate", "--prepare-only", "--output-dir", str(self.output), *args]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.main(kind)
        return cli.read_jsonl(self.output / "prepared_manifest.jsonl")

    def test_video_and_conditions(self):
        video = ("--video", str(self.root / "7.mp4"))
        control = ("--control-npz", str(self.root / "control.npz"))
        for kind, condition in (("ood", ("--prompt", "move")), ("id", ("--gt-video", str(self.root / "gt.mp4")))):
            with self.subTest(kind=kind):
                rows = self.prepare(kind, *video, *control, *condition)
                self.assertEqual([row["video_path"] for row in rows], [str((self.root / "7.mp4").resolve())])
                with self.assertRaises(SystemExit):
                    self.prepare(kind, *video, *control, *condition, "--video", str(self.root / "8.mp4"))
                with self.assertRaises(SystemExit):
                    self.prepare(kind, *video, *control)
                with self.assertRaises(SystemExit):
                    self.prepare(kind, *video, *condition)
        self.prepare("ood", *video, *control, "--metrics", "force")
        self.prepare("ood", *video, "--prompt", "move", "--metrics", "quality")

    def test_directory_inputs(self):
        labels = self.root / "labels"
        labels.mkdir()
        label = {"force_map_rgba_path": "control.npz", "cam_high_video_path": "gt.mp4", "short-prompt": "move"}
        (labels / "data.pkl").write_bytes(pickle.dumps([label]))
        layouts = [("gen",), ("seed_7/gen",), ("seed_7/gen", "seed_8/gen"), ("gen", "seed_7/gen")]
        for kind, folder in (("id", "cases"), ("ood", "point")):
            for index, paths in enumerate(layouts):
                with self.subTest(kind=kind, paths=paths):
                    root = self.root / kind / str(index)
                    for path in paths:
                        directory = root / folder / "case_00000" / path
                        directory.mkdir(parents=True)
                        (directory / "ep.mp4").touch()
                    args = ("--inference-root", str(root), "--allow-partial", "--id-dataset", str(self.root),
                            "--point-dataset", str(self.root), "--wind-dataset", str(self.root))
                    if len(paths) == 1:
                        self.assertEqual(len(self.prepare(kind, *args)), 1)
                        (directory / "extra.MP4").touch()
                    with self.assertRaises(ValueError):
                        self.prepare(kind, *args)
                    with self.assertRaises(SystemExit):
                        self.prepare(kind, *args, "--seed", "7")

    def test_manifest_and_seed_options(self):
        args = ("--manifest", str(self.manifest))
        rows = [dict(case_id="a", seed=seed, video_path=f"{seed}.mp4", gt_path="gt.mp4",
                     force_vector=[1, 0], prompt="move") for seed in (7, 8)]
        for kind in ("id", "ood"):
            with self.subTest(kind=kind):
                self.manifest.write_text(json.dumps(rows[0]))
                self.assertEqual(len(self.prepare(kind, *args, "--expected-seeds", "1")), 1)
                with self.assertRaises(SystemExit):
                    self.prepare(kind, *args, "--expected-seeds", "2")
                self.manifest.write_text("\n".join(map(json.dumps, rows)))
                with self.assertRaises(ValueError):
                    self.prepare(kind, *args)
                with self.assertRaises(ValueError):
                    self.prepare(kind, *args, "--limit-cases", "1")
                with self.assertRaises(SystemExit):
                    self.prepare(kind, *args, "--seed", "7")
                self.manifest.write_text("\n".join(json.dumps(dict(row, case_id=f"a_seed_{row['seed']}")) for row in rows))
                with self.assertRaises(ValueError):
                    self.prepare(kind, *args)

    def test_aggregation(self):
        rows = [dict(base_case_id=case, candidate_id=f"{case}_{seed}", case_index=index,
                     subset="test", seed=seed, video_path=f"{seed}.mp4", direction_cosine=score)
                for index, (case, seed, score) in enumerate([("a", 7, 0.25), ("b", 8, 0.75)])]
        for kind in ("id", "ood"):
            with self.subTest(kind=kind):
                result = summarize(rows, kind, ["direction_cosine"])
                self.assertEqual(list(result["protocols"]), ["single_seed"])
                self.assertEqual(result["protocols"]["single_seed"]["overall"]["direction_cosine"], 0.5)
                duplicate = dict(rows[1], base_case_id="a", case_index=0)
                with self.assertRaises(ValueError):
                    summarize([rows[0], duplicate], kind, ["direction_cosine"])

                shard = self.root / kind
                shard.mkdir()
                cli.save_json(shard / "RUN_COMPLETE.json", {"status": "complete", "kind": kind, "candidates": 2})
                shared = {"kind": kind, "metric_keys": ["direction_cosine"]}
                cli.save_json(shard / "run_config.json", {"shared": shared})
                for name in ("per_video.jsonl", "all_candidates.jsonl"):
                    cli.save_rows(shard / name, [rows[0], duplicate])
                args = SimpleNamespace(merge_results=[shard], output_dir=self.output)
                with self.assertRaises(ValueError):
                    cli.merge_results(args, kind)
                self.assertFalse((self.output / "RUN_COMPLETE.json").exists())
