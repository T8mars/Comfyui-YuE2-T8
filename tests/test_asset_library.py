from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from app.yue2_app.asset_library import AssetLibrary
from app.yue2_app import service
from app.yue2_app.io import atomic_json
from app.yue2_app.workbench_api import export_project, parse_byte_range, training_artifacts, training_checkpoints, waveform


ROOT = Path(__file__).resolve().parents[1]


class AssetLibraryTest(unittest.TestCase):
    def setUp(self):
        (ROOT / "cache").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="asset-test-", dir=ROOT / "cache")
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "source.wav"
        signal = (.2 * np.sin(np.arange(288000, dtype=np.float32) * .02)).astype(np.float32)
        sf.write(self.source, signal, 48000, subtype="FLOAT")
        self.library = AssetLibrary(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_import_is_durable_and_blob_is_deduplicated_without_merging_assets(self):
        first = self.library.import_file(self.source, kind="reference_voice", title="参考 A",
                                         provenance={"source": "test-a"})
        second = self.library.import_file(self.source, kind="reference_voice", title="参考 B",
                                          provenance={"source": "test-b"})
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(first["blob_sha256"], second["blob_sha256"])
        self.assertEqual(first["metadata"]["duration"], 6.0)
        blobs = [item for item in self.library.blobs.rglob("*") if item.is_file()]
        self.assertEqual(len(blobs), 1)
        self.source.unlink()
        stored, _ = self.library.revision_file(first["id"])
        self.assertTrue(stored.is_file())

    def test_text_revision_and_project_reference_are_immutable(self):
        project = self.library.create_project("夜航")
        lyrics = self.library.create_text(kind="lyrics", title="夜航歌词", text="[Verse]\n第一版")
        original_revision = lyrics["current_revision_id"]
        self.library.add_to_project(project["id"], lyrics["id"], revision_id=original_revision, role="lyrics")
        updated = self.library.create_text(kind="lyrics", title="夜航歌词", text="[Verse]\n第二版",
                                           asset_id=lyrics["id"])
        self.assertNotEqual(updated["current_revision_id"], original_revision)
        referenced = self.library.get_project(project["id"])["assets"][0]
        self.assertEqual(referenced["revision_id"], original_revision)

    def test_text_edit_updates_fields_together_and_preserves_pinned_version(self):
        lib = self.library
        project = lib.create_project("演示")
        first = lib.create_text(kind="lyrics", title="原名", text="旧内容", tags=["原标签"])
        asset_id, rev = first["id"], first["current_revision_id"]
        lib.add_to_project(project["id"], asset_id, revision_id=rev, role="lyrics")
        edited = lib.create_text(kind="lyrics", asset_id=asset_id, title="新名", text="修订",
                                 tags=[" 修订版 ", ""], expected_revision_id=rev,
                                 expected_updated_at=first["updated_at"])
        self.assertEqual((edited["title"], edited["tags"]), ("新名", ["修订版"]))
        self.assertEqual(len(edited["revisions"]), 2)
        self.assertEqual(lib.revision_file(asset_id)[0].read_text(encoding="utf-8"), "修订")
        self.assertEqual(lib.get_project(project["id"])["assets"][0]["revision_id"], rev)
        more = lib.create_text(kind="lyrics", asset_id=asset_id, title="新名", text="未指定标签")
        self.assertEqual(more["tags"], ["修订版"])
        cleared = lib.create_text(kind="lyrics", asset_id=asset_id, title="新名", text="清空标签", tags=[])
        self.assertEqual(cleared["tags"], [])

    def test_stale_edit_does_not_write_a_blob_or_change_title(self):
        lib = self.library
        first = lib.create_text(kind="lyrics", title="原名", text="一")
        asset_id, rev = first["id"], first["current_revision_id"]
        current = lib.create_text(kind="lyrics", title="更新", text="二", asset_id=asset_id)
        blobs = set(lib.blobs.rglob("*"))
        with self.assertRaisesRegex(ValueError, "其他窗口"):
            lib.create_text(kind="lyrics", title="过期", text="三", asset_id=asset_id,
                            expected_revision_id=rev, parent_revision_id=rev)
        with self.assertRaisesRegex(ValueError, "其他窗口"):
            lib.update_asset(asset_id, title="过期", tags=[], expected_revision_id=rev)
        self.assertEqual(lib.get_asset(asset_id), current)
        self.assertEqual(set(lib.blobs.rglob("*")), blobs)

    def test_tags_change_rejects_older_metadata_and_content(self):
        lib = self.library
        first = lib.create_text(kind="style", title="节奏", text="快板")
        stamp = first["updated_at"]
        with patch("app.yue2_app.asset_library._now", return_value=stamp + 1):
            saved = lib.update_asset(first["id"], tags=["摇滚"], expected_updated_at=stamp)
        with self.assertRaisesRegex(ValueError, "其他窗口"):
            lib.create_text(kind="style", title="旧", text="慢板", asset_id=first["id"], expected_updated_at=stamp)
        with self.assertRaisesRegex(ValueError, "其他窗口"):
            lib.update_asset(first["id"], tags=["旧"], expected_updated_at=stamp)
        self.assertEqual(lib.get_asset(first["id"]), saved)

    def test_blob_write_error_rolls_back_whole_edit(self):
        lib = self.library
        item = lib.create_text(kind="lyrics", title="原名", text="原文", tags=["保留"])
        with patch("app.yue2_app.asset_library.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                lib.create_text(kind="lyrics", title="新名", text="新文", tags=[], asset_id=item["id"])
        self.assertEqual(lib.get_asset(item["id"]), item)
        self.assertFalse(list(lib.blobs.rglob("*.tmp")))

    def test_literal_search_in_title_and_tags_matches_count(self):
        lib = self.library
        target = lib.create_text(kind="style", title="10%!", tags=["!_"], text="一")
        lib.create_text(kind="style", title="100", tags=["00"], text="二")
        for query in ["%", "_", "!", "!_", "%!"]:
            with self.subTest(query=query):
                self.assertEqual([a["id"] for a in lib.list_assets(query=query)], [target["id"]])
                self.assertEqual(lib.count_assets(query=query), 1)

    def test_project_pages_use_stable_tie_breaker(self):
        lib = self.library
        with patch("app.yue2_app.asset_library._now", return_value=100):
            ids = [lib.create_project(str(i))["id"] for i in range(7)]
            lib.update_project(ids.pop(), status="archived")
        pages = [item["id"] for start in [0, 2, 4, 6] for item in lib.list_projects(2, offset=start)]
        self.assertEqual(pages, sorted(ids, reverse=True))
        self.assertEqual(len(lib.list_projects(status="archived")), 1)

    def test_text_revision_rejects_parent_from_another_asset(self):
        first = self.library.create_text(kind="lyrics", title="歌词 A", text="第一版")
        second = self.library.create_text(kind="lyrics", title="歌词 B", text="另一首")
        with self.assertRaisesRegex(ValueError, "父版本不属于"):
            self.library.create_text(kind="lyrics", title="歌词 A", text="第二版",
                                     asset_id=first["id"], parent_revision_id=second["current_revision_id"])

    def test_snapshot_rejects_track_group_leakage(self):
        asset = self.library.import_file(self.source, kind="song", title="歌曲")
        base = {"asset_id": asset["id"], "revision_id": asset["current_revision_id"],
                "start": 0, "end": 6, "track_group_id": "same-song"}
        with self.assertRaisesRegex(ValueError, "有权使用"):
            self.library.create_snapshot(title="未确认权利", training_kind="yue2_style",
                                         items=[{**base, "split": "train"}])
        with self.assertRaisesRegex(ValueError, "跨训练集"):
            self.library.create_snapshot(title="错误划分", training_kind="yue2_style",
                                         items=[{**base, "split": "train"},
                                                {**base, "split": "validation"}],
                                         options={"rights_confirmed": True})
        snapshot = self.library.create_snapshot(title="正确划分", training_kind="yue2_style",
                                                items=[{**base, "split": "train", "instrumental": True}],
                                                options={"rights_confirmed": True})
        self.assertEqual(snapshot["item_count"] if "item_count" in snapshot else len(snapshot["items"]), 1)
        listed = self.library.list_snapshots("yue2_style")
        self.assertEqual(listed[0]["manifest_sha256"], snapshot["manifest_sha256"])

    def test_waveform_cache_and_ranges(self):
        asset = self.library.import_file(self.source, kind="song", title="波形")
        result = waveform(self.library, asset["id"], bins=64)
        self.assertEqual(result["bins"], 64)
        self.assertEqual(len(result["peaks"]), 64)
        self.assertEqual(parse_byte_range("bytes=0-9", 100), (0, 9))
        self.assertEqual(parse_byte_range("bytes=90-", 100), (90, 99))
        self.assertEqual(parse_byte_range("bytes=-10", 100), (90, 99))
        with self.assertRaises(ValueError):
            parse_byte_range("bytes=100-120", 100)
        cache = next(self.library.waveforms.glob("*.json"))
        self.assertEqual(json.loads(cache.read_text())["sha256"], asset["blob_sha256"])

    def test_training_run_tracks_immutable_snapshot(self):
        asset = self.library.import_file(self.source, kind="song", title="训练歌曲")
        snapshot = self.library.create_snapshot(
            title="数据集", training_kind="yue2_style",
            items=[{"asset_id": asset["id"], "revision_id": asset["current_revision_id"],
                    "start": 0, "end": 6, "track_group_id": "song-a", "split": "train",
                    "instrumental": True}],
            options={"default_style": "warm jazz", "rights_confirmed": True})
        run = self.library.create_training_run(title="风格模型", training_kind="yue2_style",
                                               snapshot_id=snapshot["id"], config={"rank": 16})
        self.assertEqual(run["snapshot_id"], snapshot["id"])
        self.assertEqual(run["config"]["rank"], 16)
        self.assertEqual(run["config"]["default_style"], "warm jazz")
        updated = self.library.update_training_run(run["id"], state="queued", current_job_id="job-1")
        self.assertEqual(updated["state"], "queued")
        self.assertEqual(self.library.list_training_runs("yue2_style")[0]["id"], run["id"])

    def test_training_run_and_snapshot_pagination_reaches_old_records(self):
        asset = self.library.import_file(self.source, kind="song", title="分页歌曲")
        first_snapshot = self.library.create_snapshot(
            title="快照 000", training_kind="yue2_style",
            items=[{"asset_id": asset["id"], "revision_id": asset["current_revision_id"],
                    "start": 0, "end": 6, "track_group_id": "song-page", "split": "train",
                    "instrumental": True}], options={"rights_confirmed": True})
        with self.library.transaction() as db:
            for index in range(1, 205):
                snapshot_id = f"{index:032x}"
                db.execute("INSERT INTO dataset_snapshots(id,title,training_kind,manifest_json,manifest_sha256,created_at) VALUES(?,?,?,?,?,?)",
                           (snapshot_id, f"快照 {index:03d}", "yue2_style", '{"schema":1,"items":[]}', f"{index:064x}", index + 1))
                db.execute("INSERT INTO training_runs(id,title,training_kind,snapshot_id,state,config_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                           (f"{index+1000:032x}", f"训练 {index:03d}", "yue2_style", snapshot_id,
                            "draft", '{}', index + 1, index + 1))
            db.execute("INSERT INTO training_runs(id,title,training_kind,snapshot_id,state,config_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                       ("f" * 32, "最早训练", "yue2_style", first_snapshot["id"], "draft", '{}', 1, 1))
        self.assertEqual(self.library.count_snapshots("yue2_style"), 205)
        self.assertEqual(self.library.count_training_runs("yue2_style"), 205)
        self.assertEqual(len(self.library.list_snapshots("yue2_style", limit=5, offset=200)), 5)
        old = self.library.list_training_runs("yue2_style", limit=5, offset=200)
        self.assertEqual(len(old), 5)
        self.assertIn("最早训练", {item["title"] for item in old})

    def test_snapshot_rejects_duplicate_blob_with_different_asset_ids(self):
        first = self.library.import_file(self.source, kind="song", title="歌曲 A")
        second = self.library.import_file(self.source, kind="song", title="歌曲 A 的重复导入")
        def item(asset, split):
            return {"asset_id": asset["id"], "revision_id": asset["current_revision_id"],
                    "start": 0, "end": 6, "track_group_id": asset["id"], "split": split,
                    "instrumental": True}
        with self.assertRaisesRegex(ValueError, "歌曲 A.*歌曲 A 的重复导入.*音频内容完全相同"):
            self.library.create_snapshot(title="重复内容", training_kind="yue2_style",
                                         items=[item(first, "train"), item(second, "validation")],
                                         options={"rights_confirmed": True})

    def test_snapshot_derives_track_group_from_server_metadata(self):
        first = self.library.import_file(self.source, kind="song", title="同源混音",
                                         metadata={"track_group_id": "job:source"})
        other_source = self.root / "stem.wav"
        sf.write(other_source, .1 * np.cos(np.arange(288000, dtype=np.float32) * .03), 48000,
                 subtype="FLOAT")
        second = self.library.import_file(other_source, kind="work", title="同源衍生",
                                          metadata={"source_job_id": "job:source"})
        def item(asset, split):
            return {"asset_id": asset["id"], "revision_id": asset["current_revision_id"],
                    "start": 0, "end": 6, "track_group_id": asset["id"], "split": split,
                    "instrumental": True}
        with self.assertRaisesRegex(ValueError, "同一首歌"):
            self.library.create_snapshot(title="同源泄漏", training_kind="yue2_style",
                                         items=[item(first, "train"), item(second, "validation")],
                                         options={"rights_confirmed": True})

    def test_vocal_training_requires_lyrics_or_explicit_instrumental(self):
        asset = self.library.import_file(self.source, kind="song", title="含人声歌曲")
        item = {"asset_id": asset["id"], "revision_id": asset["current_revision_id"],
                "start": 0, "end": 6, "split": "train"}
        with self.assertRaisesRegex(ValueError, "至少需要 5 秒"):
            self.library.create_snapshot(title="过短片段", training_kind="yue2_style",
                                         items=[{**item, "end": 1, "instrumental": True}],
                                         options={"rights_confirmed": True})
        with self.assertRaisesRegex(ValueError, "必须选择歌词"):
            self.library.create_snapshot(title="缺少歌词", training_kind="yue2_style", items=[item],
                                         options={"default_style": "pop", "rights_confirmed": True})
        lyrics = self.library.create_text(kind="lyrics", title="歌词", text="[Verse]\n回家")
        snapshot = self.library.create_snapshot(
            title="固定歌词", training_kind="yue2_style",
            items=[{**item, "lyrics_revision_id": lyrics["current_revision_id"]}],
            options={"default_style": "pop", "rights_confirmed": True})
        self.assertEqual(snapshot["items"][0]["lyrics_revision_id"], lyrics["current_revision_id"])
        pasted = self.library.create_snapshot(
            title="逐首粘贴歌词", training_kind="yue2_style",
            items=[{**item, "lyrics": "[Verse]\n这首歌自己的歌词"}],
            options={"default_style": "pop", "rights_confirmed": True})
        self.assertEqual(pasted["items"][0]["lyrics"], "[Verse]\n这首歌自己的歌词")
        styled = self.library.create_snapshot(
            title="逐首曲风", training_kind="yue2_style",
            items=[{**item, "instrumental": True, "style": "solo piano, slow waltz"}],
            options={"rights_confirmed": True})
        self.assertEqual(styled["items"][0]["style"], "solo piano, slow waltz")

    def test_asset_paging_and_project_management(self):
        project = self.library.create_project("初版")
        assets = [self.library.import_file(self.source, kind="song", title=f"歌曲 {i}") for i in range(3)]
        self.assertEqual(self.library.count_assets(kind="song"), 3)
        self.assertEqual(len(self.library.list_assets(kind="song", limit=2, offset=0)), 2)
        self.assertEqual(len(self.library.list_assets(kind="song", limit=2, offset=2)), 1)
        self.library.add_to_project(project["id"], assets[0]["id"], role="source")
        renamed = self.library.update_project(project["id"], title="新版")
        self.assertEqual(renamed["title"], "新版")
        removed = self.library.remove_from_project(project["id"], assets[0]["id"])
        self.assertEqual(removed["assets"], [])
        archived = self.library.update_project(project["id"], status="archived")
        self.assertEqual(archived["status"], "archived")
        self.assertNotIn(project["id"], {item["id"] for item in self.library.list_projects()})
        self.assertIn(project["id"], {item["id"] for item in self.library.list_projects(status="archived")})

    def test_project_asset_paging_deduplicates_multiple_roles(self):
        project = self.library.create_project("多角色项目")
        first = self.library.import_file(self.source, kind="song", title="歌曲 A")
        other_source = self.root / "other.wav"
        sf.write(other_source, .1 * np.cos(np.arange(288000, dtype=np.float32) * .03), 48000,
                 subtype="FLOAT")
        second = self.library.import_file(other_source, kind="song", title="歌曲 B")
        self.library.add_to_project(project["id"], first["id"], role="source")
        self.library.add_to_project(project["id"], first["id"], role="song")
        self.library.add_to_project(project["id"], second["id"], role="source")

        listed = self.library.list_assets(project_id=project["id"], limit=2, offset=0)
        self.assertEqual(self.library.count_assets(project_id=project["id"]), 2)
        self.assertEqual(len(listed), 2)
        self.assertEqual({item["id"] for item in listed}, {first["id"], second["id"]})

    def test_project_master_export_and_checkpoint_listing(self):
        project = self.library.create_project("夜航：最终版")
        asset = self.library.import_file(self.source, kind="work", title="母带")
        linked = self.library.add_to_project(project["id"], asset["id"], role="master")
        revision_id = linked["assets"][0]["revision_id"]
        self.library.update_project(project["id"], metadata={"master_asset_id": asset["id"],
                                                              "master_revision_id": revision_id})
        result = export_project(self.library, self.root, project["id"])
        self.assertTrue(Path(result["audio"]).is_file())
        manifest = json.loads((Path(result["destination"]) / "project.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["sha256"], result["manifest"]["sha256"])
        removed = self.library.remove_from_project(project["id"], asset["id"], revision_id=revision_id)
        self.assertNotIn("master_asset_id", removed["metadata"])

        song = self.library.import_file(self.source, kind="song", title="训练歌曲")
        snapshot = self.library.create_snapshot(
            title="训练快照", training_kind="yue2_style",
            items=[{"asset_id": song["id"], "revision_id": song["current_revision_id"],
                    "start": 0, "end": 6, "split": "train", "instrumental": True}],
            options={"rights_confirmed": True})
        run = self.library.create_training_run(title="测试训练", training_kind="yue2_style",
                                               snapshot_id=snapshot["id"], config={})
        checkpoint = self.library.home / "training" / run["id"] / "checkpoints" / "step-00000100"
        checkpoint.mkdir(parents=True)
        files = {"adapter.safetensors": b"adapter", "state.pt": b"state", "sampler.json": b"{}"}
        import hashlib
        for name, content in files.items():
            (checkpoint / name).write_bytes(content)
        manifest = {"schema": 1, "identity": "fixed", "step": 100, "files": {
            name: {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
            for name, content in files.items()}}
        (checkpoint / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.library.update_training_run(run["id"], config={"last_checkpoint": str(checkpoint),
                                                             "training_identity": "fixed"})
        self.assertEqual(training_checkpoints(self.library, run["id"]),
                         [{"step": 100, "name": "step-00000100", "current": True}])
        # Completed runs have no last_checkpoint. Preview must use the exported
        # (best validation) model even when a later checkpoint exists.
        later = checkpoint.with_name("step-00000200")
        later.mkdir()
        for name, content in files.items():
            (later / name).write_bytes(content)
        (later / "manifest.json").write_text(json.dumps({**manifest, "step": 200}), encoding="utf-8")
        self.library.update_training_run(run["id"], state="complete",
                                         config={"selected_step": 100, "training_identity": "fixed"})
        self.assertEqual([item["step"] for item in training_checkpoints(self.library, run["id"])
                          if item["current"]], [100])
        self.library.update_training_run(run["id"], state="draft",
                                         config={"last_checkpoint": str(checkpoint), "training_identity": "fixed"})


        model_source = self.root / "adapter.safetensors"
        model_source.write_bytes(b"model")
        model = self.library.import_file(model_source, kind="model", title="测试模型",
                                         metadata={"model_type": "yue2_ar_lora", "completed_training_steps": 100})
        self.library.update_training_run(run["id"], state="complete", model_asset_id=model["id"])
        artifacts = training_artifacts(self.library, run["id"])
        self.assertEqual(artifacts["model"]["title"], "测试模型")
        self.assertTrue(Path(artifacts["model"]["path"]).is_file())

    def test_completed_job_is_promoted_once_and_malformed_nested_request_is_safe(self):
        outputs = self.root / "outputs"
        outputs.mkdir()
        job_id = "20260914-120000-deadbeef"
        directory = outputs / job_id
        audio = directory / "artifacts" / "result.wav"
        audio.parent.mkdir(parents=True)
        sf.write(audio, np.zeros(4800, dtype=np.float32), 48000)
        atomic_json(directory / "job.json", {
            "kind": "generate",
            "request": {"generate": "invalid-but-harmless"},
        })
        status = {"status": "complete", "result": {"audio": str(audio)}, "summary": "测试作品"}
        store = service.JobStore.__new__(service.JobStore)
        store.lock = __import__("threading").RLock()
        store.jobs = {job_id: status}
        with patch.object(service, "ROOT", self.root), patch.object(service, "OUTPUTS", outputs):
            store._promote_completed_result(job_id, status)
            first_ids = list(status["asset_ids"])
            store._promote_completed_result(job_id, status)
        self.assertEqual(status["asset_ids"], first_ids)
        promoted = AssetLibrary(self.root).get_asset(first_ids[0])
        self.assertEqual(promoted["kind"], "work")
        self.assertEqual(promoted["provenance"]["job_id"], job_id)

    def test_completed_remix_promotes_midi_and_result_abc(self):
        outputs = self.root / "outputs"
        outputs.mkdir()
        job_id = "20260916-120000-feedface"
        directory = outputs / job_id
        artifacts = directory / "artifacts"
        artifacts.mkdir(parents=True)
        audio = artifacts / "result.flac"
        midi = artifacts / "melody.mid"
        sf.write(audio, np.zeros(4800, dtype=np.float32), 48000)
        midi.write_bytes(b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0")
        project = self.library.create_project("重新编曲")
        atomic_json(directory / "job.json", {
            "kind": "mulacover_remix",
            "request": {"project_id": project["id"], "tags": "warm pop"},
        })
        status = {"status": "complete", "result": {
            "audio": str(audio), "melody_midi": str(midi),
            "abc": "X:1\nT:Test\nM:4/4\nK:C\nCDEF|",
        }, "summary": "测试重新编曲"}
        store = service.JobStore.__new__(service.JobStore)
        store.lock = __import__("threading").RLock()
        store.jobs = {job_id: status}
        with patch.object(service, "ROOT", self.root), patch.object(service, "OUTPUTS", outputs):
            store._promote_completed_result(job_id, status)
        promoted = [AssetLibrary(self.root).get_asset(asset_id) for asset_id in status["asset_ids"]]
        self.assertIn("midi", {asset["kind"] for asset in promoted})
        self.assertIn("score", {asset["kind"] for asset in promoted})
        project_assets = AssetLibrary(self.root).get_project(project["id"])["assets"]
        self.assertTrue(any(asset["kind"] == "midi" for asset in project_assets))
        self.assertTrue(any(asset["kind"] == "score" for asset in project_assets))


if __name__ == "__main__":
    unittest.main()
