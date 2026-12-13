"""Offline contract tests for the desktop-only integration."""
import io
import json
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.yue2_app import ace_config as cfg, ace_api, ace_midi
from app.yue2_app.io import atomic_json
from app.yue2_app.midi_document import example_document
from vendor.ace_flash.amf.store import Store
from vendor.ace_flash.amf.prompts import retake_prefix


class DesktopAce(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(prefix="音乐 测试 ")
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.folder=self.root/"userdata/ace/library"
        self.id="20261212-111010-abcde123"
        self.directory=self.root/"outputs/jobs"/self.id
        self.directory.mkdir(parents=True)

    def normalize(self,**request):
        info=dict(settings=dict(enabled=True),runtime={},ready=True,
                  precisions={p:dict(ready=True,drafter=False) for p in cfg.PRECISIONS})
        with patch.object(cfg,'diagnostics',return_value=info):
            return cfg.normalize(self.root,'ace_generate',dict({'style':'曲风'},**request))

    def test_disabled(self):
        report=cfg.configure(self.root,dict(enabled=False))
        self.assertFalse(report["ready"])
        with self.assertRaisesRegex(ValueError,"启用"):
            cfg.normalize(self.root,"ace_generate",{})
        with self.assertRaises(ValueError):
            cfg.configure(self.root,dict(AMF_PYTHON="fake"))

    def test_strict_preflight(self):
        for change in [dict(style=' '),dict(style='字'*4097),dict(cfg_scale=1.2),dict(duration=601),
                       dict(seed=2**32),dict(batch=5),dict(instrumental="false"),dict(runtime={'gpu':True}),
                       dict(runtime={'precision':'int8','runtime':'transformers'}),
                       dict(runtime={'python':'fake'}),dict(runtime={'precision':'int4','drafter':True}),
                       dict(style_model_asset_id="other"),dict(score="%%abc-include secret")]:
            with self.subTest(change=list(change)),self.assertRaises(ValueError):
                self.normalize(**change)

    def test_audio_sampler_minimum_steps(self):
        for request in [dict(steps=1), dict(steps='1',sampler='ab3')]:
            with self.subTest(request=request), self.assertRaisesRegex(ValueError, 'AB3'):
                self.normalize(**request)
        for sampler,steps in [('euler',1), ('ab3',2), ('ab3',0)]:
            options=self.normalize(sampler=sampler,steps=steps,bpm=99.5)['options']
            self.assertEqual(options['steps'],steps)
            self.assertEqual(options['bpm'],99.5)

    def test_effective_request(self):
        for seed in (0,-1,2**32-1):
            r=self.normalize(seed=seed,style="a"*4096,lyrics="ignored",instrumental=True,
                             output_dir="../bad",duration=0,sampler="ab3")
            self.assertEqual(r["options"]["seed"],seed)
            self.assertEqual(r["options"]["lyrics"],"")
            self.assertNotIn("output_dir",r)
            self.assertIsNone(r["options"]["duration"])

    def test_invalid_runtime_payload(self):
        for value in (True, ['int4'], 'bf16', 32):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.normalize(runtime=value)

    def test_retake_cut_validation(self):
        sid="a"*32
        old={"id":self.id,"request":{}}
        status={"result":{"candidates":[dict(session=sid,retake=True,audio_seconds=6)]}}
        info=dict(settings=dict(enabled=True),ready=True)
        with patch.object(cfg,"diagnostics",return_value=info), patch.object(cfg,"parent",return_value=(old,status)):
            for cut in ({},{"seconds":False},{"seconds":-1},{"seconds":7},{"seconds":0,"abc_prefix":"x"}):
                with self.subTest(cut=cut), self.assertRaises(ValueError):
                    cfg.normalize(self.root,"ace_retake",dict(cut,session=sid))
            self.assertEqual(cfg.normalize(self.root,"ace_retake",dict(session=sid,seconds=0))["cut"]["seconds"],0)

    def test_resume_can_retry_after_launch_failure(self):
        lib=Store(self.folder)
        j=lib.new({}, {}, {})
        lib.save(j,[], 'paused')
        lib.close()
        atomic_json(self.directory/'job.json',dict(request=dict(sessions=[j['id']],finished=[])))
        status=dict(kind="ace_resume",status="failed",error="启动中断")
        self.assertTrue(ace_api.preserve_resume(self.root,self.directory,status))
        saved=json.loads((self.directory/'status.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['status'],'paused')
        self.assertEqual(saved['paused_ids'],[j['id']])
        self.assertTrue(saved['resumable'])
        self.assertIn("启动中断",saved['resume_notice'])
        for flags in (dict(archive_removed=True),dict(resumed_by='child'),dict(kind='ace_generate')):
            self.assertFalse(ace_api.preserve_resume(self.root,self.directory,dict(dict(status,status='failed'),**flags)))

    def test_archive_transferred_session(self):
        queue=SimpleNamespace(state=lambda:dict(current_job=None,queued=[]))
        with self.assertRaisesRegex(ValueError,'最新续作'):
            ace_api.archive_info(self.root,queue,dict(id=self.id,kind="ace_generate",status='cancelled',resumed_by='child'),execute=True)

    def test_queued_resume_while_disabled(self):
        status=dict(status='paused',resumable=True,paused_before_start=True)
        with patch.object(cfg,'settings',return_value=dict(enabled=False)),self.assertRaisesRegex(ValueError,'启用'):
            ace_api.resume(None,self.directory,dict(id=self.id),status,{})
        self.assertEqual(status['status'],'paused')

    def test_export_cannot_be_paused(self):
        from app.yue2_app import service
        status=dict(kind='ace_generate',status="running",stage="ace_export")
        store=SimpleNamespace(get=lambda _:status)
        atomic_json(self.directory/'status.json',status)
        with patch.object(service,'job_directory',return_value=self.directory),self.assertRaisesRegex(ValueError,'导出'):
            service.JobStore.pause(store,self.id)
        self.assertFalse((self.directory/'pause.requested').exists())

    def test_no_late_worker_after_pause_or_stop(self):
        from app.yue2_app import service
        store=SimpleNamespace(lock=threading.RLock(),jobs={})
        with patch.object(service,'job_directory',return_value=self.directory):
            for state in ('paused','cancelled','complete','running','queued'):
                atomic_json(self.directory/'status.json',dict(status=state))
                claimed=service.JobStore._mark(store,self.id,stage="starting",status="running")
                self.assertEqual(claimed,state=='queued')
                after=json.loads((self.directory/'status.json').read_text(encoding='utf-8'))
                self.assertEqual(after["status"],"running" if claimed else state)

    def test_parent_scope(self):
        atomic_json(self.directory/'job.json',dict(kind="ace_generate",request={'project_id':'x'}))
        with self.assertRaisesRegex(ValueError,'当前项目'):
            cfg.parent(self.root,dict(parent_job=self.id,project_id='y'))
        with self.assertRaises(ValueError):
            cfg.parent(self.root,dict(parent_job='../'+self.id))

    def test_resume_after_restart(self):
        lib=Store(self.folder)
        j=lib.new({}, {}, {})
        lib.save(j,[], 'running')
        lib.close()
        atomic_json(self.directory/'ace-sessions.json',[j["id"]])
        status={'status':'failed'}
        ace_api.reconcile(self.root,self.directory,status)
        self.assertEqual(status['paused_ids'],[j['id']])
        self.assertTrue(status['resumable'])
        self.assertEqual(status['status'],'paused')

    def test_corrupt_archive_not_resumable(self):
        lib=Store(self.folder)
        j=lib.new({}, {}, {})
        j.update(samples=5,checkpoint='state.npz')
        lib.save(j,[], 'paused')
        path=lib.directory(j['id'])/'audio.f32'
        path.write_bytes(b'bad')
        lib.close()
        atomic_json(self.directory/'ace-sessions.json',[j["id"]])
        status={}
        ace_api.reconcile(self.root,self.directory,status)
        self.assertFalse(status['resumable'])
        self.assertEqual(path.read_bytes(),b'bad')

    def test_partial_playback(self):
        sid='b'*32
        folder=self.folder/'versions'/sid
        folder.mkdir(parents=True)
        frames=32*48000+12
        (folder/'audio.f32').write_bytes(b'\0'*8*(frames+8))
        response=SimpleNamespace(send_response=lambda *_:None,send_header=lambda *_:None,
                                 end_headers=lambda:None,wfile=io.BytesIO())
        job=dict(ace_sessions=[dict(session=sid,frames=frames)])
        for offset,total in [(0,frames-12),(frames-12,12)]:
            response.wfile=io.BytesIO()
            ace_api.preview(response,self.root,job,sid,offset)
            response.wfile.seek(0)
            with wave.open(response.wfile) as wav:
                self.assertEqual(wav.getnframes(),total)
                self.assertEqual(wav.getnchannels(),2)
        for key,start in [(sid,-1),(sid,frames),('a'*32,0)]:
            with self.assertRaises(ValueError):
                ace_api.preview(response,self.root,job,key,start)

    def test_cleanup_guards_and_exports(self):
        lib=Store(self.folder)
        j=lib.new({}, {}, {})
        lib.save(j,[], 'complete')
        path=lib.directory(j['id'])/'audio.f32'
        path.write_bytes(b'12345678')
        lib.close()
        atomic_json(self.directory/'ace-sessions.json',[j["id"]])
        exported=self.directory/'song.flac'
        exported.write_bytes(b'export')
        job=dict(id=self.id,kind='ace_generate',status='complete')
        branch=dict(id="child",kind='ace_retake',result={'candidates':[{'source':j['id']}]})
        queue=SimpleNamespace(jobs={"child":branch},state=lambda:dict(current_job=None,queued=0),lock=threading.RLock())
        with self.assertRaisesRegex(ValueError,'依赖'):
            ace_api.archive_info(self.root,queue,job,True)
        queue.jobs.clear()
        self.assertEqual(ace_api.archive_info(self.root,queue,job)['bytes'],8)
        self.assertTrue(path.exists())
        ace_api.archive_info(self.root,queue,job,True)
        self.assertFalse(path.exists())
        self.assertEqual(exported.read_bytes(),b'export')

    def test_score_prefix(self):
        abc="X:1\nK:F\nCDEF|GABc|"
        self.assertEqual(retake_prefix(abc,abc[:-5]),abc[:-5])
        for bad in ["", "CDEF|",abc[:-1]]:
            with self.assertRaises(ValueError):
                retake_prefix(abc,bad)

    def test_midi_projection_is_conservative(self):
        doc=dict(example_document(),id="abc",version=1)
        original=json.dumps(doc)
        result=ace_midi.project(doc)
        self.assertEqual(result['notes'],8)
        self.assertEqual(json.dumps(doc),original)
        doc['tracks']=doc['tracks'][:1]
        self.assertEqual(ace_midi.project(doc)['score'],result['score'])
        for attr,change in [('mapping_confirmed',False),('tempos',doc['tempos']*2),('meters',doc['meters']*2)]:
            with self.assertRaises(ValueError):
                ace_midi.project(dict(doc,**{attr:change}))
        for tick in [480,481]:
            doc['tracks'][0]['notes'][1]['tick']=tick
            with self.assertRaises(ValueError):
                ace_midi.project(doc)
