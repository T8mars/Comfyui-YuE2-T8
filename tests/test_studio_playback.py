"""Regression checks for byte-exact downloads and seekable studio previews."""
import io
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from app.yue2_app.workbench_api import stream_file
from app.yue2_app.service import JobStore


class StudioPlayback(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix="试听检查 ")
        self.addCleanup(temporary.cleanup)
        self.path=Path(temporary.name)/'clip.flac'
        self.samples=np.arange(160000, dtype=np.int16).reshape(-1, 2)
        sf.write(self.path,self.samples,48000,subtype='PCM_16')

    def read(self, requested='', preview=True, head=False, condition=''):
        handler=Mock(headers={'Range':requested,'If-Range':condition},wfile=io.BytesIO())
        info={'blob_sha256':'test','mime':'audio/x-flac'}
        stream_file(handler,self.path,info,preview=preview,head=head)
        headers=dict(call.args for call in handler.send_header.call_args_list)
        return handler.send_response.call_args.args[0],headers,handler.wfile.getvalue()

    def test_original_is_unchanged(self):
        stat,meta,pcm=self.read()
        code,original,flac=self.read(preview=False)
        self.assertEqual((stat, code), (200,200))
        self.assertEqual(flac,self.path.read_bytes())
        self.assertNotEqual(original['ETag'],meta['ETag'])
        with wave.open(io.BytesIO(pcm),'rb') as stream:
            self.assertEqual((stream.getnchannels(),stream.getframerate(),stream.getnframes()),(2,48000,80000))
            self.assertEqual(stream.readframes(80000),self.samples.tobytes())

    def test_header_frame_boundary_and_suffix(self):
        _,_,all_bytes=self.read()
        for first,last in [(0,0),(3,32),(41,51),(44,44),(45,120),(451,274020),(len(all_bytes)-3,len(all_bytes)-1)]:
            with self.subTest(start=first,end=last):
                code,h,block=self.read(f'bytes={first}-{last}')
                self.assertEqual(code,206)
                self.assertEqual(h['Content-Range'],f'bytes {first}-{last}/{len(all_bytes)}')
                self.assertEqual(block,all_bytes[first:last+1])
        self.assertEqual(self.read('bytes=-5')[2],all_bytes[-5:])

    def test_head_and_invalid_range(self):
        code,h,body=self.read('bytes=46-150',head=True)
        self.assertEqual((code,h['Content-Length'],body),(206,'105',b''))
        code,h,body=self.read('bytes=500000-')
        self.assertEqual((code,h['Content-Range'],body),(416,'bytes */320044',b''))

    def test_if_range_must_match_representation(self):
        _,h,data=self.read()
        self.assertEqual(self.read('bytes=2-6',condition=h['ETag'])[2],data[2:7])
        self.assertEqual(self.read('bytes=2-6',condition='"sha256-test"')[2],data)

    def test_mono(self):
        sf.write(self.path,self.samples[:,0],44100,subtype='PCM_16')
        self.assertEqual(self.read('bytes=45-65')[2],self.samples[:,0].tobytes()[1:22])

    def test_non_flac_not_converted(self):
        self.path.write_bytes(b'unknown or damaged file')
        self.assertEqual(self.read()[2],self.path.read_bytes())

    def test_failed_export_without_result(self):
        store=SimpleNamespace(storage_lock=threading.RLock(),get=lambda key:dict(status='failed',result=None))
        with self.assertRaisesRegex(ValueError,'已完成'):
            JobStore.export(store,'missing-result')
