import json
from unittest.mock import patch
from pathlib import Path
import pytest
from app.yue2_app import ace_training as api


def options(tmp_path):
    uploads=tmp_path/"uploads"
    uploads.mkdir(exist_ok=True)
    records=[]
    for i in range(2):
        p=uploads/f"{i}.wav"
        p.write_bytes(b"track")
        records.append(dict(path=str(p),song=str(i),caption="piano"+str(i),
                     abc="X:1\nQ:1/4=96\nK:C\nM:4/4\nC D E F |",keyscale="C minor"))
    return dict(task="music",confirmed=True,rights="test tones",personal_research=True,recordings=records,
                layers=8,rank=64,steps=200,save_every=12,patience=3,min_delta=.0001)


def request(tmp_path,req):
    check=dict(runtime=dict(engine=True),precisions=dict(bf16=dict(ready=True)),models=tmp_path)
    with patch("vendor.ace_flash.engine.acemusic.finetune.recording_assets.missing",return_value=[]):
        return api.normalize(tmp_path,"ace_train",req,{},check)


def test_scored(tmp_path):
    req=options(tmp_path)
    x=request(tmp_path,req)
    assert x["layers"]==8 and x["rank"]==64 and x["patience"]==3 and x["min_delta"]==.0001
    assert x["save_every"]==12 and x["recordings"][0]["timesignature"]==4
    assert x["recordings"][1]["keyscale"]=="C minor" and x["recordings"][1]["bpm"]==96
    req["recordings"][0]["abc"]+="</abc>"
    with pytest.raises(ValueError):
        request(tmp_path,req)


@pytest.mark.parametrize("kwargs", [dict(rank=128),dict(layers=5),dict(layers=True),dict(min_delta=float("nan")),
                                    dict(save_every=-1),dict(validation=0),dict(patience=-1)])
def test_bad_settings(tmp_path,kwargs):
    with pytest.raises(ValueError):
        request(tmp_path,dict(options(tmp_path),**kwargs))


def test_inventory_and_pairing(tmp_path):
    home=api.storage(tmp_path)
    folder=home/"adapters"
    folder.mkdir(parents=True)
    for i,task in enumerate(("music","dit")):
        key=str(i)*32
        info=dict(adapter=key,dataset="d"*32,depth=2,task=task,rank=64,selected_step=48,layers=8,
                  selection="checkpoint",sha256="a"*64)
        (folder/(key+".json")).write_text(json.dumps(info))
        (folder/(key+".safetensors")).write_bytes(b"file")
    assert all(a["layers"]==8 for a in api.inventory(tmp_path)["adapters"])
    cfg={}
    req=dict(adapter="0"*32,adapter_aux="1"*32,strength=.1,strength_aux=.7)
    api.runtime(tmp_path,"ace_generate",req,cfg,"abc")
    assert cfg["lora_aux"]["strength"]==.7 and cfg["lora"]["strength"]==.1
    with pytest.raises(ValueError):
        api.runtime(tmp_path,"ace_generate",dict(req,adapter_aux="0"*32),{},"abc")
    with pytest.raises(ValueError):
        api.runtime(tmp_path,"ace_score",req,{},"")

