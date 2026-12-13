"""One GPU lease per studio job. Only this process opens the ACE library for writing."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from . import ace_config as ace
from .worker_common import JobContext, Cancelled, configure_environment
from .io import atomic_json, json_file_lock, within


def notation(ctx, request, out):
    from vendor.ace_flash.amf.sheet import preview
    from vendor.ace_flash.amf.media import convert_score
    from PIL import Image
    import soundfile as sf
    ctx.update("ace_notation")
    score = request["score"]
    view = "staff" if request["view"] == "staff" else "piano roll"
    image, guide, pages = preview(score, view, request["page"])
    Image.fromarray((image[0].numpy()*255).round().astype("uint8")).save(out/"sheet.png")
    sf.write(out/"guide.wav", guide["waveform"][0].numpy().T, guide["sample_rate"])
    result = dict(abc=score, sheet=str(out/"sheet.png"), guide=str(out/"guide.wav"),
                  pages=pages, view=request["view"], page=request["page"], warnings=[])
    for fmt, ext in [("abc","abc"),("midi","mid"),("musicxml","musicxml")]:
        try:
            path = out / ("score."+ext)
            path.write_bytes(convert_score(score, fmt))
            result[fmt if fmt!="abc" else "abc_path"] = str(path)
        except Exception as exc:
            result["warnings"].append(str(exc))
    return result


def export_candidate(c, j, out, idx, job):
    sid = j["id"]
    folder = out / f"take-{idx+1:02d}"
    folder.mkdir(exist_ok=True)
    state = j["status"]
    cfg = j.get("config") or {}
    result = dict(session=sid, index=idx+1, status=state, seed=j["options"].get("seed"),
                  requested_seed=j["request"].get("seed"), timing=j.get("timing", {}),
                  parameters={k:j["options"].get(k) for k in ("duration","bpm","steps","sampler","timesignature","keyscale")},
                  config={k:v for k,v in cfg.items() if k!="models"},
                  warnings=list(j.get("warnings", [])), score=j.get("abc",""), plan=j.get("plan",""),
                  error=j.get("error",""), source=j.get("source"), fork=j.get("fork"),
                  audio_seconds=j["samples"]/48000, retake=bool(j.get("checkpoint") and state in ("complete","stopped")),
                  bar_retake=bool(j["options"].get("abc") and j.get("score_source") != "sheetsage2" and j.get("abc")))
    if state in ("complete","stopped","paused"):
        for fmt in (["flac","wav","mp3"] if j["samples"] else []) + (["abc","midi","musicxml"] if j.get("abc") else []):
            try:
                asset = c.export_asset(sid, fmt)
                dst = folder/("song"+asset.suffix)
                if isinstance(asset.content, bytes):
                    dst.write_bytes(asset.content)
                else:
                    shutil.copyfile(asset.content, dst)
                result[{"flac":"audio" if state=="complete" else "excerpt", "abc":"abc_path"}.get(fmt,fmt)] = str(dst)
            except Exception as exc:
                result["warnings"].append(f"{fmt} · {exc}")
        if state=="complete" and j["options"].get("music") and not result.get("audio"):
            result["status"]="failed"
            result["error"]="音频导出失败 " + " ".join(result["warnings"])
        if state=="complete":
            try:
                shutil.copyfile(c.artwork(sid), folder/"cover.png")
                result["artwork"]=str(folder/"cover.png")
            except Exception as exc:
                result["warnings"].append("封面 · "+str(exc))
    metadata = {k:v for k,v in result.items() if not (isinstance(v,str) and v.startswith(str(folder)))}
    metadata.update(options=j["options"], job_id=job["id"], project_id=job["request"]["project_id"],
                    parent_job=job["request"].get("parent_job"), engine="ACE Flash "+ace.VERSION)
    atomic_json(folder/"generation.json",metadata)
    result["metadata_file"]=str(folder/"generation.json")
    return result


def generate(root, ctx, job, out, c):
    from vendor.ace_flash.amf.store import TERMINAL
    req, kind = job["request"], job["kind"]
    ctx.update("ace_loading", ace_sessions=[])
    if kind=="ace_transcribe":
        ctx.update("ace_transcribe")
        sid=c.reference_audio(within(root/"uploads",Path(req["source_path"])).read_bytes())
        ctx.check_cancelled()
        result=c.score(sid)
        (out/"score.abc").write_text(result["abc"],encoding="utf-8")
        return dict(result,abc_path=str(out/"score.abc"),reference=sid), []
    if kind=="ace_resume":
        ids = req["sessions"]
        atomic_json(ctx.job_dir/"ace-sessions.json",ids+req.get("finished",[]))
        for sid in ids:
            c.control(sid,"resume",interrupt=ctx.check_cancelled)
        ids=ids+req.get("finished",[])
    elif kind=="ace_retake":
        ids = c.control(req["session"],"retake",req["cut"],interrupt=ctx.check_cancelled)["batch"]
    else:
        ids = c.submit(req["options"],req["runtime"],ctx.check_cancelled)["batch"]
    atomic_json(ctx.job_dir/"ace-sessions.json",ids)
    cursors = dict.fromkeys(ids,0)
    last=0
    stage="ace_generate"
    actions={}
    events=ctx.job_dir/"ace-events.jsonl"
    def tick(jobs):
        nonlocal last,stage
        now=time.monotonic()
        done=all(j["status"] in TERMINAL for j in jobs)
        if now-last<0.3 and not done:
            return
        last=now
        snapshots=[]
        with events.open("a",encoding="utf-8") as fp:
            for j in jobs:
                sid=j["id"]
                action = ("stop" if ctx.cancelled() or (ctx.job_dir/(sid+".stop")).exists() else
                          "pause" if ctx.pause_requested() or (ctx.job_dir/(sid+".pause")).exists() else "")
                if action and action!=actions.get(sid) and j["status"] not in TERMINAL:
                    c.control(sid,action)
                    actions[sid]=action
                while cursors[sid] < j["seq"]:
                    page=c.store.events(sid,cursors[sid])
                    for event in page["events"]:
                        fp.write(json.dumps(event,ensure_ascii=False)+"\n")
                        if event["event"] in ("abc","plan","audio","dit","decoder"):
                            stage="ace_"+event["event"]
                    if cursors[sid]==page["next_since"]:
                        break
                    cursors[sid]=page["next_since"]
                snapshots.append(dict(session=sid,status=j["status"],frames=j["samples"],
                                      seed=j["options"].get("seed"),target_seconds=j["options"].get("duration"),seq=cursors[sid]))
        cancelling=ctx.cancelled()
        pausing=ctx.pause_requested()
        ctx.update("cancelling" if cancelling else "pausing" if pausing else stage,
                   ace_sessions=snapshots,ace_precision=c.config.get("precision") if c.config else "",
                   completed=sum(s["status"]=="complete" for s in snapshots),total=len(ids),
                   status="cancelling" if cancelling else "pausing" if pausing else "running")
    jobs=c.wait(ids,tick)
    ctx.update("ace_export")
    candidates=[]
    for i,j in enumerate(jobs):
        try:
            candidates.append(export_candidate(c,j,out,i,job))
        except Exception as exc:
            candidates.append(dict(session=j["id"],index=i+1,status="failed",error=str(exc)))
    paused=[j["id"] for j in jobs if j["status"]=="paused" and (not j["samples"] or j.get("checkpoint"))]
    good=[x for x in candidates if x["status"]=="complete"]
    result=dict(candidates=candidates, partial=len(good)!=len(jobs), engine="ACE Flash",
                parent_job=req.get("parent_job",""), style=req["style"],lyrics=req["lyrics"])
    if good:
        result.update(audio=good[0].get("audio"),abc=good[0].get("score"),plan=good[0].get("plan"))
    ctx.update("ace_export",result=result)
    if not good and not paused:
        if all(j["status"]=="stopped" for j in jobs):
            raise Cancelled("已停止 ACE 会话，保留可用片段")
        raise RuntimeError(" · ".join(x.get("error") or x["status"] for x in candidates))
    return result,paused


def run(root,ctx):
    configure_environment(root)
    ace.worker_environment(root)
    job=ace.read(ctx.job_dir/"job.json")
    out=ctx.job_dir/"artifacts"
    out.mkdir(exist_ok=True)
    ctx.check_cancelled()
    if job["kind"]=="ace_preview":
        ctx.finish(result=notation(ctx,job["request"],out))
        return
    from vendor.ace_flash.amf.controller import Controller
    c=Controller(root/"userdata/ace/library")
    try:
        result,paused=generate(root,ctx,job,out,c)
    finally:
        try:
            c.release(force=True)
        finally:
            c.store.close()
    if paused:
        ctx.pause(result=result,paused_ids=paused)
    else:
        ctx.finish(result=result,committed=any(x["status"]=="complete" for x in result.get("candidates",[])))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--job-dir",type=Path,required=True)
    args=parser.parse_args()
    ctx=JobContext(args.job_dir)
    try:
        run(args.root,ctx)
    except Exception as exc:
        ctx.fail(exc)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
