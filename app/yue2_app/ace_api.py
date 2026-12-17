"""Studio-owned ACE artifacts, task controls and local-only preview routes."""
import io
import json
import sqlite3
import urllib.parse
import wave
from contextlib import closing
from pathlib import Path

from . import ace_config as ace
from .asset_library import AssetLibrary
from .io import atomic_json, json_file_lock, within, public_job
from vendor.ace_flash.amf.store import key


def reconcile(root, directory, status):
    """Only invoked at service start, after the recorded worker has stopped."""
    status.update(resumable=False, error="ACE 任务中断，未发现有效存档。原文件已保留。")
    if status.get("failed_stage")=="queued":
        status.update(status="paused",stage="paused",resumable=True,paused_before_start=True,error="")
        return
    try:
        ids = ace.read(directory/"ace-sessions.json", [])
        if not ids:
            return
        from vendor.ace_flash.amf.store import Store
        store = Store(root/"userdata/ace/library")
        try:
            paused, finished = [], []
            for sid in ids:
                j = store.get(key(sid))
                if j["status"]=="paused":
                    store.verify(j)
                    if not j["samples"] or j.get("checkpoint"):
                        paused.append(sid)
                elif j["status"]=="complete":
                    finished.append(sid)
            if paused or finished:
                status.update(status="paused",stage="paused",resumable=True,
                              paused_ids=paused,finished_ids=finished,error="")
        finally:
            store.close()
    except Exception as exc:
        status["error"]="检查原存档失败，文件未删除。"+str(exc)


def preserve_resume(root, directory, status):
    """Keep a recoverable checkpoint reachable if a continuation fails before admission."""
    if status.get("kind")!="ace_resume" or status.get("status") not in ("failed","cancelled"):
        return False
    if status.get("archive_removed") or status.get("resumed_by"):
        return False
    request=ace.read(directory/"job.json")["request"]
    ids=request.get("sessions",[])+request.get("finished",[])
    if not ids:
        return False
    # An interrupted launch can fail before the new worker writes its session list.
    if not (directory/"ace-sessions.json").exists():
        atomic_json(directory/"ace-sessions.json",ids)
    candidate=dict(status)
    candidate.pop("failed_stage",None)
    reconcile(root,directory,candidate)
    if not candidate.get("resumable"):
        return False
    if candidate.get("finished_ids") and not candidate.get("paused_ids") and status["status"]=="cancelled":
        return False
    status.update(status="paused",stage="paused",resumable=True,paused_before_start=False,
                  paused_ids=candidate["paused_ids"],finished_ids=candidate["finished_ids"],
                  resume_notice="本次续作未完成，原存档仍可使用。"+(status.get("error") or ""))
    atomic_json(directory/"status.json",status)
    return True


def resume(store, directory, job, status, data):
    if status.get("resumed_by"):
        return store.get(status["resumed_by"])
    if data or status["status"]!="paused" or not status.get("resumable"):
        raise ValueError("请从可续作的 ACE 存档继续，不能更改运行参数")
    with json_file_lock(directory/"status.json"):
        if status.get("paused_before_start"):
            if not ace.settings(directory.parents[2])["enabled"]:
                raise ValueError("请先启用 ACE Flash")
            (directory/"pause.requested").unlink(missing_ok=True)
            status.update(status="queued",stage="queued",paused_before_start=False,finished_at=None,resumable=False)
            atomic_json(directory/"status.json",status)
            with store.lock:
                store.jobs[job["id"]]=status
                store.pending.put(job["id"])
            return public_job(status)
        new = store.create("ace_resume", {"parent_job":job["id"],"project_id":status.get("project_id","")},
                           source=job.get("source","api"),result_panel=job["result_panel"],
                           client_request_id="resume-"+job["id"])
        status.update(resumed_by=new["id"],resumable=False,status="cancelled",stage="ace_continued",error="已从该存档继续生成")
        atomic_json(directory/"status.json",status)
        with store.lock:
            store.jobs[job["id"]]=status
        return new


def promote(root, directory, status):
    if status.get("asset_ids") or status["kind"]=="ace_preview":
        return
    req=ace.read(directory/"job.json")["request"]
    result=status.get("result") or {}
    good=[x for x in result.get("candidates",[]) if x["status"]=="complete"]
    if not good and not result.get("abc"):
        return
    library=AssetLibrary(root)
    project=req.get("project_id","")
    ids=[]
    def save(kind, content, label, sid=""):
        if not content:
            return None
        token = f"ace/{directory.name}/{sid}/{kind}"
        provenance=dict(studio_origin=token,job_id=directory.name,job_kind=status["kind"],
                        session=sid,parent_job=req.get("parent_job"),inputs=req.get("_local_references",[]))
        title=(label+" · "+status["summary"])[:190]
        with closing(library.connect()) as db:
            row=db.execute("SELECT asset_id FROM revisions WHERE json_extract(provenance_json,'$.studio_origin')=? LIMIT 1",
                           (token,)).fetchone()
        if row:
            asset_id=row[0]
        elif kind in {"work","midi"}:
            asset_id=library.import_file(within(directory,Path(content)),kind=kind,title=title,
                           provenance=provenance,metadata=dict(source_job_id=directory.name,
                           track_group_id=token,engine="ace",session=sid))["id"]
        else:
            asset_id=library.create_text(kind=kind,text=content,title=title,provenance=provenance)["id"]
        if project:
            library.add_to_project(project,asset_id,role="audio" if kind=="work" else kind)
        ids.append(asset_id)
        return asset_id
    try:
        for x in good:
            sid=x["session"]
            name="版本 "+str(x["index"])
            x["asset_id"]=save("work",x.get("audio"),name,sid)
            x["midi_asset_id"]=save("midi",x.get("midi"),name+" MIDI",sid)
            save("score",x.get("score"),name+" 乐谱",sid)
        if not good:
            save("score",result.get("abc"),"转谱")
        if project:
            save("style",req.get("style"),"曲风")
            save("lyrics",req.get("lyrics"),"歌词")
        status["asset_ids"]=ids
        status.pop("asset_error",None)
    except Exception as exc:
        status["asset_error"]="任务文件已保留，入库失败。"+str(exc)
    with json_file_lock(directory/"status.json"):
        current=ace.read(directory/"status.json")
        current.update(result=result,asset_ids=status.get("asset_ids",[]),asset_error=status.get("asset_error",""))
        atomic_json(directory/"status.json",current)


def preview(handler,root,job,sid,start):
    import numpy as np
    entry=next((e for e in job.get("ace_sessions",[]) if e["session"]==key(sid)),None)
    if not entry:
        raise ValueError("会话不属于该任务")
    count=entry["frames"]
    start=max(0,count-48000*12) if start is None else int(start)
    if not 0<=start<count:
        raise ValueError("尚无可预听音频")
    frames=min(count-start,32*48000)
    library=root/"userdata/ace/library/versions"
    file=within(library,library/sid/"audio.f32")
    with file.open("rb") as f:
        f.seek(start*8)
        raw=f.read(frames*8)
    if len(raw)!=frames*8:
        raise ValueError("预听片段尚未完整写入")
    pcm=np.frombuffer(raw,dtype="<f4")
    buf=io.BytesIO()
    with wave.open(buf,"wb") as w:
        w.setparams((2,2,48000,frames,"NONE",""))
        w.writeframes((np.clip(pcm,-1,1)*32767).astype("<i2").tobytes())
    body=buf.getvalue()
    handler.send_response(200)
    handler.send_header("Content-Type","audio/wav")
    handler.send_header("Cache-Control","no-store")
    handler.send_header("X-Next-Frame",str(start+frames))
    handler.send_header("Content-Length",str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def archive_info(root, queue, job, execute=False):
    """Only remove engine-owned recovery files. Workbench assets and delivered files are independent."""
    import shutil
    from vendor.ace_flash.amf.store import Store
    if queue.state()["current_job"] or queue.state()["queued"]:
        raise ValueError("请等待队列空闲后管理存档")
    if job["kind"] not in ace.KINDS or job["status"] not in ("complete","cancelled","failed"):
        raise ValueError("运行、排队或暂停的会话不可移除")
    if job.get("resumed_by"):
        raise ValueError("请从最新续作任务管理存档")
    if job.get("archive_removed") or job.get("asset_error"):
        raise ValueError("存档已清理或作品尚未完成入库")
    directory=within(root/"outputs/jobs",root/"outputs/jobs"/job["id"])
    ids={key(s) for s in ace.read(directory/"ace-sessions.json",[])}
    if not ids:
        raise ValueError("任务没有可清理的生成存档")
    base=within(root/"userdata",root/"userdata/ace/library")
    for other in tuple(queue.jobs.values()):
        if other["kind"] not in ace.KINDS or other["id"]==job["id"] or other.get("archive_removed"):
            continue
        if other.get("resumed_by") and not other.get("resumable"):
            continue
        if other.get("status")=="paused" and ids.intersection(other.get("finished_ids",[])):
            raise ValueError("有已暂停的批次依赖此存档，请先处理 "+other["id"])
        candidates=(other.get("result") or {}).get("candidates",[])
        if any(item.get("source") in ids or item.get("session") in ids for item in candidates) or ids.intersection(other.get("paused_ids",[])):
            raise ValueError("有重做版本或续作依赖此存档，请先处理 "+other["id"])
    db=Store(base)
    try:
        folders=[]
        size=0
        for sid in ids:
            folder=db.directory(sid)
            if folder.is_symlink() or getattr(folder,"is_junction",lambda:False)():
                raise ValueError("不可清理链接目录")
            within(base,folder)
            if not folder.exists():
                continue
            for path in folder.iterdir():
                if path.is_symlink() or not path.is_file():
                    raise ValueError("存档目录含未知子目录或链接，请人工核对")
                size+=path.stat().st_size
            folders.append((sid,folder))
        if execute:
            for sid in ids:
                folder=db.directory(sid)
                if folder.exists():
                    shutil.rmtree(folder)
                with db.db:
                    db.db.execute("DELETE FROM event WHERE id=?", (sid,))
                    db.db.execute("DELETE FROM song WHERE id=?", (sid,))
            job["archive_removed"]=True
            for x in (job.get("result") or {}).get("candidates",[]):
                x["retake"]=False
            atomic_json(directory/"status.json",job)
            with queue.lock:
                queue.jobs[job["id"]]=job
        return {"sessions":len(folders),"bytes":size,"removed":execute}
    finally:
        db.close()


def get(handler,parsed,store,root):
    query={k:v[0] for k,v in urllib.parse.parse_qs(parsed.query).items()}
    if parsed.path=="/api/ace/training":
        from .ace_training import inventory
        return handler._json(200,inventory(root))
    if parsed.path=="/api/ace/status":
        return handler._json(200,ace.diagnostics(root))
    if parsed.path=="/api/ace/examples":
        return handler._json(200,ace.read(ace.COMPONENT/"engine/acemusic/data/examples.json",[]))
    if parsed.path=="/api/ace/preview":
        return preview(handler,root,store.get(query["job"]),query["session"],query.get("start"))
    return handler._error(404,"未知 ACE 接口")


def post(handler,parsed,store,root):
    data=handler._body_json()
    if parsed.path=="/api/ace/melody":
        from .midi_document import MidiStore
        from .ace_midi import project
        doc = MidiStore(AssetLibrary(root)).get(data["document_id"], data["version"])
        if doc.get("project_id","") != data.get("project_id",""):
            raise ValueError("MIDI 版本与当前项目不一致")
        return handler._json(200,project(doc))
    if parsed.path=="/api/ace/verify":
        return handler._json(200,ace.diagnostics(root,True))
    with store.storage_lock:
        store.assert_writable()
        if parsed.path=="/api/ace/rate":
            from .ace_training import rate
            return handler._json(200,rate(root,data))
        if parsed.path=="/api/ace/settings":
            if store.state()["current_job"] or store.state()["queued"]:
                raise ValueError("请等待当前队列完成再修改 ACE 环境")
            return handler._json(200,ace.configure(root,data))
        if parsed.path=="/api/ace/archive":
            return handler._json(200,archive_info(root,store,store.get(data["job"]),data.get("confirmed") is True))
        if parsed.path in ("/api/ace/control","/api/ace/promote"):
            job=store.get(data["job"])
            if job["kind"] not in ace.KINDS:
                raise ValueError("需要 ACE 任务")
            directory=within(root/"outputs/jobs",root/"outputs/jobs"/job["id"])
            if parsed.path=="/api/ace/promote":
                if job["status"] not in {"complete","paused"}:
                    raise ValueError("请先等待任务完成")
                promote(root,directory,job)
                return handler._json(200,store.get(job["id"]))
            sid=key(data["session"])
            action=data["action"]
            if action not in ("pause","stop") or job["status"]!="running" or not any(
                    j["session"]==sid for j in job.get("ace_sessions",[])):
                raise ValueError("当前会话不可操作")
            (directory/(sid+"."+action)).touch()
            return handler._json(200,{"ok":True})
    return handler._error(404,"未知 ACE 操作")
