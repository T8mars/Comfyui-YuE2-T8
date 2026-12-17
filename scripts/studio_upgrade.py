"""Local code-only upgrade. No network, model installs or changes to ComfyUI plugins."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import uuid

VERSION = "2.3.1"
BACKUP = "userdata/studio-updates/2.3.1"
ROOT_FILES = {"scripts/configure_models.ps1", "vendor/yue2/cuda_graph.py", "vendor/yue2/nar.py", "vendor/yue2/offloading.py",
              "vendor/yue2/pipeline.py", "studio-files.json","T8 音乐工作室.exe","整合包启动.bat","启动本地整合包.bat","start_webui.bat",
              "使用说明.md","升级旧版整合包.bat","回退整合包.bat","THIRD_PARTY_NOTICES.md",
              "安装整曲录音研究组件.bat","scripts/start_local.ps1","scripts/studio_upgrade.py","scripts/launcher/YuE2Launcher.cs",
              "scripts/launcher/build_launcher.ps1","README.md","USER_GUIDE.md","CHANGELOG.md"}


def allowed(name):
    p = PurePosixPath(name)
    return (not p.is_absolute() and ".." not in p.parts and "\\" not in name and ":" not in name
            and str(p) == name and (name in ROOT_FILES or name.startswith(("app/","vendor/ace_flash/"))))


def checked(root, name):
    if not allowed(name):
        raise ValueError("更新文件不在允许范围内 " + name)
    p = root / name
    if p.resolve() != p or not p.resolve().is_relative_to(root):
        raise ValueError("不能更新链接目录 " + name)
    return p


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def atomic(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(".studio-" + uuid.uuid4().hex + ".tmp")
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def restore(target, folder, records):
    for name, (old, new) in records.items():
        dst = checked(target, name)
        actual = digest(dst) if dst.exists() else None
        if actual not in (old,new) or old and digest(checked(folder,name)) != old:
            raise ValueError("文件在升级后发生改变或备份不完整，已保留现场 " + name)
    for name, (old, new) in reversed(list(records.items())):
        dst = checked(target, name)
        if old:
            if not dst.exists() or digest(dst)!=old:
                atomic(checked(folder,name),dst)
        else:
            dst.unlink(missing_ok=True)


def upgrade(source, target, rollback=False, *, online=False):
    target,source = target.resolve(),source.resolve()
    if (target/"server.json").exists():
        raise ValueError("请先在目标目录运行 stop_service.bat，确认本地服务已停止")
    if not (target/"runtime/python.exe").is_file() or not (target/"app/yue2_app/service.py").is_file():
        raise ValueError("目标必须是完整的 YuE2 本地整合包根目录")
    folder=target/BACKUP
    if folder.resolve()!=folder:
        raise ValueError("备份目录不能是链接")
    receipt=folder/"receipt.json"
    if rollback:
        if not receipt.is_file():
            raise ValueError("未找到本次升级的可回退记录")
        records=json.loads(receipt.read_text(encoding="utf-8"))
        restore(target,folder,records)
        receipt.replace(folder/"rolled-back.json")
        return
    if online:
        if source.parent.parent != target / "cache/updates" or source.name != "T8MusicStudio-Update":
            raise ValueError("更新暂存目录无效")
    elif source==target or source.is_relative_to(target):
        raise ValueError("请把更新包解压到原安装目录外")
    if receipt.exists():
        raise ValueError("已升级或上次升级中断。请先检查版本或回退")
    version=(target/"app/yue2_app/__init__.py").read_text(encoding="utf-8-sig")
    if not any(f'"{v}"' in version for v in ("1.6.14","2.0.0","2.0.1","2.0.2","2.0.3","2.0.4","2.0.5","2.0.6","2.0.7","2.0.8","2.0.9","2.0.10","2.1.0","2.1.1","2.2.0","2.2.1","2.3.0")):
        raise ValueError("此更新包适用于 v1.6.14、v2.0.0、v2.0.1、v2.0.2、v2.0.3、v2.0.4、v2.0.5、v2.0.6、v2.0.7、v2.0.8、v2.0.9、v2.0.10、v2.1.0、v2.1.1、v2.2.0、v2.2.1 和 v2.3.0，其他版本请独立解压完整版")
    files=json.loads((source/"studio-files.json").read_text(encoding="utf-8"))
    if files["version"]!=VERSION or not files["files"]:
        raise ValueError("更新清单格式错误")
    if "studio-files.json" in files["files"]:
        raise ValueError("更新清单不能包含自身")
    records={}
    entries=dict(files["files"])
    entries["studio-files.json"]=digest(checked(source,"studio-files.json"))
    for name,expected in entries.items():
        if digest(checked(source,name))!=expected:
            raise ValueError("更新文件校验失败 " + name)
        dst=checked(target,name)
        old=digest(dst) if dst.is_file() else None
        if old!=expected:
            records[name]=[old,expected]
    folder.mkdir(parents=True,exist_ok=True)
    for name,(old,new) in records.items():
        if old:
            atomic(checked(target,name),checked(folder,name))
    tmp=receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(receipt)
    try:
        for name,(old,new) in records.items():
            dst=checked(target,name)
            atomic(checked(source,name),dst)
            if digest(dst)!=new:
                raise OSError("写入校验失败 " + name)
    except Exception:
        restore(target,folder,records)
        receipt.replace(folder/"rolled-back.json")
        raise


def online_update(source, target, args):
    """Run as a detached process. Only restart this installation and this port."""
    import runpy
    import time
    source, target = source.resolve(), target.resolve()
    if source.parent.parent != target / "cache/updates" or source.name != "T8MusicStudio-Update":
        raise ValueError("无效的更新暂存位置")
    if args.rollback or not args.transaction or not args.pid or not 1024 <= args.port <= 65535:
        raise ValueError("更新参数错误")
    path = target / "logs/update-status.json"
    initial = json.loads(path.read_text(encoding="utf-8"))
    if initial.get("transaction_id") != args.transaction or initial["state"] != "waiting_for_service":
        raise ValueError("本次升级已取消")
    host = "127.0.0.1"
    support = runpy.run_path(str(target / "scripts/apply_update.py"))
    def status(state, message):
        support["atomic_status"](path, dict(state=state, current_version=args.current,
            target_version=args.target_version, transaction_id=args.transaction,
            updater_pid=os.getpid(), message=message))
    def start(version):
        child = support["start_service"](target, host, args.port)
        try:
            support["wait_for_health"](target, host, args.port, version, child)
        except Exception:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=15)
            state = target / "server.json"
            if state.exists() and json.loads(state.read_text(encoding="utf-8")).get("pid") == child.pid:
                state.unlink(missing_ok=True)
            raise
    ready = installed = False
    try:
        status("waiting_for_service", "正在等待工作室退出")
        deadline = time.monotonic() + 90
        while True:
            try:
                state = json.loads((target / "server.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                break
            if state.get("pid") != args.pid or time.monotonic() >= deadline:
                raise RuntimeError("工作室尚未完全停止，请重启后再试")
            time.sleep(.25)
        ready = True
        marker = (target / "app/yue2_app/__init__.py").read_text(encoding="utf-8-sig")
        if VERSION != args.target_version or f'__version__ = "{args.current}"' not in marker:
            raise ValueError("工作室版本发生变化，请重新检查")
        status("installing", "正在备份并安装工作室更新")
        upgrade(source, target, online=True)
        installed = True
        status("verifying_service", "正在验证新版本启动")
        start(VERSION)
    except Exception as exc:
        problem = str(exc)
        if ready:
            try:
                if installed:
                    status("installing", "新版本启动未通过，正在回退")
                    upgrade(source, target, rollback=True)
                if not (target / "server.json").exists():
                    start(args.current)
                problem = f"已恢复原版本 v{args.current}。{problem}"
            except Exception as recovery:
                problem += f"。恢复失败，请查看 logs/update.stderr.log 并使用回退工具。{recovery}"
        status("error", problem)
        raise
    status("complete", f"工作室已更新到 v{VERSION}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("target",type=Path)
    parser.add_argument("--rollback",action="store_true")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--port", type=int)
    parser.add_argument("--current")
    parser.add_argument("--target-version")
    parser.add_argument("--transaction")
    args=parser.parse_args()
    if args.online:
        online_update(Path(__file__).resolve().parents[1], args.target, args)
        raise SystemExit(0)
    try:
        upgrade(Path(__file__).resolve().parents[1],args.target,args.rollback)
    except Exception as exc:
        raise SystemExit("未完成操作。"+str(exc))
    print("已回退，项目与模型均已保留。" if args.rollback else "已升级为 T8 音乐工作室 v2.3.1。旧项目与模型均已保留。")
