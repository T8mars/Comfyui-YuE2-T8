"""Local code-only upgrade. No network, model installs or changes to ComfyUI plugins."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import uuid

VERSION = "2.3.0"
BACKUP = "userdata/studio-updates/2.3.0"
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


def upgrade(source, target, rollback=False):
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
    if source==target or source.is_relative_to(target):
        raise ValueError("请把更新包解压到原安装目录外")
    if receipt.exists():
        raise ValueError("已升级或上次升级中断。请先检查版本或回退")
    version=(target/"app/yue2_app/__init__.py").read_text(encoding="utf-8-sig")
    if not any(f'"{v}"' in version for v in ("1.6.14","2.0.0","2.0.1","2.0.2","2.0.3","2.0.4","2.0.5","2.0.6","2.0.7","2.0.8","2.0.9","2.0.10","2.1.0","2.1.1","2.2.0","2.2.1")):
        raise ValueError("此更新包适用于 v1.6.14、v2.0.0、v2.0.1、v2.0.2、v2.0.3、v2.0.4、v2.0.5、v2.0.6、v2.0.7、v2.0.8、v2.0.9、v2.0.10、v2.1.0、v2.1.1、v2.2.0 和 v2.2.1，其他版本请独立解压完整版")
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


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("target",type=Path)
    parser.add_argument("--rollback",action="store_true")
    args=parser.parse_args()
    try:
        upgrade(Path(__file__).resolve().parents[1],args.target,args.rollback)
    except Exception as exc:
        raise SystemExit("未完成操作。"+str(exc))
    print("已回退，项目与模型均已保留。" if args.rollback else "已升级为 T8 音乐工作室 v2.3.0。旧项目与模型均已保留。")
