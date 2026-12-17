@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0"
echo 仅供个人非商业研究，使用前请阅读使用说明中的授权和来源。
echo 将从 Hugging Face 获取约 1.87 GB 权重及编码器源码，并校验固定的 SHA-256。
echo https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer
choice /C YN /N /M "确认仅限个人研究并开始安装？[Y/N] "
if errorlevel 2 goto cancelled
"runtime\python.exe" -B -X utf8 -c "from pathlib import Path; from app.yue2_app.ace_config import resolve; from vendor.ace_flash.engine.acemusic.finetune.recording_assets import install; install(resolve(Path.cwd())[1])"
if errorlevel 1 goto failed
echo 校验成功，可在训练工作台选择 Music 或 DiT 并导入整曲。
pause
:cancelled
popd
exit /b 0
:failed
echo 安装未完成，请检查网络和模型目录。已有的文件不会被覆盖。
pause
popd
exit /b 1
