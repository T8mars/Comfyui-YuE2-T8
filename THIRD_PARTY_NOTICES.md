# Third-party code notices

The Oobleck VAE and SnakeBeta implementation in `modeling_vae.py` is derived
from stable-audio-tools commit `a6ae0cdf8b2eb1567a4b42ceadddec3712d99d45`.
The module hierarchy, weight normalization and activation equations preserve
the checkpoint's original inference implementation.

- Oobleck / stable-audio-tools: Copyright (c) 2023 Stability AI, MIT.
  Full text: `licenses/stable-audio-tools-MIT.txt`.
- SnakeBeta / BigVGAN: Copyright (c) 2022 NVIDIA CORPORATION, MIT.
  Full text: `licenses/SnakeBeta-NVIDIA-MIT.txt`.

These notices cover the identified source code and retain its original licenses.
The YuE2 model checkpoint weights are separately licensed under CC BY-NC 4.0;
see MODEL_LICENSE for the scope and full terms. This does not relicense third-party code.

The optional YuE2-VAE-RS decoder loader in `vendor/yue2_vae_rs` is unmodified code by Ruach Studio and
Viktor Zhuromskyy (https://github.com/igrbible/Ruach_Studio), Apache-2.0; its `LICENSE`, `NOTICE` and
`UPSTREAM.json` (source revision and SHA-256) are kept beside it. The YuE2-VAE-RS x3 weights are not
included; they are adaptations of m-a-p's YuE2-Vae under CC BY-NC 4.0 (credit YuE2, m-a-p and Ruach Studio):
https://huggingface.co/goldhub/YuE2-RS-Finetunes/tree/main/VAE-RS, DOI 10.5281/zenodo.24167962.

The optional 256 chain in `vendor/yue2_vae_rs256` is adapted from the same authors' `yue2_vae_rs256.py`, Apache-2.0.
Its `LICENSE`, `NOTICE` and `UPSTREAM.json` (source revision and SHA-256) are kept beside it, and the file says what
changed. The U1 and D256 weights are not included; they are adaptations of m-a-p's YuE2-Vae under CC BY-NC 4.0
(credit YuE2, m-a-p and Ruach Studio): https://huggingface.co/goldhub/YuE2-VAE-RS-x3/tree/main/VAE-RS.

Reference-voice support also uses the following upstream projects and models:

- Seed-VC source, Copyright (c) Plachtaa and contributors, GPL-3.0. The vendored
  source and full license are in `vendor/seed-vc`.
- Demucs source and HTDemucs weights, Copyright (c) Facebook AI Research and
  contributors, MIT: https://github.com/facebookresearch/demucs and
  https://github.com/adefossez/demucs.
- NVIDIA BigVGAN source and weights, MIT:
  https://github.com/NVIDIA/BigVGAN and https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x.
- OpenAI Whisper small weights, Apache-2.0 model distribution:
  https://huggingface.co/openai/whisper-small.
- RMVPE is distributed under MIT by the VoiceConversionWebUI model repository;
  CAMPPlus is distributed under Apache-2.0 by FunASR. Their original model
  cards remain applicable.

All third-party code and weights retain their original terms. Nothing in this
repository changes or combines those licenses into the YuE2 model license.

The standalone AI creation assistant adapts text rules and provider/metadata
helpers from the owner's `T8mars/comfyui-minimax-h3-prompt-enhancer-T8` project,
commit `b09412575ef726b4b7637f7279f1848108435607`, with the owner's authorization.
Its original notice is retained at `app/yue2_app/assistant_rules/T8-LICENSE.txt`;
this integration does not grant a general license to the source project.
The official YuE2 skill snapshot and ABC helpers retain Apache-2.0 at
`app/yue2_app/assistant_rules/official_skills/yue2-music/LICENSE`, pinned to
`92a73cc7652fcc1f937855e4b765e0a0edd7ff2e`. Source records remain beside the files.

The optional local runtime uses llama-cpp-python / llama.cpp from the JamePeng
Windows distribution. Its packaged license notices remain in that runtime.
CUDA runtime libraries copied from the existing bundled CUDA 12 environment
remain governed by NVIDIA's original redistribution terms; no Torch code is
imported into the assistant worker for this purpose.


RVC training and inference code is vendored from
https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
at commit 81eed5e8f68b6bed1789f682fe78cdd324495afc, MIT;
see vendor/rvc/LICENSE, UPSTREAM.json and PATCHES.json for attribution and local changes.
RVC base asset provenance and hashes are recorded in app/yue2_app/rvc_assets.json.

Optional FlashAttention wheels in the full bundle derive from
https://github.com/Dao-AILab/flash-attention (BSD-3-Clause), version 2.8.3,
commit 060c9188beec3a8b62b33a3bfa6d5d2d44975fab. The multi-architecture wheel is
published by https://github.com/mjun0812/flash-attention-prebuild-wheels;
the separate SM120 wheel was compiled locally. Bundle extras include the
upstream license and build/verification provenance. They are not enabled by default.

Microsoft Visual C++ x64 runtime 14.42.34438.0 is redistributed unmodified from
Visual Studio Community 2022's `VC/Redist/MSVC` directory, under its original
Microsoft Software License Terms, not this project's MIT license. Microsoft
signatures and SHA-256 hashes were checked; see `vendor/msvc-runtime/manifest.json`.
The installer places these DLLs beside the bundled Python executable. It does
not install another Python or modify the Windows system runtime.
Redistribution list: https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution
License terms: https://visualstudio.microsoft.com/license-terms/vs2022-ga-community/

Optional YuE2 song-style training uses three hash-pinned resources from
Mothersuperior. `tokenizer_head_joint_v4.pt` and `nar_lora_joint_v4.pt` are from
https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4
at commit `f2278a2e005dc4ecc421c53a0929f62b3aeb2280`.
`minted_regularizer_pack.pt` is from the Mothersuperior/yue2-minted-corpus
dataset at commit `5d00559c3daa5cfb7a61fbe32158c8c08f9b5f35`.
The source repositories declare CC BY-NC 4.0; their non-commercial and
attribution requirements remain applicable. Exact URLs, sizes and SHA-256
values are recorded in `app/yue2_app/yue2_training_assets.json`.

The WebUI bundles Bootstrap Icons 1.13.1. Bootstrap Icons is Copyright (c)
2019-2025 The Bootstrap Authors and licensed under MIT. The full license is at
`app/web/vendor/BOOTSTRAP-ICONS-LICENSE.txt`.

## YuE2-3B-RS-TW-2.0x0.75

The optional [goldhub / YuE2-RS-Finetunes](https://huggingface.co/goldhub/YuE2-RS-Finetunes/tree/1543b79caff4c7b9a951ec9dbd07f91cc2d84abc) merge RS-TW 2.0 × 0.75 by Ruach Studio is based on [m-a-p / YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) and licensed CC BY-NC-SA 4.0. Its weights are not included in any package.

BF16 SHA-256 `b15e9960634884079ba74093d7e82fd0d5e3c8e9995c1e12206bf818dac508d3`.

## YuE2-RS-FTW-4.6B v2

[goldhub / YuE2-RS-FTW-4.6B_v2](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B_v2/tree/989cd2a56cdf68c3c4eb0da0831c5e0cdafa1f59) is based on [m-a-p / YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B). The upstream model card specifies CC BY-NC-SA 4.0. The local full bundle carries the original, unmodified BF16 weights, upstream LICENSE, model card, and base notices under `models/YuE2-RS-FTW-4.6B_v2/`. Code-only packages omit the weights. Retain the upstream attribution and license files when sharing the model.

BF16 SHA-256 `931726c912d105c115645e6428e49fd53b5c878eff212796212dd2e9ecceadca`.
