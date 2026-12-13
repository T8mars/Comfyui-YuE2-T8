# Acknowledgements and third-party code

English · [简体中文](i18n/zh/docs/ACKNOWLEDGEMENTS.md) · [日本語](i18n/ja/docs/ACKNOWLEDGEMENTS.md) · [한국어](i18n/ko/docs/ACKNOWLEDGEMENTS.md)

## Acknowledgements

ACE Music V1 Flash stands on the work of others. Thank you to the people behind:

| Project | What this model takes from it |
| --- | --- |
| [Towards Looped Models Done Right](https://arxiv.org/abs/2610.23036), [Part II](https://arxiv.org/abs/2610.06833) and [xLLM-Loop](https://github.com/ifm-ai/xllm-loop) | the looped transformer: a prelude, a shared recurrent block run more than once with an input write before each pass, and a coda |
| [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B-Base) | the 2B language model architecture the loop is built into |
| [DSpark](https://arxiv.org/abs/2607.05147), in [DeepSpec](https://github.com/deepseek-ai/DeepSpec) | the draft model that proposes several tokens at once |
| [YuE2](https://arxiv.org/abs/2609.33757) ([code](https://github.com/multimodal-art-projection/YuE)) | planning a song with a score in ABC notation, the method our music tokenizer is trained with, and WildSongBench |
| [εar-VAE2](https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE2) and [εar-VAE](https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE) | the 48 kHz stereo latent, 128 channels at 25 frames per second, that the DiT writes and the audio decoder reads |
| [SheetSage2](https://arxiv.org/abs/2610.05336) and [MERT-v2](https://huggingface.co/m-a-p/MERT-v2-FullSong) | transcribing a song into the score a cover follows; MERT-v2 is the music encoder under it |
| [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) | the project this one grew out of: a language-model planner in front of a DiT, running locally |
| [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | the gated delta rule kernels of the PyTorch backend |
| [MLX](https://github.com/ml-explore/mlx), [vLLM](https://github.com/vllm-project/vllm), [llama.cpp](https://github.com/ggml-org/llama.cpp) | the three runtimes the language model runs on |

## Third-party code

The C++ backend builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) and its ggml library (MIT), downloaded at a fixed revision when you build. Parts of `src/cpp/src` are adapted from [acestep.cpp](https://github.com/ServeurpersoCom/acestep.cpp) (MIT, see `src/cpp/src/acestep.cpp.LICENSE`). The page renders scores with [abcjs](https://github.com/paulrosen/abcjs) (MIT). Covers use [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) (CC BY-NC 4.0), which you install yourself.
