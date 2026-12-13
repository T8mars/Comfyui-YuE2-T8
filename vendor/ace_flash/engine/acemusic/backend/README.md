# Flash inference backends

English · [简体中文](../../docs/i18n/zh/acemusic/backend/README.md) · [日本語](../../docs/i18n/ja/acemusic/backend/README.md) · [한국어](../../docs/i18n/ko/acemusic/backend/README.md)

The command line and web service use the same session coordinator. It owns the music-token timeline, fixed-window streaming, whole-song rendering and audio publication. Backend selection changes the resident models that answer its requests.

| Directory | Language model | Music tokens → latent → PCM |
| --- | --- | --- |
| `mlx/` | The looped language model with the DSpark drafter | MLX DiT and audio decoder |
| `pytorch/` | The looped language model in a Linux vLLM worker, on plain Transformers (`--lm-backend transformers`), or on the captured-graph runtime (`--lm-backend nanovllm`) | PyTorch DiT and audio decoder |
| `src/cpp/` | The looped language model on llama.cpp, with the DSpark drafter when converted | DiT and audio decoder on llama.cpp's ggml |

## Check the PyTorch audio models independently

The resident worker loads `pytorch/dit.py` and `pytorch/audio_decoder.py`. The DiT uses the release weight directory and the native flow sampler. The decoder accepts a float32 latent with 128 channels and returns 48 kHz stereo. Each command loads only the selected audio model. Local MPS replay used PyTorch 2.15.0 and Transformers 5.12.1.

Replay an existing request JSON containing `music_tokens`, `condition` and `seed`. Supply the initial noise and latent saved by the reference generation. Then run the decoder from that **reference latent** to isolate the decoder comparison. Both commands print sample-aligned metrics and save the actual float32 output. Add `--min-snr-db` with the established tolerance for your fixture to make a regression fail the command.

```sh
PYTHONPATH=. python src/tools/dev/check_pytorch_audio.py dit \
  --assets "$DIT_DIR" --request request.json --noise noise.npy \
  --reference reference-latent.npy --out replay/latent.npy
PYTHONPATH=. python src/tools/dev/check_pytorch_audio.py decoder \
  --assets "$DECODER_DIR" --latent reference-latent.npy \
  --reference reference-pcm.npy --out replay/pcm.npy
```

## Run the PyTorch worker

Run from the repository root. All backends read the same models directory, `models/` in this repository unless `--models` names another:

| Directory | Contents |
| --- | --- |
| `lm/` | Language-model checkpoint: `model.safetensors`, `config.json`, the tokenizer files and `loop/` (`config.json`, `weights.safetensors`) |
| `drafter/` | DSpark draft model: `model.safetensors`, `config.json`. Used by the MLX language model; vLLM accepts an explicit `--drafter` or the local cache prepared by `acemusic setup --with-drafter` |
| `dit/` | `weights.safetensors`, `config.json` and `tokenizer/` |
| `decoder/` | `weights.safetensors` and `config.json` |

`--target`, `--drafter`, `--dit` and `--decoder` each replace one of the four.

The audio environment needs a platform build of PyTorch, plus NumPy, Transformers and safetensors. The released PyTorch DiT uses conditional predictions only. Its default AB3 sampler takes 15 integration steps and evaluates the model 16 times. On CUDA and ROCm the DiT can use the installed causal-conv1d and flash-linear-attention kernels. The `pytorch` extra installs flash-linear-attention; without it Transformers runs the gated delta rule in PyTorch, and a 768-frame window takes 2.1 s instead of 1.35 s on an RTX 3080. The DiT's `generate` metrics name the kernels in use as `gdn_backend` and `conv_backend`. The LM environment needs vLLM with the Model Runner V2 logits processor API. The reference ROCm build is `0.34.0rc1.dev1108+gf8b29fab4`. DSpark requires a build that supports its speculative decoding method. Pass `--drafter` to use the draft model with vLLM.

```sh
python -m acemusic.generate \
  --backend pytorch --lm-backend vllm \
  --models "$MODELS" \
  --ar-python "$VLLM_PYTHON" --audio-python "$TORCH_PYTHON" \
  --caption "$CAPTION" --lyrics "$LYRICS" --abc --out runs
```

The coordinator uses NumPy and SciPy on all platforms. Each completed session saves the raw 48 kHz stereo decoder output in `audio.f32`. CLI exports and workbench downloads apply one BS.1770 integrated gain targeting −16 LUFS before a 4× oversampled soft clip (−2 dB knee, −0.01 dB threshold), then write 24-bit stereo WAV. The clipper can slightly change the final loudness. Live playback streams the original float samples directly from the decoder. Opening or replaying a finished version uses one gain for the whole track. Streaming is the CLI default. Add `--whole-song` to render once after the final music token. Omitting `--seed` generates a new song seed. When the two workers share a GPU, vLLM's KV cache and memory share are sized to the card, from 512 MiB and 0.3 on a 10 GB card to 4 GiB and 0.6 above 22 GB. Set `--kv-cache-memory-bytes` and `--gpu-memory-utilization` to change them.

Loop depth is chosen when the language model starts. Set `ACEMUSIC_LOOP_DEPTH` to `1`, `2` (default), or `3`. Each visit to core layers 8–15 shares their weights and has its own cache. The model supports all three depths. Its `loop/config.json` selects orthogonal injection at each visit.

MLX and the PyTorch workers read the same loop configuration. A new GGUF converted with `src/cpp/convert/convert_lm.py` reserves slots for three visits and runs the requested number from the same file. At startup it checks that the GGUF and the selected checkpoint use the same injection configuration. The DSpark drafter declares its feature indices for each depth in `target_layer_ids_by_depth`. MLX and vLLM select those indices when opening the draft, using the same weight files for all depths. The patched GGUF converter records the same three index lists in the draft GGUF, and the C++ worker selects one at load. All three use target-only sampling when a matching draft is unavailable.

The serving worker loaded the BF16 weights and processed two prompts individually. All 48 greedy tokens and their log probabilities matched across depths 1, 2 and 3. The first prompt also produced identical prefill activations at all 24, 32 and 40 logical layers respectively.

The MLX and C++ runtime checks used the installed release LM as a short-generation fixture with orthogonal injection enabled at each of the three depths. MLX covered plan, score and music stages at batch sizes one and two. The C++ check loaded one converted GGUF at all three depths. These smoke checks cover inference mechanics.

On Apple Silicon the default LM and audio backends are MLX. To run the PyTorch audio stack on Metal, pass `--backend pytorch --audio-device mps --lm-backend mlx`, with an optional compatible `drafter/` in the models directory. Each worker can have its own Python environment. On Linux, PyTorch uses device `cuda` for either CUDA or ROCm.

On a Moore Threads GPU, install PyTorch's MUSA build with the matching `torch_musa`, plus `torchada` and vLLM's MUSA build (`vllm_musa`), and run the same commands. `acemusic/host/accelerator.py` imports `torch_musa` and `torchada` before the first `import torch` in every worker, which redirects `torch.cuda` onto the MUSA device, so the CUDA code paths, the `cuda` device name and the memory budgets all apply unchanged. `TORCHADA_FORCE_CUDA_AVAILABLE=1` is set for that purpose, since torchada otherwise leaves `torch.cuda.is_available()` False on MUSA so that a program can detect the platform. The DiT picks the native MUSA attention kernels through Transformers SDPA, and TorchInductor (the audio decoder's default compile) stays off on MUSA unless `ACEMUSIC_COMPILE=1` asks for it. A quantized checkpoint loads there instead of being dequantized: vLLM's compressed-tensors gate compares a CUDA capability number (75 for Turing and up, 89 for FP8) with the number a MUSA card reports for its own arch (31 on an MTT S5000), which never reaches it, so `allow_musa_quantization` in `lm_plugin.py` lowers that gate to the reported number — for the FP8 and INT8 schemes on cards whose `supports_fp8()` is true, and for the weight-only 4-bit scheme when the build carries the Triton W4A16 kernel, which implements what `lm-int4` holds (group int4 with zero points). Without the change the gate refuses the checkpoint before a scheme is even chosen, and the weight-only fallback would dequantize it to BF16 — the memory the quantized checkpoint is loaded to save. The service starts the released DSpark drafter in `drafter/` by default on this card, and `--drafter DIR` selects another.

Measured on an MTT S5000 (vLLM 0.32, PyTorch audio on the same card), one 12 s song at seed 42 with the native architecture: `lm` decoded at 100.9 tokens/s and loaded 3.95 GiB of weights, `lm-fp8` at 97.0 tokens/s and 2.49 GiB, `lm-int4` at 55.8 tokens/s and 1.96 GiB. The eight-bit checkpoint runs on the platform's `MUSARowWiseTorchFP8ScaledMMLinearKernel`; the four-bit one runs on `TritonW4A16LinearKernel`, whose unpacking of each nibble and BF16 multiply is what makes it the slowest of the three. Four bits is therefore the choice for its footprint, not its speed, and `lm-int4` now needs no environment change.

### Several songs at once

Songs that ask for `concurrency` 2–4 (and the same sampling) run as one group. The vLLM worker reports `max_batch` 4, its `max_num_seqs`: each song of a group runs the stage protocol in its own thread and submits its requests to one AsyncLLM, whose event loop runs on a thread of its own, and vLLM's scheduler decodes whichever requests are in flight together, whatever their stage. Seeds, sampling parameters and the logits processors' settings (window penalty, ABC vocabulary limit) stay per request; a cancel aborts only its own request, and a low-VRAM pause holds the whole engine once for the group. `ACEMUSIC_SPLIT_VOCAB=1` keeps one song at a time, because its embedding follows the stage of the request admitted last.

Running four songs together raises throughput, but the first song finishes later, since the four share the GPU until the end. The same seed gives the same song at `concurrency` 1 in every run. In a group it does not, and two groups need not agree with each other: the per-request seed fixes the random draws, but the logits of a batch of four differ from those of one request in the last BF16 bits, and once a nearly tied token is drawn differently the songs part.

## Portable Transformers baseline

`pytorch/lm_transformers.py` runs the same released checkpoint in stock Transformers. It is the baseline for platforms without vLLM or MLX: CUDA, ROCm, Metal, or the CPU. Choose it with `--lm-backend transformers`, and a device with `--lm-device` (default: `cuda`, then `mps`, then `cpu`). It takes `--target`, the BF16 checkpoint; `--bits`, `--drafter` and `--kv-cache-memory-bytes` do not apply.

```sh
python -m acemusic.generate --backend pytorch --lm-backend transformers \
  --models "$MODELS" --caption "$CAPTION" --abc --out runs
```

The runtime builds a `Qwen3_5ForCausalLM` from the checkpoint's text config and expands its 24 physical layers to the loop's logical visits (`8, 8-15 twice, 16-23`), applying the learned injection at the start of each core visit as `flash_loop.py` does. Transformers keeps its own attention-backend selection for the device, as for any other model; nothing is pinned to a particular kernel. Decoding is one token at a time through the Transformers cache, with the released window penalty, top-k and top-p recipe and the same stage vocabulary limits, so the text and music tokens follow the other runtimes. There is no speculative draft model and no batching: this is a correctness and portability baseline, not a speed one.

## The captured-graph runtime (`--lm-backend nanovllm`)

`pytorch/lm_nanovllm.py` serves the same checkpoint through a hand-written Qwen3.5 backbone in
`pytorch/nanovllm/`. It exists for AMD on ROCm, where Windows has no vLLM build and MLX does not
run at all, and it does what the portable baseline cannot: the decode step is **one captured HIP
graph**. The 32 layer
visits, the 8 full-attention layers, the 24 gated delta rule layers, the loop injection and the
output head all replay with a single launch.

On Windows it is the language model for an AMD GPU (`--lm-backend` names none): the service
passes `--backend pytorch --lm-backend nanovllm`, so a launch needs only the released weights,
PyTorch and Triton — no HIP build of the C++ programs and no GGUF conversion. Linux runs the
ROCm build of vLLM there instead, and `--lm-backend nanovllm` still works on it.

```sh
python -m acemusic.generate --backend pytorch --lm-backend nanovllm \
  --models "$MODELS" --caption "$CAPTION" --abc --out runs
```

That runtime needs the ROCm build of PyTorch, Triton and the released checkpoint, and nothing
else from this repository. `acemusic setup` cannot prepare it: the managed environment is the
NVIDIA CUDA one (CPython 3.13 on Windows), so setup stops on an AMD card instead
of installing several GB it cannot use and points at `ACEMUSIC_PYTHON`. The combination the
Windows path was checked with is `torch 2.14.0+rocm10.1.0` with `torchvision`/`torchaudio` at
the same ROCm version, the `rocm-sdk-*` 10.1.0 wheels, CPython 3.14 x64 and
`triton-windows 3.9.0.post30`; the DiT additionally wants `flash-linear-attention` (the
`pytorch` extra) and reaches `causal_conv1d` when it is installed
(`src/tools/install_causal_conv1d_rocm_win.py` builds it against the ROCm SDK in the environment).
README.md has the commands. A CPU-only or CUDA-only PyTorch fails at the first decode with no
device, so check the interpreter before starting a song:
`python -c "import torch; print(torch.version.hip, torch.cuda.get_device_name(0))"`.

It takes `--target`, `--lm-device` and `--bits`; `--drafter` and `--kv-cache-memory-bytes` do not
apply. A compressed-tensors checkpoint written by LLM Compressor (`pack-quantized` W4A16 or
W8A16) is used at the width it was written with, so `--target` alone is enough; asking for a
different `--bits` is refused rather than silently ignored. On a bfloat16 checkpoint `--bits`
selects the runtime packing: 4 (the default) is the fastest and the smallest, 8 is a rounding
closer to bfloat16 and a third slower, and 16 keeps bfloat16.

What the implementation has to get right, and why:

* **AOTriton must be enabled by hand.** PyTorch's ROCm flash path only accepts an architecture
  outside its default list with `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`; without it the
  prefill silently runs the math kernel. The worker sets the variable before its first CUDA call
  and probes the kernel once at start-up, so the log says which path the prefill takes.
* **The prefill can use fused attention, the decode cannot.** Flash attention refuses a non-null
  `attn_mask`, and a cache needs a mask or an exact-length slice — which a captured graph cannot
  have. Decode therefore uses a Triton kernel that reads the live sequence length from device
  memory and loops `while start < ctx`; that kernel was measured to capture and replay correctly
  at every length from 1 to 8 192 with a cosine of 0.999999 against a float32 reference, so one
  graph serves the whole song and no length buckets are needed.
* **One KV cache per visit, not per layer.** The repeated core layers share their weights but not
  their keys and values. Sharing a slot looks correct at prefill — a visit rewrites the whole
  range before it reads it — and is wrong for every decode step after it.
* **The recurrent state stays float32**, as the checkpoint's `mamba_ssm_dtype` says. Decode also
  runs the gated delta rule as a float32 token step rather than `fla`'s fused bfloat16 kernel:
  the fused kernel is 2 % faster and disagrees with a float32 step by cosine 0.9992 over 29
  tokens, which compounds through 32 visits. `transformers`' own recurrence is the reference this
  matches.
* **The graph is captured after the stage's real prefill**, because the recurrent and convolution
  states are part of what it advances. The snapshot that is restored afterwards has to be
  synchronised before the warmup stream starts; otherwise the restore puts back the state the
  warmups left behind and every later token is decoded at the wrong position. A capture that
  raises falls back to eager decoding with a warning naming the exception. One graph serves every
  stage of a session: it decodes one row from caches that are its own buffers, so a prefill in
  front of a replay is the only thing a new stage needs. Capturing again cost a quarter of a
  second per stage for nothing.
* **The projections that share an activation are folded into one.** The four delta-rule
  projections, the query/key/value trio and the gate/up pair each read the same normalized row,
  so `combine()` concatenates their rows and the layer splits the result back out. Same rows in
  the same order — the logits do not move — and 186 packed layers become 96.
* **Weights are packed to 8 or 4 bits for the decode step** (`nanovllm/quant.py`), four by
  default. A batch-one token step is a GEMV per projection, so it is bound by the bytes a step
  must read; packing turns 3.63 GiB per token into 0.64 GiB at 4 bits or 1.28 GiB at 8. A
  prefill still runs `F.linear` on the weights dequantized into one shared scratch buffer,
  because a prefill has many rows to multiply and dequantizing again costs a rounding error next
  to the FFN. The head keeps its rows: `set_vocabulary` scores only the stage's music ids,
  134 MiB instead of 1.07 GiB, so packing it would buy 4 %.
* **A standard compressed-tensors checkpoint is read, not re-quantized.** `quant.py` takes the
  `weight_packed`/`weight_scale` tensors LLM Compressor writes, unpacks them with
  `compressed_tensors`' own helper (the one vLLM's WNA16 scheme uses) and re-packs only the
  four-bit nibble order so a group is one contiguous read. The group size and the optional zero
  point come from the file; a per-row int8 file keeps the faster ungrouped kernel. Formats this
  runtime cannot run — activation quantization (W8A8), FP8, act-order `weight_g_idx` — are
  refused with the module's name instead of being dequantized behind the user's back.
  `src/tools/compress_lm.py` writes these checkpoints with LLM Compressor's own recipes.
* **A prefill dequantizes inside the matrix multiply, not into a scratch.** Up to
  `ACEMUSIC_NANOVLLM_GEMM_MAX_ROWS` (512) rows, `quant._gemm_int8`/`_gemm_int4` unpack the
  weight tile into registers and multiply it there, so each weight byte is read once and never
  written back. On the INT8 checkpoint that took a 219-token prefill's matrix work from 214 ms
  to 90 ms (2.4×) and the INT4 one from 387 ms to 110 ms (3.5×), which removed the regression
  packed prefill had against bfloat16. Above the threshold rocBLAS on the scratch buffer wins
  and the layer says so; the crossover was measured at about 600 rows.
* **W8A8 runs the integer multiply where it pays and nothing else.** A checkpoint with int8
  activations (`int-quantized`, LLM Compressor's W8A8) keeps a one-row decode on the
  weight-only GEMV: that step is bound by weight bytes, so quantizing one row of activations
  would add a launch and save no traffic. Several rows at once quantize the activation per
  token and hand both operands to `tl.dot` as int8 with an int32 accumulator. On this card
  that kernel is 2.8× faster than dequantize-then-bfloat16-dot at 8 rows and 2.1× at 219, so
  a 1 024-token prefill is 150 ms against W8A16's 211 ms while decode stays identical (78.5
  against 78.0 tok/s). The price is accuracy: 8-bit activations moved the logits to cosine
  0.981–0.998 of bfloat16 where weight-only int8 reaches 0.9992–0.9998, and one of six probed
  rows changed its argmax. `src/tools/quantize_lm.py --w8a8` writes that format with RTN;
  `src/tools/compress_lm.py --scheme W8A8` writes the SmoothQuant + GPTQ version, which is the
  one to prefer when calibration data is available.
* **The activation after the merged MLP projection is one launch.** `layers.silu_mul` reads the
  gate and up halves of the merged projection in place — each row's stride, so a prefill's split
  view is not copied — and rounds the activation to bfloat16 before the multiply, the order the
  two-step Transformers chain uses; its output is bit-identical to `F.silu(gate) * up`.
* **The four-bit kernel reduces group by group inside a wide chunk.** Each group of 64 columns
  occupies 32 bytes, and one read per group left the memory system 32-byte segments that it
  could not coalesce: the kernel ran at 70 GB/s, half of what the eight-bit one reached. The
  packing now puts a group's first half of columns in the low nibbles and its second half in the
  high nibbles, so a 1 024-column chunk of a row is one contiguous read and the scale is applied
  to a per-group partial sum. That took four bits from 60 to 82 tok/s.
* **The gated delta rule's decode step is two launches, not thirty.** `_torch_recurrent` was the
  accurate choice — `fla`'s bf16 kernel disagrees with a float32 step by cosine 0.9992 — but it
  materialised the 1 MiB float32 state of each of the 24 visits a dozen times over: 2.48 ms of a
  15.6 ms token, plus 0.21 ms for the gated norm that follows it. `gdn._gdn_decode_kernel` keeps
  the same arithmetic in float32 — the Q/K L2 norm with its `1e-6`, `beta`, and
  `-exp(A_log) * softplus(a + dt_bias)` — one program per (head, 8 value columns), reading and
  writing the state once, and `_gated_norm_kernel` applies `weight * rms(y) * silu(z)` with the
  reference's roundings. The two replace about 750 graph nodes with 48, and take those 24 visits
  from 2.69 to 0.84 ms; the backbone graph went from 15.6 to 12.0 ms per token. The step is
  bit-identical to the Torch chain on the same inputs (`src/tests/test_lm_nanovllm.py`,
  `FusedDeltaRule`).
* **Nothing in the sampler may sync, and nothing small may cross the bus per token.** Counting
the penalty window in Python and handing the `(row, factor)` pairs to the device cost about
0.9 ms of a 19 ms token here — most of the sampler — because each of the two small
host-to-device copies costs 0.3 ms on this stack. The window therefore lives in a device
buffer that the stage extends by one element per token, and `lm_nanovllm._penalty_kernel`
applies it in a single launch: one program per window entry, each writing the row only when no
earlier entry shares it, with `penalty ** count` taken from a table rounded once in double
precision. That is the reference count's arithmetic to the bit, at 1.15 ms per token on the
32 770-row vocabulary and 1.28 ms on the full 280 845-row one, against 3.31 and 4.23 ms.
`truncate` builds its keep-mask from one stable sort and a cumulative sum with no host round
trip, and the chosen row is turned into a token id in the same read-back that reports it.
* **DSpark is implemented, exact, and switched off.** `nanovllm/dspark.py` loads the draft model
  (five attention layers over a cache of features projected from the target's layers 1, 8, 15,
  22 and 29, plus the release's Markov head), and `nanovllm/speculative.py` runs a round: draft a
  block, verify it in one forward, keep the prefix the target agrees with. Greedy rounds commit
  exactly the tokens one-at-a-time decoding writes, which the opt-in test
  `ACEMUSIC_TEST_WEIGHTS=1 python -m unittest tests.test_lm_nanovllm.Speculation` checks over
  8 tokens, and sampled rounds use the standard rejection test, so a round never changes what
  the song contains. What stops it is the price of the verification pass on this card: the
  delta-rule layers carry a state that advances one position at a time, so a nine-row block
  costs nine times their work — 150 ms against 21 ms for one captured decode — and a round of
  three accepted tokens measured 320 ms, 0.2× of plain decoding (46 tok/s). Writing a fused
  block kernel for the gated delta rule, the way `mlx/lm.py` and the C++ backend do, is the
  change that would make it pay; until then the runtime decodes one token at a time.

Measured on an RX 9060 XT (gfx1200, 16 GiB, PyTorch 2.14 + ROCm 10.1), 219-token prompt, greedy
decode, music-stage vocabulary (32 770 scored rows):

| runtime | weights | decode | weights per token |
| --- | --- | ---: | ---: |
| `--lm-backend transformers` | bf16 | 15.3 tok/s | 3.63 GiB |
| `--lm-backend nanovllm` (`ACEMUSIC_NANOVLLM_EAGER=1`) | bf16 | 17.7 tok/s | 3.63 GiB |
| `--lm-backend nanovllm` (graph) | bf16 | 34.3 tok/s | 3.63 GiB |
| `--bits 4`, the default | int4 | 76–82 tok/s | 0.64 GiB |
| `--bits 8` | int8 | 63 tok/s | 1.28 GiB |

Those two rows and the ones above them were measured in different sessions of the same card,
whose clock and thermal state move the absolute rate by up to a third. Measured back to back
in one session, greedy with the music head and an argmax read back per token, the fused gated
delta rule is worth 1.26× at four bits (68.6 against 54.6 tok/s with
`ACEMUSIC_NANOVLLM_GDN_FUSED=0`), and the gap between four and eight bits narrows to 1.09×
(68.6 against 62.9) once the elementwise work it used to pay for is gone.

Four bits is the default because it is both the fastest and the smallest; the loss is in the
logits, not in the song — see the accuracy paragraph below.

Packing is worth 1.9× over bfloat16 at 8 bits and 2.3× at 4 bits. Cosine of the prefill logits
against the bfloat16 runtime is 0.9998 at 8 bits (top-10 unchanged, same argmax) and 0.992 at 4
bits (top-10 6–8 of 10, same argmax on three prompts): eight bits is a rounding of each weight to
1/127 of its row's largest magnitude, four bits to 1/7 of its group's, and the looped core applies
the same 16 layers twice per token, so a four-bit error has a second visit to grow in. A decode
step at 8 bits is 78 % weight reads; of the rest, the 24 gated-delta-rule visits are now 0.84 ms
(state and gated norm included), the elementwise work between the projections about 0.7 ms, and
the decode attention 0.26 ms at a 260-token context — 2.3 ms at 2 048, where `_decode_kernel`
runs one program per query head with no split over the cache and reaches only 15 GB/s. That is
the next thing to fix here, not the weight kernel.

### Device memory, and why four bits must not cost more than eight

The runtime packs the released weights as it loads them, and the per-group scale search needs a
float32 copy of one projection at a time. That copy has to die with the call. It used to stay on
the module, next to the packed bytes: 5.0 GiB of float32 tiles for this checkpoint, on top of
0.74 GiB of four-bit weights, so the four-bit model held **7.7 GiB** of device memory — three
times what the eight-bit one held — and peaked at 10.0 GiB while loading. With the DiT and the
audio decoder resident, that does not fit on a 16 GiB card: the driver spilled it into system
memory and the music stage ran at 25 tokens a second instead of 50. `narrow()` now keeps the tile
local, and a four-bit model holds 2 507 MiB.

At the same weight width, the two language models are now within 11 % of each other on this card:

| 4-bit deployment | weights on device | KV cache | state | buffers | held |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--lm-backend nanovllm` (`--bits 4`) | 1 836 MiB (738 packed + 1 097 bf16 embedding) | 384 | 25 | 100–260 | **2 507 MiB** |
| `--lm-backend cpp` (llama.cpp `Q4_K_M`) | 1 261 MiB (+650 MiB host-mapped) | 384 | 26 | 589 | **2 259 MiB** |

Loading the runtime peaks at 5.7 GiB, because the bfloat16 checkpoint sits on the card while it
is packed tile by tile; packing on the host first would remove that peak, and it is why a launch
loads the language model before it renders anything.

llama.cpp's advantage is that it keeps the token embedding table on the host (`CPU_Mapped`) and
quantizes it; this runtime keeps it in bfloat16 on the card, because the music stage scores rows
of it every token. Quantizing that table is the next 1.1 GiB down; nothing else here is large.

One song, one command line, the audio worker (DiT and decoder) resident, streaming, the music
stage of a 200-token instrumental:

| runtime | 4-bit | 8-bit |
| --- | ---: | ---: |
| `--lm-backend nanovllm` | **46.6 tok/s** | 39.9 tok/s |
| `--lm-backend cpp` (llama.cpp) | 39.4 tok/s | — |

So the captured-graph runtime at four bits is 1.2× llama.cpp at the same width, and four bits is
1.17× its own eight bits once both models share the card. The plan stage measures 30–33 tok/s for
all of these: it is a handful of tokens, so its rate is dominated by the first-token latency.

The same card, the same command line, `--staged`, a 6-second song, 150-token music stage, both
runtimes measured back to back:

| runtime | 4-bit | 8-bit |
| --- | ---: | ---: |
| `--lm-backend cpp` (llama.cpp, Q4_K_M / Q8_0) | 3.3–3.4 s | 3.4–3.5 s |
| `--lm-backend nanovllm` | **2.5 s** | **2.8 s** |

At the width each file is written in, that is 1.3× llama.cpp's four bits and 1.2× its eight. The
whole comparison moves with the card's temperature — llama.cpp's four-bit stage ran 2.8 s once and
3.3 s an hour later — so only back-to-back runs are worth quoting.

A compressed-tensors checkpoint is now the deployment format: `src/tools/quantize_lm.py` and
`src/tools/compress_lm.py` write `pack-quantized` files and the runtime loads them without
re-quantizing. Measured in one process, two models resident, the same prefix and music-stage
vocabulary, three 100-token rounds alternating between the pair (medians):

| weights | runtime packing | compressed-tensors |
| --- | ---: | ---: |
| INT8, per-row vs group 128 | 50.0 tok/s | 49.2 tok/s |
| INT4, symmetric G64 vs asymmetric G128 | 103.8 tok/s | 109.2 tok/s |

Those pairs are within noise of each other — the four-bit file with zero points even came out
slightly ahead — so a checkpoint can be chosen for its accuracy and portability rather than for
speed. The absolute numbers move with the card's clock state between sessions; only the
same-process comparison is quoted.

The remaining headroom is bytes, not arithmetic. A straight read of the packed weights reaches
168 GB/s in this card's per-layer launch pattern and 212 GB/s as one contiguous tensor, and the
eight-bit kernel runs at 155 GB/s: it is within 8 % of what the same 96 launches can read. The
largest items left are the two hundred or so elementwise kernels between the projections, the
four-bit quantization error, and the 0.76 ms head. Not implemented: batching (`max_batch` is
one) and any error-compensated 4-bit scheme (GPTQ or AWQ), which is what would make four bits as
accurate as eight.

Two switches exist for isolating a problem, both off in normal use:

* `ACEMUSIC_NANOVLLM_EAGER=1` decodes without a graph.
* `ACEMUSIC_NANOVLLM_DECODE_ATTN=sdpa` replaces the Triton decode kernel with a masked SDPA over
  the whole cache. It is slower and fixes one padded length per graph, so it only exists to tell
  a Triton fault from a model fault.

`ACEMUSIC_NANOVLLM_BITS` (4, 8, 16) sets the width when no `--bits` is given, and
`ACEMUSIC_NANOVLLM_GROUP`, `_BLOCK`, `_CHUNK`, `_WARPS`, `_STAGES` and `_STREAM` are the kernel's
tile shape and load hints — the values shipped are the ones that measured fastest here, and
pipelining and the cache hint measured inside the noise. Two more select the gated delta rule's
decode step: `ACEMUSIC_NANOVLLM_GDN_FUSED=0` restores the Torch chain for an A/B on the same
song, and `_GDN_BV` (8) and `_GDN_WARPS` (1) are that kernel's value columns per program and
warps — 8 and 1 measured fastest of 4/8/16/32 by 1/2/4/8 here.

Large `index_select` calls are also unsafe on this stack. Gathering 32 770 rows out of the
280 845-row embedding table hung the process with the CPU spinning and no error; 64 rows
returned. The stage vocabulary is therefore built by slicing consecutive id runs, which needs no
gather at all.

## Triton diagnostics

The PyTorch language model performs its gated delta rule, its short convolution and its attention through Triton. Set `ACEMUSIC_TRITON_DEBUG=1` to have the worker print Triton's autotuning: one block per kernel, every configuration it timed and the best one it selected. The switch also sets `FLA_CACHE_MODE=disabled`, because flash-linear-attention otherwise restores tuned configurations for the GPU and the measurement never happens.

Triton also caches the winning configuration in `TRITON_CACHE_DIR`, so a second run prints nothing. Point that variable at an empty directory to see the autotune again:

```sh
ACEMUSIC_TRITON_DEBUG=1 TRITON_CACHE_DIR=/tmp/triton-cache \
  python -m acemusic.generate --backend pytorch --lm-backend transformers \
  --caption "Instrumental piano trio" --out runs
```

`ACEMUSIC_TRITON_COMPILE=1` adds `TRITON_ALWAYS_COMPILE=1`, which recompiles every kernel in place rather than in a temporary cache. `ACEMUSIC_TRITON_DUMP=DIR` adds `TRITON_KERNEL_DUMP=1` and `TRITON_DUMP_DIR=DIR`, writing each kernel's TTIR, TTGIR, LLIR and GPU binary. The output goes to the worker's stderr, so it appears in the terminal and in the session's `logs/lm.log`, never on the JSON protocol stream. A cold cache makes the first tokens slow: compiling and autotuning every kernel can take about two minutes once.

## Native Windows and 10 GB GPUs

The same generation command runs on native Windows with a Windows build of vLLM. It was checked with vLLM 0.33.0 and PyTorch 2.14.0+cu130 on an RTX 3080. The JSON pipes between the coordinator and its workers are UTF-8 on every platform: each worker starts in Python's UTF-8 mode, so a plan holding a character the system code page lacks (gbk, cp1252, cp1251) is written and read as is. Set `VLLM_USE_FLASHINFER_SAMPLER=0` when the build has no FlashInfer. With uv, `uv sync --extra vllm` installs that environment for Python 3.13 from the sources named in `pyproject.toml`: the Windows vLLM wheel, the PyTorch build it is linked against, and tornado, which pyzmq needs under the Windows proactor event loop. On Linux the same extra takes the official vLLM wheel from PyPI. On Windows the DiT maps `weights.safetensors` through NumPy, because safetensors' PyTorch loader fails on files above 4 GiB there.

Set `ACEMUSIC_LOW_VRAM=1` when the language model, the DiT and the audio decoder do not fit on the GPU together. Only one audio model is then on the GPU at a time: a text encoder while a condition is encoded, the DiT while it denoises a window, the audio decoder while it decodes one. The DiT and decoder wait as page-locked copies in host memory, so a return to the GPU is one upload (about 0.2 s for the DiT), and the audio worker's allocations are capped at `ACEMUSIC_AUDIO_VRAM_GIB` (default 4). The text encoders wait as the safetensors file mapping itself, with their embedding tables kept in host memory and only the rows a prompt uses uploaded: on a 16 GB machine their anonymous copies (2.8 GiB) were written to the page file while the language model loaded (in WSL), and reading them back took 4.3 s of the condition's 6.3 s. When a session starts the coordinator asks the audio worker to page them in (`{"prefetch_condition": true}`), overlapping that with Think. Decoder PCM under the cap is not bit-identical to the default path. Keep the sum of the two workers and everything else on the GPU below its physical memory: once Windows moves allocations to shared memory, both workers slow down by an order of magnitude.

The text encoders are stored at 4 bits by default, and their embedding tables always stay in host memory whether low-VRAM mode is on or off: the tables cost 485 MiB each and a song looks up a few hundred rows. The quantization replaces every Linear of each tower whose shape the 64-value block divides — all 150 layers — with bitsandbytes weight-only nf4, taking one tower from 950 to 239 MiB. `ACEMUSIC_ENCODER_BITS=8` instead quantizes 126 of the 150 layers, keeping `mlp.down_proj` in bfloat16, and takes a tower to 560 MiB: bitsandbytes' int8 path also quantizes the *activations*, and that layer's intermediate product reaches a row absmax of 22 400 on a 617-token lyric where every other projection stays below 73, at which point the GEMM returns NaN on 610 of the 628 rows — silently, so `dit.py` checks the encoded condition and raises instead of sampling from it. nf4 does not quantize activations at all (`gemm_4bit` dequantizes the weight and multiplies in bfloat16), so the default width has no such failure mode and quantizes `down_proj` along with everything else. That robustness, not just the 321 MiB per tower, is why 4 is the default. `ACEMUSIC_ENCODER_BITS=0` keeps the encoders in bfloat16. Measured on an RX 9060 XT on the real prompt and lyric of two shipped examples, a tower's encoded tokens keep a cosine against bfloat16 of 0.970 mean / 0.848 worst at 4 bits and 0.997 / 0.973 at 8, all worst cases in the prompt tower; the lyric tower stays above 0.9971 at both. That per-token loss does not reach the audio, because the condition only enters through cross-attention: from an identical seed the sampled latent keeps 0.999854 at 4 bits and 0.999975 at 8, with the worst of 752 built frames at 0.9876 and 0.9981. Together with the host-side tables the DiT loads 3330 MiB and peaks 3630 MiB for a 768-frame window at 4 bits, against 5640 and 5051 with the tables on the card and the encoders in bfloat16; at 8 bits those are 4001 and 4297. Needs `uv sync --extra encoder-quant` (bitsandbytes); without it the encoders stay in bfloat16.

The audio decoder holds and runs its network in float16 on CUDA by default; the inverse STFT stays float32. `ACEMUSIC_DECODER_HALF=0` keeps it in float32. A streamed window decodes eight chunks, which takes 5.6 s in float32 under the 4 GiB cap and 1.8 s in float16, and a chunk's peak memory falls from 3.7 to 1.85 GiB. The output is not sample-identical: over a 360 s song it is 54.6 dB from the float32 output, 49 dB in the worst 5 s. It has not been compared by listening.

Each chunk is one pass of a convolutional decoder that upsamples 128 latents to a 4096-point stereo spectrum, so its memory is dominated by activations that double twice in the last stages. The model avoids copies that only existed to be read once: the SnakeBeta activations broadcast their per-bin parameters where they are and run the whole `x + sin(x·a)²/b` chain in one in-place tensor, the convolutions pad with zeros themselves instead of padding a copy first (`conv1` and the 7×7 head), the residual shortcut is projected before it is repeated rather than after, and the two stereo channels take the decoder stages one after the other instead of both at once. Measured on an RX 9060 XT at 16 GiB, one chunk in float16 with `torch.compile`: 0.05 s and 160 MiB at 8 latents, 0.14 s and 354 MiB at 32, 0.20 s and 708 MiB at 64, 0.36 s and 1.16 GiB at the full 128. The same chunk before those changes took 1.67 s and 5.4 GiB. What is left is the workspace MIOpen picks for the strided transposed convolution (about 640 MiB for one call at the last stage) and the two 2048-bin activations it produces; halving it would mean running those stages on frequency tiles.

Audio worker alone on an RTX 3080, replaying the music tokens of a 360 s song (18 streamed windows) in low-VRAM mode:

| Configuration | Render time | DiT | Decoder | Other |
| --- | --- | --- | --- | --- |
| PyTorch gated delta rule, pageable host copies | 158 s | 44 s | 98 s | 16 s |
| flash-linear-attention, page-locked host copies | 124 s | 31 s | 90 s | 4 s |
| the same in float16, the decoder's default | 66 s | 31 s | 32 s | 4 s |

`ACEMUSIC_COMPILE=1` runs the DiT and the audio decoder through `torch.compile` on CUDA. The audio decoder compiles by default; the DiT waits for `ACEMUSIC_COMPILE=1`, and `ACEMUSIC_COMPILE=0` turns both off. In a DiT window 65% of the GPU time is matrix products and in the decoder 66% is convolutions, which already run in tuned kernels; the compiler fuses the element-wise work between them into Triton kernels. Measured on an RTX 3080 with the float16 decoder, one 768-frame window:

| | Uncompiled | `ACEMUSIC_COMPILE=1` |
| --- | --- | --- |
| DiT alone | 1.50 s | 1.25 s |
| Decoder alone | 1.58 s | 1.10 s |
| DiT then decoder, taking turns in low-VRAM mode | 2.2 s + 2.0 s | 1.9 s + 1.45 s |

- The first use compiles each network: 114 s for the DiT and 106 s for the decoder with an empty cache, during the service warmup. Later starts read TorchInductor's cache (113 MB; `TORCHINDUCTOR_CACHE_DIR`, by default in the temporary directory) and take 27 s and 5 s.
- The DiT is compiled once for every sequence length, so a song with other lyrics, another description or a shorter last window does not compile again. The decoder is compiled for its 128-frame chunk; a shorter chunk, which only a song under 5.12 s has, runs uncompiled.
- Low-VRAM mode moves the weights between the GPU and host memory as before; the compiled networks read them at every call and do not compile again. Peak memory is unchanged.
- No C++ compiler is needed on Windows: Triton uses the C compiler it ships with unless a Visual Studio developer shell or `CC` names another.
- A network that cannot be compiled runs uncompiled, with one line on stderr.
- The output is not sample-identical: 41.9 dB from the uncompiled DiT latent and 51.7 dB from the uncompiled float16 decoder on a test window. It has not been compared by listening.

Through the service, one 90 s song (four streamed windows, INT8 language model, low-VRAM mode, float16 decoder, RTX 3080), twice with each setting:

| | Uncompiled | `ACEMUSIC_COMPILE=1` |
| --- | --- | --- |
| A window while the language model generates: DiT + decoder | 4.6 s + 4.15 s | 4.1 s + 3.0 s |
| The last window, after the language model has finished | 1.5 s + 1.8 s | 1.4 s + 1.45 s |
| First audio | 11.6 s, 11.7 s | 11.6 s, 13.2 s |
| Song complete | 34.8 s, 35.0 s | 32.5 s, 34.5 s |

The windows get about a fifth faster, which is the margin a slower GPU needs to keep rendering ahead of playback. The time to the complete song hardly changes: for this song it is set by the language model, which wrote its 2249 music tokens in 28 to 30 s while sharing the GPU.

The gated delta rule already runs in flash-linear-attention's Triton kernel. Two kernels Transformers also looks for would add little here: the causal convolution it replaces with PyTorch takes 6.4% of a DiT window's GPU time, and the full-attention layers 9% including their own matrix products.

With the language model generating at the same time on the same GPU, every stage runs slower than alone: the 360 s song took 230 s end to end with the float16 decoder (INT8 language model, 311 s before these changes), of which about 76 s are worker start.

On one GPU the two workers' kernels time-slice, so a window rendered while music tokens are generated takes about twice as long. On native Windows with an RTX 5060 Laptop (8 GB), the FP8 language model, the FP8 DSpark drafter, `ACEMUSIC_LOW_VRAM=1`, `ACEMUSIC_AUDIO_VRAM_GIB=3.5` and `ACEMUSIC_DECODER_HALF=1`, a 768-frame window then took 6.0–8.4 s in the DiT and about 7 s in the decoder, new audio arrived every 20–27 s against 20.48 s of playback, and a 200 s song gapped for 15.9 s in total. In low-VRAM mode (`ACEMUSIC_LOW_VRAM=1`, which the service chooses for small GPUs) the coordinator therefore pauses the vLLM language model while any window renders: it sends `{"control": "pause"}` on the worker's standard input and the worker calls `pause_generation(mode="keep", clear_cache=False)` until `{"control": "resume"}` arrives (at most 15 s), keeping the request and its KV cache, so the tokens are unchanged. A cancel reaches the worker the same way. The language model needs 25 frames per second of music and decodes faster than that alone, so it catches up between windows. With the pause the same song's windows took 2.8–3.2 s in the DiT and 3.6–3.9 s in the decoder, it played without a gap and finished in 164 s instead of 204 s, and the first packet arrived after 15.1 s instead of 22.5 s (the encoder page-in above now overlaps Think too). Its music tokens, latents and PCM were bit-identical to the run without the pause. `stage_end` reports the time held as `paused_seconds`.

`--staged` is for a GPU that cannot hold both workers. The language model writes the whole song and exits, and only then does the audio worker start, so the two never share the GPU. Audio begins after the last music token instead of streaming while tokens arrive, and every song pays the start of both workers.

Measured on an RTX 3080 with the INT8 language model and streamed windows; times include about 65 s of worker start:

| GPU memory | Options | Song | Total time | Peak memory of the workers |
| --- | --- | --- | --- | --- |
| 10 GB | `ACEMUSIC_LOW_VRAM=1` | 360 s | 311 s | 4.2 GiB + 4.2 GiB at once |
| 8 GB, emulated by holding 2 GiB in another process | `ACEMUSIC_LOW_VRAM=1`, `--staged` | 240 s | 241 s | 4.2 GiB, one worker at a time |
| 10 GB | `ACEMUSIC_LOW_VRAM=1`, `ACEMUSIC_SPLIT_VOCAB=1` | 360 s | 287 s | 3.2 GiB + 4.2 GiB while music tokens are generated |
| 8 GB, emulated the same way; INT4 language model | `ACEMUSIC_LOW_VRAM=1`, `ACEMUSIC_SPLIT_VOCAB=1` | 240 s | 201 s | 2.7 GiB + 4.2 GiB while music tokens are generated |

`ACEMUSIC_SPLIT_VOCAB=1` is a prototype for the vLLM worker on CUDA. The language model's embedding table is also its output head: 1.07 GiB, of which 0.95 GiB are text tokens. With the option, the text rows wait in host memory and are on the GPU only during the Think and ABC stages; the control and music rows stay on the GPU. In the music stage the head scores only those rows, so a text token cannot be sampled there, as in the MLX runtime; the text stages score the whole vocabulary as before. That stage then needs about 1 GiB less (INT8 alone: 4.2 to 3.2 GiB) and runs faster with the smaller head (INT8 alone: 140 to 160 token/s). It turns on vLLM's `enable_prompt_embeds`, so the input embeddings are computed outside the compiled backbone. A song from the same seed differs from the one without the option.

A DSpark drafter carries two more copies of that table, its input embedding and its output head. vLLM shares them with the language model when they are equal, which the split table no longer is. `python -m acemusic.backend.pytorch.lm_reduce_drafter` writes a drafter for this case: no embedding of its own, and only the control and music rows of its output head and Markov bias, with the `d2t` table vLLM uses for a reduced draft vocabulary. It proposes control and music tokens only, so the Think and ABC stages decode at the speed of plain decoding. The reduced drafter also runs without `ACEMUSIC_SPLIT_VOCAB`; the original drafter with it brings its own full table and saves nothing.

Language model alone on an RTX 3080, INT8, 6,000 music tokens, 1 GiB KV cache; memory is the worker's dedicated GPU memory while music tokens are generated:

| Drafter | `ACEMUSIC_SPLIT_VOCAB` | Token/s | Tokens per step | GPU memory |
| --- | --- | --- | --- | --- |
| none | off | 135 | 1.00 | 4.7 GiB |
| none | on | 161 | 1.00 | 3.8 GiB |
| original | off | 138 | 2.26 | 5.6 GiB |
| reduced | off | 163 | 2.24 | 5.6 GiB |
| reduced | on | 202 | 2.49 | 4.7 GiB |

End to end on 10 GB the drafter does not shorten a song's total time, because the DiT and the audio decoder take longer than the language model: a 360 s song with INT4, the split and the reduced drafter took 279 s, the same as INT4 alone, with the music tokens finished in 95 s instead of 111 s.

vLLM checks at startup that `--gpu-memory-utilization` of the GPU is free (its default is 0.92). Pass a lower share to `generate` when the audio worker is already on the GPU. The KV cache size still comes from `--kv-cache-memory-bytes`.

`--target` can also be a compressed-tensors checkpoint of the language model: pack-quantized projections in groups of 32, asymmetric INT4 or symmetric INT8, with the embedding left in BF16. vLLM runs these with its Marlin kernel. `src/tools/quantize_lm.py` writes such a checkpoint from the BF16 one without calibration data. `--bits 4` or `--bits 8` with the vLLM language model selects one: `--target` when it holds that width, otherwise `MODELS/lm-int4` or `MODELS/lm-int8`, the same directories the profile and the desktop setup use. vLLM does not quantize as it loads, so a missing checkpoint is an error that names the `quantize_lm.py` command, not a silent BF16 run. `--bits 8` means INT8: the released `lm-fp8` and `lm-mxfp8` also store 8-bit weights but in another format, so they are loaded with `--target` (or the service's `--precision fp8` / `mxfp8`), and a `--target` whose format differs from `--bits` is refused rather than swapped. The language model reports them as `FP8` and `MXFP8`, not `8-bit`, so a song is not resumed on a model of another format.

`src/tools/generate.ps1` wraps the generation command for PowerShell: it sets the two environment variables, takes the weight directory and the Python interpreter as parameters, and `-LowVram` selects the low-VRAM mode.

## Replay a real song

The existing replay command accepts a saved request with the ordered music tokens, condition and session seed. Use its original `--backend mlx` (default) or add `--backend pytorch`. Pass the same saved full-song noise to both to compare their offline latents. Each output directory contains the stream and offline latents, timing for each window and, with the decoder enabled, a hash of the committed PCM.

```sh
PYTHONPATH=. python src/tools/dev/bench_dit_mlx.py --backend pytorch \
  --assets "$DIT_DIR" --decoder-assets "$DECODER_DIR" \
  --request "$REQUEST_JSON" --noise "$NOISE_NPY" --out "$REPLAY_DIR"
```

## Run the C++ backend

`--backend cpp` runs all three models in two C++ programs: the language model on llama.cpp (`acemusic-lm`), the DiT and the audio decoder on ggml, the tensor library inside llama.cpp (`acemusic-audio`). The Python workers in `backend/cpp/` only pass requests on; they need NumPy and nothing else from the array frameworks.

The two halves are chosen separately, so `--lm-backend cpp` runs only the language model in `acemusic-lm` and leaves the DiT and the decoder to the backend `--backend` names. With `--backend pytorch --lm-backend cpp` the audio models keep their released PyTorch weights and the music tokens come from the converted GGUF, 4-bit `lm-Q4_K_M.gguf` by default; with `--backend cpp --lm-backend vllm` the reverse. Both routes need the models of both halves where a weight set is not shared: the C++ language model reads `MODELS/gguf/` (and `drafter.gguf` when it was converted), while `dit/`, `decoder/` and `lm/` stay as the frameworks expect them.

The C++ DiT and decoder are a fallback, not a default: on the same card they render several times slower than PyTorch, so `--backend cpp` is worth choosing only where torch cannot see the GPU. Every start that does render audio in `acemusic-audio` logs a warning saying so.

### Install prebuilt programs

Choose the `acemusic-cpp-` archive and its `.sha256` file from the same release as your ACE Music installation. For a development checkout, use the latest matching main-branch artifact or run the workflow manually for your branch, then unzip the workflow artifact first. Each package includes both workers and `llama-quantize`. [Releases](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases) · [C++ backend package builds](https://github.com/ACE-Music/ACE-Music-V1-Flash/actions/workflows/cpp.yml)

Pull requests run model-free checks and list the targets affected by the change. Automatic compilation happens on main after the merge. CI compares the worker sources, included headers, pinned llama.cpp build and per-target compiler settings with the previous main revision. A Windows Vulkan SDK change schedules only that package. An unchanged target is skipped even when its cache has expired. Releases and manual runs request every package and build any whose matching binaries are unavailable.

| Machine | Package suffix |
| --- | --- |
| Apple silicon, macOS 14 or newer | `macos-arm64-metal.tar.gz` |
| Linux x64, Vulkan GPU | `linux-x64-vulkan.tar.gz` (built on Ubuntu 24.04) |
| Linux x64 or ARM64, CPU | `linux-x64-cpu.tar.gz` or `linux-arm64-cpu.tar.gz` (built on Ubuntu 22.04) |
| Windows x64, Vulkan GPU or CPU | `windows-x64-vulkan.zip` or `windows-x64-cpu.zip` |

The x64 packages target CPUs with AVX2, BMI2, FMA and F16C. Vulkan packages use the system Vulkan loader and GPU driver. For macOS and Linux, extract into the worker's default directory. For example, on Apple silicon:

```sh
cd ~/Downloads
shasum -a 256 -c acemusic-cpp-macos-arm64-metal.tar.gz.sha256
mkdir -p "${XDG_DATA_HOME:-$HOME/.local/share}/acemusic/cpp"
tar -xzf acemusic-cpp-macos-arm64-metal.tar.gz -C "${XDG_DATA_HOME:-$HOME/.local/share}/acemusic/cpp"
```

On Windows, for example, install the Vulkan package with PowerShell:

```powershell
$zip = "$HOME\Downloads\acemusic-cpp-windows-x64-vulkan.zip"
$expected = ((Get-Content "$zip.sha256" -Raw) -split '\s+')[0]
if ((Get-FileHash $zip).Hash -ne $expected) { throw "Package checksum mismatch" }
Expand-Archive $zip -DestinationPath "$HOME\.local\share\acemusic\cpp" -Force
```

Set `ACEMUSIC_CPP_DIR` to the directory containing the two workers to select a different installation. Without an override the worker checks `src/cpp/build` in a source checkout first, then the per-user directory. On machines using the base Python environment, run `uv sync` and point `ACEMUSIC_PYTHON` at its interpreter when starting the CLI service. Existing GGUF weights can be used immediately.

### Optional source build

For a custom build, choose the device with the llama.cpp options (`-DGGML_CUDA=ON`, `-DGGML_HIP=ON`, `-DGGML_VULKAN=ON`; Metal is on by default on macOS).

```sh
cmake -S src/cpp -B src/cpp/build -DLLAMA_BUILD_TOOLS=ON
cmake --build src/cpp/build -j --target acemusic-lm acemusic-audio llama-quantize
```

The first line downloads llama.cpp at the revision fixed in `src/cpp/CMakeLists.txt` into `src/cpp/build/_deps/llama-src` and applies `src/cpp/llama.patch` to it (the loop of the Qwen3.5 graph, the shared core layers and the output range). The revision is a commit hash, so a build never follows upstream changes; updating means changing the hash and refreshing the patch. The patch step needs `git`. To build from a llama.cpp tree of your own, apply the patch to it and pass `-DLLAMA_DIR=path`.

On Windows a HIP build compiles llama.cpp with `hipcc`, because CMake has no HIP language there; a Clang C compiler sits beside it, and `HIP_DEVICE_LIB_PATH` names the device libraries. When the ROCm SDK comes from the `rocm[devel]` wheels that `pip` installs into a Python environment, `src/cpp/CMakeLists.txt` finds all of that itself: it asks `python -m rocm_sdk path --root` for the SDK, sets `ROCM_PATH` and `HIP_DEVICE_LIB_PATH` from it, takes `clang.exe` and `hipcc.exe` from there, reads the architecture from `amdgpu-arch`, and takes the resource compiler from the Windows SDK. Configure and build from that environment (`CONDA_PREFIX` or `VIRTUAL_ENV` names it):

```powershell
cmake -S src/cpp -B src/cpp/build -G Ninja -DGGML_HIP=ON
cmake --build src/cpp/build -j --target acemusic-lm acemusic-audio
```

The HIP runtime keeps part of itself in DLLs that no link step names, so a program started by hand needs the SDK's `bin` directories on `PATH` as well; the worker adds them (`backend/cpp/engine.py`) and the build copies the ones the link step names beside the programs. With a system ROCm install, set `ROCM_PATH` and `HIP_DEVICE_LIB_PATH` yourself and pass `-DCMAKE_CXX_COMPILER=<ROCm>/bin/hipcc.exe -DCMAKE_C_COMPILER=<ROCm>/lib/llvm/bin/clang.exe`; `-DAMDGPU_TARGETS=gfxNNNN` names the device when `amdgpu-arch` cannot.

### Prepare GGUF weights

If you have the safetensors weights, set `MODELS` to their directory and convert them into `$MODELS/gguf`. For a prebuilt installation, extract the matching llama.cpp source archive for its Python converter and set `LLAMA_CPP` to the extracted directory. A source build already has it under `src/cpp/build/_deps/llama-src`. In a separate conversion environment, install `$LLAMA_CPP/requirements/requirements-convert_hf_to_gguf.txt`. Set `QUANTIZE` to the packaged `llama-quantize` executable if you want 8-bit or 4-bit weights. [Matching llama.cpp source archive](https://github.com/ggml-org/llama.cpp/archive/ed2153e708de813c35559102aed43b3085179c27.tar.gz)

```sh
mkdir -p "$MODELS/gguf"
python "$LLAMA_CPP/convert_hf_to_gguf.py" "$MODELS/lm" --outfile lm-24.gguf --outtype f16
python src/cpp/convert/convert_lm.py --gguf lm-24.gguf --lm "$MODELS/lm" --out "$MODELS/gguf/lm.gguf"
python src/cpp/convert/convert_dit.py --dit "$MODELS/dit" --out "$MODELS/gguf/dit.gguf"
python src/cpp/convert/convert_audio_decoder.py --decoder "$MODELS/decoder" --out "$MODELS/gguf/decoder.gguf" --f16
# Optional: the DSpark draft model. The language model uses it when the file is present.
python "$LLAMA_CPP/convert_hf_to_gguf.py" "$MODELS/drafter" --target-model-dir "$MODELS/lm" --outfile "$MODELS/gguf/drafter.gguf"
# Optional: quantized language models for --bits 8 and --bits 4.
"$QUANTIZE" "$MODELS/gguf/lm.gguf" "$MODELS/gguf/lm-Q8_0.gguf" Q8_0
"$QUANTIZE" "$MODELS/gguf/lm.gguf" "$MODELS/gguf/lm-Q4_K_M.gguf" Q4_K_M
# Optional: the same for the draft model. Its markov head and confidence projection stay
# float16, the width the C++ program reads them at, so the options come before the files.
"$QUANTIZE" --tensor-type markov_w1=f16 --tensor-type markov_w2=f16 \\
    --tensor-type ctx_mix=f16 --tensor-type conf_proj=f16 \\
    "$MODELS/gguf/drafter.gguf" "$MODELS/gguf/drafter-Q8_0.gguf" Q8_0
"$QUANTIZE" --tensor-type markov_w1=f16 --tensor-type markov_w2=f16 \\
    --tensor-type ctx_mix=f16 --tensor-type conf_proj=f16 \\
    "$MODELS/gguf/drafter.gguf" "$MODELS/gguf/drafter-Q4_K_M.gguf" Q4_K_M
```

Generate from the command line, or start the web service on the same backend:

```sh
python -m acemusic.generate --backend cpp --caption "$CAPTION" --lyrics "$LYRICS" --out runs
acemusic serve --backend cpp --fixed-window --port 23765
```

The service reads `lm/`, `dit/` and `decoder/` of the models directory for the model information it shows, next to `gguf/`. The language model's precision is chosen at start with `--bits`, and defaults to the smallest converted model that is installed: `lm-Q4_K_M.gguf`, then `lm-Q8_0.gguf`, then `lm.gguf`. A C++ language model shares the card with the audio models, so 4 bits is the default; on a card with room to spare, `--bits 8` or `--bits 16` loads the larger file. The page's precision switch is for the MLX backend.

The draft model follows the same choice but its floor is 8 bits, `drafter-Q8_0.gguf`: a 4-bit conversion cut the proposals that held from 7.5% to 4.0% and made the stage slower (20.3 s against 14.0 s for 256 tokens on an RX 9060 XT) while freeing only 250 MiB, so `--bits 4` still drafts from 8 bits and a `drafter-Q4_K_M.gguf` in the folder goes unused. `--bits 16` loads `drafter.gguf`. Only the file that exists is used, so an unfinished conversion still drafts from what is there.

`acemusic-lm` writes its whole initialization to stderr, which the worker copies into the session's `logs/lm.log`: the requested options, the model and context parameters llama.cpp made of them, the ggml devices, llama.cpp's memory fitting and its own tensor placement. llama.cpp logs the latter at trace level, so the program raises the threshold while the models load and lowers it again before sampling. The vocabulary loader emits one debug line per control token that is not an end token (about 33 thousand for this vocabulary, all through the tokenizer program in the audio worker); the program filters them and prints their count as one line instead. Each stage then reports its split (`prefill`, `draft`, `decode`, `speculate`, `rollback`, `sampling`), which tells GPU work from sampler work.

With a GPU present the compute threadpool defaults to one thread (`--threads N` on the program, `0` for llama.cpp's own count of physical cores): with every layer offloaded the pool only carries a few host-side operations, and each extra thread cost about 0.7 cores of CPU with no measured speed gain. On an RX 9060 XT with the F16 `lm.gguf` and `drafter.gguf` (7 proposals per round), 150 tokens took 73 ms each and 0.8 CPU cores at one thread, against 3.5 cores at sixteen.

How much the draft model is asked for is a per-machine choice, so it is two options: `--draft-text` for the think and score stages, `--draft-music` for the music tokens. Each is a number of proposals per round, 0 to 8 (the converted draft model proposes in blocks of eight), and 0 decodes that class of tokens without the draft model; with both at 0 the C++ worker does not load `drafter.gguf` at all. Each round costs one draft pass and one target pass whatever its size, so a length pays off in proportion to how many proposals hold: about 40% hold for text tokens, which roughly doubles the rate, while about 20% hold for music tokens, where one draft pass per target token costs more than the tokens it saves (36 ms against 57 ms per token on an RX 9060 XT). The C++ defaults are therefore 7 for text and 0 for music; MLX keeps its measured table unless a length is given. Tune on the machine that renders: the stage lines in `logs/lm.log` report `draft`, `decode` and `speculate` seconds for the stage just finished.
