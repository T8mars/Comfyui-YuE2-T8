"""One-sequence runner: prefill eagerly, then replay a captured HIP graph per token.

The graph is captured once per stage, after the stage's real prefill, because the recurrent
state and the conv state are part of what it advances. Three things make the capture safe:

* every tensor the graph reads or writes is owned by the runner and never reallocated:
  ``input_ids``, ``positions``, the KV cache, the two recurrent buffers and the output;
* the sequence length the decode attention reads lives in device memory (``kv.ctx``), and the
  Triton kernel loops ``while start < ctx``, so a single graph serves every length;
* the capture runs on a private stream after two warmup steps, and the recurrent state is
  restored afterwards, so the warmups cannot corrupt the song.

A capture that raises (a kernel that cannot be replayed, a driver that refuses the graph)
falls back to eager decoding with a warning naming the exception; the song still completes.
"""

import os

import torch
import torch.nn.functional as F

from ....host.accelerator import is_gpu_type
from ....host.logging_setup import get_logger
from .attention import decode_mode, probe_flash
from .gdn import kernel_names
from .model import load_looped
from .quant import DEFAULT_BITS, quantize, requested_bits
from .state import DEFAULT_CONTEXT, GDNStateCache, StaticKVCache

log = get_logger("lm/nanovllm")

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}


class NanoVLLMRunner:
    """Holds the looped model, its fixed-address caches and the captured decode graph."""

    def __init__(self, checkpoint, *, device=None, dtype="bfloat16", context=DEFAULT_CONTEXT, eager=None):
        self.dtype = DTYPES[dtype]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.context = context
        self.flash = probe_flash(self.device, self.dtype)
        self.model, self.config, self.depth = load_looped(
            checkpoint, device=self.device, dtype=self.dtype, context=context, flash=self.flash
        )
        # Weight-only int4 or int8 cuts the bytes a decode step must read; the head keeps its
        # rows. ``nanovllm/quant.py`` explains why bitsandbytes and torchao are not used. A
        # pack-quantized checkpoint is used at the width it was written with; ``--bits`` only
        # chooses the runtime packing of a bfloat16 one, and it defaults to four: a decode step
        # is bound by the weight bytes it streams, and the C++ language model starts at its
        # 4-bit conversion for the same reason.
        packed = getattr(self.model, "packed_bits", None)
        asked = requested_bits()
        if packed is None:
            self.bits = DEFAULT_BITS if asked is None else asked
            self.quantized = quantize(self.model, self.bits) if self.bits != 16 else 0
        else:
            if asked is not None and asked != packed:
                raise ValueError(
                    f"the checkpoint holds INT{packed} packed weights; --bits {asked} does not apply to it"
                )
            self.bits = packed
            self.quantized = getattr(self.model, "packed_layers", 0)

        attention = next(layer.self_attn for layer in self.model.blocks if layer.block_type == "full_attention")
        gdn = next(layer.linear_attn for layer in self.model.blocks if layer.block_type == "linear_attention")
        self.kv = StaticKVCache(
            self.model.kv_count, context, attention.kv_heads, attention.head_dim, self.dtype, self.device
        )
        self.gdn = GDNStateCache(
            self.model.gdn_count,
            gdn.conv_dim,
            gdn.conv_kernel_size,
            gdn.num_v_heads,
            gdn.head_k_dim,
            gdn.head_v_dim,
            self.dtype,
            self.device,
        )
        self.model.attach(self.kv, self.gdn)

        self.position = 0
        self._graph = None
        self._hidden = None
        self._before_verify = None
        self._inputs = torch.zeros(1, 1, dtype=torch.int64, device=self.device)
        self._positions = torch.zeros(1, 1, dtype=torch.int64, device=self.device)
        # The head scores only the rows a stage may emit. The music stage needs 32 768 music
        # rows and its stop tokens instead of the whole 280 845-row table, which is 128 MiB
        # of weights per token instead of 1.07 GiB; the distribution over those rows is the
        # same one the masked full-vocabulary head produces.
        self.vocabulary = None
        self._head = self.model.embed.weight
        self.disabled = self._eager_by_request(eager)
        self.decode_backend = decode_mode()
        self.weight_precision = {torch.bfloat16: "BF16", torch.float16: "F16"}[self.dtype]
        if self.quantized:
            self.weight_precision = f"INT{self.bits} ({self.quantized} layers)"
            if getattr(self.model, "packed_activations", None) == "int8":
                self.weight_precision = f"W8A8 ({self.quantized} layers)"
        log.debug(
            "nanovllm: {} KV visits, {} delta-rule visits, kernels {}, prefill {}, decode {}",
            self.model.kv_count,
            self.model.gdn_count,
            kernel_names(),
            "aotriton" if self.flash is not None else "torch",
            self.decode_backend,
        )

    @staticmethod
    def _eager_by_request(eager):
        if eager is not None:
            return bool(eager)
        return os.environ.get("ACEMUSIC_NANOVLLM_EAGER", "").lower() in ("1", "true", "yes", "on")

    def set_vocabulary(self, rows):
        """Score only these token ids; ``None`` keeps the whole vocabulary.

        ``rows`` is a sorted list of ids. The music stage's ids are one contiguous range plus
        a few stop tokens, so they are taken as a *view* of the embedding table and only the
        stray rows are copied — no large ``index_select``, which stalls on this ROCm build
        (32 770 rows never return, 64 rows do), and no copy of the range either.
        """
        weight = self.model.embed.weight
        if rows is None or len(rows) >= weight.shape[0]:
            self.vocabulary = None
            self._head = weight
            return None
        ids = list(rows)
        runs = []
        start = previous = ids[0]
        for value in ids[1:]:
            if value == previous + 1:
                previous = value
                continue
            runs.append((start, previous))
            start = previous = value
        runs.append((start, previous))
        pieces = [weight[first : last + 1] for first, last in runs]
        self._head = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
        self.vocabulary = torch.tensor(ids, dtype=torch.int64, device=self.device)
        return self.vocabulary

    def logits(self, hidden):
        """Scores of one hidden row over the current vocabulary (subset ids or all)."""
        return F.linear(hidden, self._head)

    def reset(self):
        """Forget the previous stage's positions, keeping the captured graph.

        The graph holds the decode step for one row: the caches it reads are its own buffers,
        so a replay after a fresh prefill is exactly the first token of the new stage. Capturing
        again would cost a quarter of a second per stage for a graph that solves the same
        problem — ``release`` is what drops it.
        """
        self.kv.reset()
        self.gdn.reset()
        self.position = 0

    @torch.inference_mode()
    def prefill(self, tokens, taps=None):
        """Run the whole prefix and return the logits of its last token.

        ``taps`` is a dict that collects the residual stream at the logical visits named by
        its keys, which is what a DSpark draft model reads.
        """
        if not tokens:
            raise ValueError("the language model needs a non-empty prompt")
        self.reset()
        ids = torch.tensor([tokens], dtype=torch.int64, device=self.device)
        positions = torch.arange(len(tokens), dtype=torch.int64, device=self.device)[None]
        hidden = self.model(ids, positions, decode=False, taps=taps)
        self.position = len(tokens)
        if self.position + 8 > self.context:
            raise ValueError(f"the prefix is {self.position} tokens, the context is {self.context}")
        return self.logits(hidden[0, -1])

    @torch.inference_mode()
    def extend(self, tokens, taps=None):
        """Advance the caches by a whole block and score every position in it.

        The rows must equal calling ``decode`` for each token in turn; that equality is the
        contract speculative verification rests on, and the tests check it. A block runs eagerly
        and a single row replays the decode graph: capturing the block shapes was measured at
        150 ms of replay against 170 ms eagerly on this ROCm build, so it earns nothing here.
        """
        if not tokens:
            raise ValueError("a verification block needs at least one token")
        if self.position + len(tokens) > self.context:
            raise ValueError(
                f"the block would reach {self.position + len(tokens)} tokens, the context is {self.context}"
            )
        if len(tokens) == 1 and self._graph is not None and not taps:
            # A one-row block is exactly a decode step, which already has a graph.
            self._inputs.fill_(tokens[0])
            self._positions.fill_(self.position)
            self.position += 1
            self._graph.replay()
            return self.logits(self._hidden[0, -1])
        ids = torch.tensor([tokens], dtype=torch.int64, device=self.device)
        positions = torch.arange(self.position, self.position + len(tokens), dtype=torch.int64, device=self.device)[
            None
        ]
        hidden = self.model(ids, positions, decode=True, taps=taps)
        self.position += len(tokens)
        return self.logits(hidden[0])

    @torch.inference_mode()
    def verify(self, tokens, taps=None):
        """Score a block and keep its caches, remembering the state it started from.

        A round accepts a prefix of the block, so the caches have to give the tail back: the
        key/value rows of the rejected positions are simply overwritten next round, but a
        linear-attention layer keeps a recurrence that cannot be edited, so ``commit`` puts the
        caches back and re-runs the accepted prefix through them.
        """
        self._before_verify = (self.gdn.snapshot(), self.position)
        return self.extend(tokens, taps)

    @torch.inference_mode()
    def commit(self, accepted, tokens):
        """Keep the first ``accepted`` rows of the verified block and drop the rest."""
        if self._before_verify is None:
            raise RuntimeError("commit needs a verify call before it")
        snapshot, start = self._before_verify
        self._before_verify = None
        if accepted == len(tokens):
            return
        self.gdn.restore(snapshot)
        self.kv.ctx.fill_(start)
        self.position = start
        # The accepted rows are the same tokens, so their keys and values come out identical;
        # only the recurrence needs rebuilding, and this is the simple way to rebuild it.
        self.extend(tokens[:accepted])

    @torch.inference_mode()
    def capture(self, warmups=2):
        """Capture one decode step of the backbone and restore what the warmups advanced."""
        if self._graph is not None or self.disabled or not is_gpu_type(self.device.type):
            return self._graph is not None
        if self.position + warmups + 2 > self.context:
            log.debug(
                "nanovllm: not capturing, the song is {} tokens into a {} token context", self.position, self.context
            )
            return False
        # The snapshot is a pair of device copies on the default stream. The warmups run on a
        # side stream, so the copies have to finish before that stream starts: without this
        # synchronise the restore at the end puts back the state the warmups left behind, and
        # every later token is decoded at the wrong position.
        saved_state = (self.gdn.snapshot(), self.kv.ctx.clone())
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        try:
            with torch.inference_mode(), torch.cuda.stream(stream):
                for step in range(warmups):
                    self._fill(self.position + step)
                    self.model(self._inputs, self._positions, decode=True)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    # The head stays outside: its row count changes per stage, and a captured
                    # shape cannot. One extra launch per token is cheaper than capturing a
                    # second graph for the music stage's 32 770 rows.
                    self._hidden = self.model(self._inputs, self._positions, decode=True)
                torch.cuda.synchronize()
            self._graph = graph
            log.debug("nanovllm: captured the decode graph at position {}", self.position)
            return True
        except Exception as error:
            log.warning(
                "nanovllm: the decode graph could not be captured ({}: {}); decoding eagerly",
                type(error).__name__,
                str(error).splitlines()[0] if str(error) else "",
            )
            self.disabled = True
            return False
        finally:
            # The warmups advanced both caches; put them back before the next real token.
            self.gdn.restore(saved_state[0])
            self.kv.ctx.copy_(saved_state[1])
            torch.cuda.synchronize()

    def _fill(self, position):
        self._inputs.fill_(0)
        self._positions.fill_(position)

    @torch.inference_mode()
    def decode(self, token):
        """One token through the graph (or eagerly) and the logits of the next position."""
        self._inputs.fill_(token)
        self._positions.fill_(self.position)
        self.position += 1
        if self._graph is not None:
            self._graph.replay()
            return self.logits(self._hidden[0, -1])
        hidden = self.model(self._inputs, self._positions, decode=True)
        return self.logits(hidden[0, -1])

    def release(self):
        """Drop the graph and the weights; the process usually exits right after."""
        self._graph = None
        self._head = None
        self.model = None
        self.kv = None
        self.gdn = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
