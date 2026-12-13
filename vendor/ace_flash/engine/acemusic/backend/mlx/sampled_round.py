"""What Flash decoding adds to mlx-dspark's sampled speculative round.

A sampled round drafts a few tokens from the draft model's distributions q, runs the
target over them, and accepts each with probability ``min(1, p / q)`` against the target
distribution p; the first rejected position is redrawn from ``norm(max(0, p - q))``. The
output follows p exactly whatever q is. Four additions:

**Truncation.** ``truncate`` replaces the library's top-k / top-p truncation with the
reference decoder's rule: exactly k tokens, renormalize, then top-p, ties resolved by id.

**Windowed repetition penalty on the target.** The rule the Flash evaluation aligned to:
look at the last ``window`` generated tokens, count how often each distinct token occurs
there, and scale that token's logit by ``penalty ** count`` away from being chosen (a
negative logit is multiplied, any other divided). The prompt is never in the window.
mlx-dspark's own penalties make its loop read the draft back to the host before the
verify forward; here the penalty is computed in the graph from the committed history
(a short host list) and the drafted tokens (still on the device), so the round keeps its
single device sync.

**The same penalty on the draft.** The draft proposes from distributions that do not know
about the penalty, so proposals the penalized target dislikes get rejected. Penalizing q
the same way only raises the acceptance rate.

**Stage vocabulary.** In the music-token stage only the music tokens and the stop tokens
can be generated. ``StageVocabulary`` restricts the target's output head and the draft's
output head to those rows, and the round then runs the draft sampling and the accept test
on that vocabulary instead of the whole one: q, p and the penalty are indexed by position
in the stage's token list, and token ids are mapped at the two ends.

``install`` patches mlx-dspark once per process; ``use`` sets the penalty rule for requests
started inside the block; ``StageVocabulary.enter`` / ``leave`` switch the vocabulary.
"""

from contextlib import contextmanager

import mlx.core as mx
import mlx.nn as nn

_HISTORY = ()
_RULE = (1.0, 1)  # (penalty, window) for requests created now
_CURRENT = None  # the penalizer of the request being decoded (one request at a time)
_STAGE = None  # the StageVocabulary in force, or None for the whole vocabulary

# Switches for A/B measurements; production keeps both on.
DRAFT_PENALTY = True  # penalize the draft's distributions like the target's
STAGE_ACCEPT = True  # run the accept test on the stage vocabulary when one is in force


@contextmanager
def use(penalty, window, *, history=()):
    """Requests created inside the block get this rule."""
    global _RULE, _HISTORY
    previous, _RULE = _RULE, (float(penalty), int(window))
    previous_history, _HISTORY = _HISTORY, tuple(history[-window:])
    try:
        yield
    finally:
        _RULE = previous
        _HISTORY = previous_history


def penalize_rows(logits, history, draft, penalty, window, first=0):
    """Penalize logits ``[rows, vocab]``; row i follows ``history`` plus the first ``first + i`` draft tokens.

    ``history`` is a host list of the last committed tokens (at most ``window``), ``draft``
    a device array of drafted tokens or None; both index the last axis of ``logits``.
    Nothing here reads a value back from the device.
    """
    rows = logits.shape[0]
    drafted = first + rows - 1
    tokens = mx.array(history, dtype=mx.int32)
    if draft is not None and drafted > 0:
        tokens = mx.concatenate([tokens, draft[:drafted].astype(mx.int32)])
    count = tokens.shape[0]
    if count == 0 or penalty == 1:
        return logits
    # Row i sees the sequence positions [end - window, end), end = len(history) + first + i.
    position = mx.arange(count)[None, :]
    end = (len(history) + first + mx.arange(rows))[:, None]
    visible = ((position < end) & (position >= end - window)).astype(mx.float32)
    same = (tokens[:, None] == tokens[None, :]).astype(mx.float32)
    # Occurrences of each listed token among the positions the row sees. A token the row
    # does not see has count 0 and keeps its logit, so duplicates always write one value.
    occurrences = visible @ same
    multiplier = mx.power(mx.array(penalty, dtype=mx.float32), occurrences)
    index = mx.broadcast_to(tokens[None, :], (rows, count))
    # float32 from here on: a bf16 logit near 12 moves in steps of 1/16, coarser than the penalty.
    logits = logits.astype(mx.float32)
    values = mx.take_along_axis(logits, index, axis=-1)
    scaled = mx.where(values < 0, values * multiplier, values / multiplier)
    return mx.put_along_axis(logits, index, scaled, axis=-1)


def truncate(probs, top_p=1.0, top_k=0):
    """Top-k, renormalize, then top-p over the last axis; rows stay normalized.

    The rule of the reference decoder (vLLM's top-k / top-p kernel on the device):

    - top-k keeps exactly k tokens; of the tokens tied with the k-th value, the ones with
      the lowest ids fill the remaining places;
    - top-p is measured on what top-k left, renormalized: tokens are taken from the most
      likely down until their mass reaches ``top_p``, the token that crosses it included;
      of the tokens tied with the last value taken, again the lowest ids.

    Ties are common here: the logits are bfloat16, so near the cut-off many tokens share
    a value. mlx-dspark's own ``truncate_probs`` keeps every tied token and measures the
    nucleus on the untruncated distribution.

    Everything about the cut is decided on the k largest values alone (how many tokens
    are taken, the last value taken, how many of its copies fit); the vocabulary-wide
    work is two comparisons and one running count of the tied tokens.
    """
    from mlx_dspark.sampling import _topk_values

    top_p = 1.0 if top_p is None else float(top_p)
    top_k = int(top_k or 0)
    size = probs.shape[-1]
    limited = 0 < top_k < size
    if top_p >= 1.0 and not limited:
        return probs
    # The candidates in descending order: the k largest values, or the whole row without top-k.
    top = _topk_values(probs, top_k) if limited else probs
    if top is None:
        top = mx.sort(probs, axis=-1)[..., size - top_k :]
    ordered = -mx.sort(-top, axis=-1)
    if top_p < 1.0:
        before = mx.cumsum(ordered, axis=-1) - ordered
        inside = before < top_p * ordered.sum(axis=-1, keepdims=True)
    else:
        inside = mx.ones(ordered.shape, dtype=mx.bool_)
    taken = inside.sum(axis=-1, keepdims=True)
    cutoff = mx.min(mx.where(inside, ordered, mx.inf), axis=-1, keepdims=True)  # the last value taken
    budget = taken - (ordered > cutoff).sum(axis=-1, keepdims=True)  # copies of it that fit
    mass = mx.where(inside, ordered, 0.0).sum(axis=-1, keepdims=True)
    tied = probs == cutoff
    # float32 counts are exact far beyond any vocabulary size and several times faster
    # on the device than an int32 running count.
    rank = mx.cumsum(tied.astype(mx.float32), axis=-1)
    keep = (probs > cutoff) | (tied & (rank <= budget))
    return mx.where(keep, probs, 0.0) / mx.maximum(mass, 1e-12)


def _rows_of(linear, index):
    """A linear layer keeping only these output rows (quantization is per row)."""
    if "scales" in linear:
        # A quantized weight is stored packed, 32 // bits inputs per stored word.
        inputs = linear.weight.shape[1] * 32 // linear.bits
        out = nn.QuantizedLinear(
            inputs, index.shape[0], bias=False, group_size=linear.group_size, bits=linear.bits, mode=linear.mode
        )
        out.weight, out.scales, out.biases = linear.weight[index], linear.scales[index], linear.biases[index]
    else:
        out = nn.Linear(linear.weight.shape[1], index.shape[0], bias=False)
        out.weight = linear.weight[index]
    mx.eval(out.parameters())
    return out


class StageVocabulary:
    """The tokens one stage can generate, applied to the target head and the draft head.

    ``ids`` must hold every token the stage may emit, stop tokens included: the target
    scores nothing else while the vocabulary is in force.
    """

    def __init__(self, model, drafter, ids):
        self.model, self.drafter = model, drafter
        self.ids = sorted(ids)
        self.to_token = mx.array(self.ids, dtype=mx.int32)  # stage index -> token id
        size = model.language_model.model.embed_tokens.weight.shape[0]
        self.to_index = mx.full((size,), -1, dtype=mx.int32)  # token id -> stage index
        self.to_index[self.to_token] = mx.arange(len(self.ids), dtype=mx.int32)
        self.index_of = {token: index for index, token in enumerate(self.ids)}
        if drafter is None:
            mx.eval(self.to_token, self.to_index)
            return
        markov = drafter.markov_head
        self.full = (drafter.lm_head, markov.markov_w2 if markov is not None else None)
        self.rows = tuple(None if layer is None else _rows_of(layer, self.to_token) for layer in self.full)
        mx.eval(self.to_token, self.to_index)

    def _draft(self, on):
        drafter = self.drafter
        if drafter is None:
            return
        head, markov = self.rows if on else self.full
        drafter.lm_head = head
        if markov is not None:
            drafter.markov_head.markov_w2 = markov
        # mlx-dspark's own reduced-vocabulary draft support: draft id <-> target id tables.
        drafter._draft_to_target = self.to_token if on else None
        drafter._target_to_draft = self.to_index if on else None

    def enter(self):
        global _STAGE
        self.model.set_head(allow=self.ids)
        self._draft(True)
        _STAGE = self

    def leave(self):
        global _STAGE
        self._draft(False)
        _STAGE = None

    def scored(self):
        """The target head's last output on the stage vocabulary (one request)."""
        return self.model.language_model.model.embed_tokens.scored[0]


def _history(pen, stage):
    """The request's window as indices of the space the logits are in."""
    if pen is None or pen.penalty == 1:
        return None
    return pen.history if stage is None else [stage.index_of[token] for token in pen.history]


def install():
    """Patch mlx-dspark's sampled round with the additions above. Idempotent."""
    from mlx_dspark import generate
    from mlx_dspark.model import DSparkDrafter
    from mlx_dspark import sampling
    from mlx_dspark.sampling import sample_probs

    base = generate._Penalizer
    if getattr(base, "windowed", False):
        return
    accept = generate._spec_sample_accept_arr
    stock_block = DSparkDrafter.sample_block_probs

    class WindowedPenalizer(base):
        windowed = True

        def __init__(self, presence=0.0, frequency=0.0):
            global _CURRENT
            super().__init__(presence, frequency)
            self.penalty, self.window = _RULE
            self.openai = self.active  # the loop slows down only for the OpenAI penalties
            self.history = list(_HISTORY)
            _CURRENT = self

        def add(self, tokens):
            if self.openai:
                super().add(tokens)
            if self.penalty != 1:
                self.history = (self.history + [int(t) for t in tokens])[-self.window :]

        def apply(self, v_logits_rows, draft_prefix):
            """The loop's host-side call sites: plain steps and the two-phase round (whole vocabulary)."""
            if self.openai:
                v_logits_rows = v_logits_rows - base.block_penalty(
                    self, v_logits_rows.shape[-1], draft_prefix, v_logits_rows.dtype
                )
            if self.penalty == 1:
                return v_logits_rows
            draft = mx.array([int(t) for t in draft_prefix], dtype=mx.int32) if len(draft_prefix) else None
            return penalize_rows(v_logits_rows, self.history, draft, self.penalty, self.window)

    def sample_block(self, base_logits, first_prev_token, temperature, top_p=1.0, top_k=0):
        """The draft block, sampled position by position: returns ``(tokens, q)``.

        Follows mlx-dspark's ``sample_block_probs`` (each position adds the Markov bias of
        the token before it) with two differences: the window penalty is applied to every
        position's logits, and with a stage vocabulary in force q stays on that vocabulary
        for the accept test below instead of being widened to the whole one.
        """
        pen = _CURRENT
        stage = _STAGE if self._draft_to_target is not None else None
        penalized = DRAFT_PENALTY and pen is not None and pen.penalty != 1
        on_stage = stage is not None and STAGE_ACCEPT
        if not penalized and not on_stage:
            return stock_block(self, base_logits, first_prev_token, temperature, top_p, top_k)
        history = _history(pen, stage) if penalized else None
        tokens, drafted, probs = [], [], []
        previous = mx.array([first_prev_token])
        for position in range(base_logits.shape[0]):
            logits = base_logits[position]
            if self.markov_head is not None:
                logits = logits + self.markov_head.step_bias(previous)[0]
            if penalized:
                # Position i follows the history plus the i tokens drafted so far.
                so_far = mx.concatenate(drafted) if drafted else None
                logits = penalize_rows(logits[None], history, so_far, pen.penalty, pen.window, first=position)[0]
            q = truncate(mx.softmax(logits * (1.0 / temperature), axis=-1), top_p, top_k)
            choice = sample_probs(q).reshape(1)  # an index of the draft head's own rows
            previous = self.to_target_ids(choice)
            drafted.append(choice)
            tokens.append(previous)
            probs.append(q if on_stage else self.widen_to_target(q))
        return mx.concatenate(tokens), mx.stack(probs, axis=0)

    def accept_round(v_logits, draft_arr, q_probs, *args, **kwargs):
        """The fused round's accept test, with the target penalty and the stage vocabulary."""
        pen, stage = _CURRENT, _STAGE
        if stage is None or not STAGE_ACCEPT:
            history = _history(pen, None)
            if history is not None:
                v_logits = penalize_rows(v_logits, history, draft_arr, pen.penalty, pen.window)
            return accept(v_logits, draft_arr, q_probs, *args, **kwargs)
        # Everything on the stage vocabulary: the head's own scores (the full-width logits
        # the loop holds are never evaluated), the draft as stage indices, q as sampled.
        scored, draft = stage.scored(), stage.to_index[draft_arr]
        history = _history(pen, stage)
        if history is not None:
            scored = penalize_rows(scored, history, draft, pen.penalty, pen.window)
        accepted, replacement = accept(scored, draft, q_probs, *args, **kwargs)
        return accepted, stage.to_token[replacement]

    # Every sampling site of the library reads one of these two names at call time.
    generate.truncate_probs = sampling.truncate_probs = truncate
    generate._Penalizer = WindowedPenalizer
    generate._spec_sample_accept_arr = accept_round
    DSparkDrafter.sample_block_probs = sample_block
