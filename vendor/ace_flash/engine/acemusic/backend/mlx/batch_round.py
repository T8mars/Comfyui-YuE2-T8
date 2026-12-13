"""Sampled speculative decoding for several requests in one batch.

mlx-dspark batches speculative rounds only for greedy decoding on attention-only models.
Flash needs sampling, the window penalty, the stage vocabulary and a hybrid model whose
linear-attention layers carry a recurrent state. This module is that round, built from
the library's batching pieces (per-row attention caches, batched forward, padded draft
context) and ``sampled_round``'s arithmetic.

One round, for the B rows still decoding:

1. Draft. One draft backbone forward over ``[B, block]``; positions are then sampled one
   after another (each adds the Markov bias of the token before it), vectorized over the
   rows, with the window penalty of each row.
2. Verify. One target forward over ``[B, 1 + drafted]``. The weights are read once for all
   rows, which is where batching gains.
3. Accept. Per row and position ``min(1, p / q)``, the first rejection redrawn from
   ``norm(max(0, p - q))``: the same test as the single-request round, so every row
   follows the target's distribution.
4. Commit. Rows accept different numbers of tokens. An attention cache gives the rejected
   tail back per row. A linear-attention layer cannot give anything back, so its state is
   left untouched by the verify forward (the hooks ``Target._capture_linear`` installs
   record the recurrence inputs instead) and is then advanced by rerunning the recurrence
   with a mask that keeps each row's accepted prefix.

A finished row leaves the batch at once; the others go on at the narrower width.
``draft_tokens=0`` is plain batched decoding with the same penalty and vocabulary.
"""

from time import perf_counter

import mlx.core as mx
from mlx_dspark.batch_engine import (
    BatchCache,
    _batched_ctx,
    _ctx_block_mask,
    _merge_row_caches,
    _RowTracker,
    batched_forward,
)
from mlx_dspark.generate import _prefill_tapped
from mlx_dspark.sampling import sample_probs
from mlx_lm.models.gated_delta import gated_delta_update

from .sampled_round import penalize_rows, truncate


def _distribution(logits, history, drafted, rule, temperature, top_k, top_p, first=0):
    """Rows of logits ``[B, rows, V]`` to probabilities, each batch row with its own window."""
    if rule is not None:
        logits = mx.stack(
            [
                penalize_rows(
                    logits[b], history[b], None if drafted is None else drafted[b], rule[0], rule[1], first=first
                )
                for b in range(logits.shape[0])
            ]
        )
    return truncate(mx.softmax(logits.astype(mx.float32) * (1.0 / temperature), axis=-1), top_p, top_k)


def draft_block(drafter, base, anchors, windows, rule, temperature, top_k, top_p):
    """Sample the draft positions of every row from base logits ``[B, drafted, V]``.

    Returns ``(tokens, choices, q)``: token ids ``[B, drafted]``, the same tokens as indices
    of the draft head's rows, and the distributions ``[B, drafted, V]`` they were drawn from.
    """
    previous = mx.array(anchors)
    tokens, choices, q = [], [], []
    for position in range(base.shape[1]):
        logits = base[:, position]
        if drafter.markov_head is not None:
            logits = logits + drafter.markov_head.step_bias(previous)
        so_far = mx.stack(choices, axis=1) if choices else None
        probabilities = _distribution(
            logits[:, None], windows, so_far, rule, temperature, top_k, top_p, first=position
        )[:, 0]
        choice = sample_probs(probabilities)  # indices of the draft head's rows
        previous = drafter.to_target_ids(choice)
        choices.append(choice)
        tokens.append(previous)
        q.append(probabilities)
    return mx.stack(tokens, axis=1), mx.stack(choices, axis=1), mx.stack(q, axis=1)


def accept(p, q, choices):
    """The accept test for every row: ``(accepted [B], next_index [B])``.

    ``p`` ``[B, 1 + drafted, V]`` are the target's distributions at the verified rows, ``q``
    and ``choices`` the draft's. ``next_index`` is the token after the accepted prefix: the
    residual draw at the first rejection, or a draw from the target's own row when every
    draft was accepted. Without drafts it is a plain draw from row 0.
    """
    size = p.shape[0]
    if choices is None:
        return mx.zeros((size,), dtype=mx.int32), sample_probs(p[:, 0])
    drafted = choices.shape[1]
    batch = mx.arange(size)
    at = choices[..., None]
    p_drafted = mx.take_along_axis(p[:, :drafted], at, axis=-1)[..., 0]
    q_drafted = mx.take_along_axis(q, at, axis=-1)[..., 0]
    passed = mx.random.uniform(shape=p_drafted.shape) < mx.minimum(1.0, p_drafted / mx.maximum(q_drafted, 1e-9))
    accepted = mx.cumprod(passed.astype(mx.int32), axis=1).sum(axis=1)
    p_next = p[batch, accepted]
    residual = mx.maximum(p_next - q[batch, mx.minimum(accepted, drafted - 1)], 0.0)
    residual = residual / mx.maximum(residual.sum(axis=-1, keepdims=True), 1e-9)
    return accepted, sample_probs(mx.where((accepted < drafted)[:, None], residual, p_next))


def _commit(target, caches, recorded, keep, width):
    """Advance every layer's cache by each row's ``keep`` tokens out of the ``width`` verified."""
    deltas, convolutions = recorded
    kept = mx.array(keep)
    mask = mx.arange(width)[None, :] < kept[:, None]
    index = 0
    for cache in caches:
        if isinstance(cache, BatchCache):
            cache.trim([width - n for n in keep])
            continue
        q, k, v, a, b, a_log, dt_bias, state, _, use_kernel, extra = deltas[index]
        _, cache[1] = gated_delta_update(q, k, v, a, b, a_log, dt_bias, state, mask, use_kernel=use_kernel, **extra)
        # The convolution keeps the inputs of the last few tokens; take each row's own.
        window = convolutions[index]
        tail = window.shape[1] - width
        positions = (kept[:, None] + mx.arange(tail))[..., None]
        cache[0] = mx.take_along_axis(
            window, mx.broadcast_to(positions, (*positions.shape[:2], window.shape[2])), axis=1
        )
        index += 1


def _select(caches, rows):
    """Keep only these batch rows in every layer's cache."""
    index = mx.array(rows)
    for position, cache in enumerate(caches):
        if isinstance(cache, BatchCache):
            caches[position] = BatchCache(cache.keys[index], cache.values[index], [cache.offsets[r] for r in rows])
        else:
            cache[0], cache[1] = cache[0][index], cache[1][index]


def batch_speculate(
    target,
    tokenizer,
    drafter,
    prompts,
    *,
    limits,
    stops,
    seed,
    temperature,
    top_k,
    top_p,
    rule=None,
    draft_tokens=4,
    stage=None,
    on_commit=None,
    inspect=None,
    prior_history=None,
):
    """Decode ``prompts`` (token id lists) together; returns ``(results, prefill_seconds)``.

    ``on_commit(row, tokens)`` is called with each row's newly committed token ids; when it
    returns True that row leaves the batch.

    ``rule`` is the window penalty ``(penalty, window)`` or None. ``stage`` is the
    ``StageVocabulary`` in force or None; the caller has entered or left it, the target's
    head and the draft's head then both score that vocabulary and everything here is
    indexed in it. ``results`` are mlx-dspark ``GenResult`` objects in prompt order.
    ``inspect(active, caches, trackers)`` is called after every commit; the checks use it to
    compare the batch's caches with a single request's.
    """
    mx.random.seed(seed)
    # Disabled stages need neither the draft taps nor updates to its context.
    if draft_tokens == 0:
        drafter = None
    # The library's batched prefill expects at least one tap. A target-only run
    # uses one valid layer and never builds or updates a draft context.
    tap = [0] if drafter is None else list(drafter.config.target_layer_ids)
    mask_token = None if drafter is None else int(drafter.config.mask_token_id)
    head = target._inner.model.embed_tokens
    drafted_count = 0 if drafter is None else min(int(draft_tokens), drafter.max_draft)
    started = perf_counter()

    # Prefill row by row with the stock single-request path, then merge the caches.
    row_caches, contexts, firsts = [], [], []
    for ids in prompts:
        cache = target.make_cache()
        context = None if drafter is None else drafter.make_ctx_cache()
        logits, _ = _prefill_tapped(target, list(ids), cache, tap, drafter=drafter, ctx_caches=context)
        firsts.append(logits[0, -1])
        row_caches.append(cache)
        contexts.append(context)
    if prior_history and rule:
        firsts = [penalize_rows(logits[None], history[-rule[1]:], None, *rule)[0]
                  for logits, history in zip(firsts, prior_history)]
    first = sample_probs(
        truncate(mx.softmax(mx.stack(firsts).astype(mx.float32) * (1.0 / temperature), axis=-1), top_p, top_k)
    )
    mx.eval(first)
    target.reset_spec()
    caches = _merge_row_caches(row_caches)
    prefill_seconds = perf_counter() - started

    count = len(prompts)
    pending = [int(token) for token in first.tolist()]
    trackers = [_RowTracker(tokenizer, [pending[r]], max_new_tokens=[limits[r]], stops=[stops]) for r in range(count)]
    cached = [len(ids) for ids in prompts]  # tokens each row's caches hold
    window = rule[1] if rule else 0
    history = [(previous + [token])[-window:] for previous, token in
               zip(prior_history or [[] for _ in prompts], pending)]
    active = list(range(count))  # batch position -> request
    if on_commit:
        for r in active:
            if on_commit(r, [pending[r]]):
                trackers[r].finished[0] = True

    def retire():
        """Drop finished requests from the batch."""
        nonlocal active
        keep = [position for position, r in enumerate(active) if not trackers[r].finished[0]]
        if len(keep) != len(active):
            if keep:
                _select(caches, keep)
            active = [active[position] for position in keep]

    def indexed(tokens):
        """A request's window in the index space of the logits."""
        return tokens if stage is None else [stage.index_of[token] for token in tokens]

    retire()
    while active:
        size = len(active)
        anchors = [pending[r] for r in active]
        windows = [indexed(history[r]) for r in active] if rule else None

        # 1. draft
        tokens = choices = q = None
        if drafted_count:
            width = drafter.draft_width(drafted_count)
            block = mx.array([[anchor] + [mask_token] * (width - 1) for anchor in anchors])
            context, lengths = _batched_ctx([contexts[r] for r in active])
            hidden = drafter.backbone(drafter.embed(block), mx.array(lengths), context, _ctx_block_mask(lengths, width))
            base = drafter.compute_logits(drafter.head_slice(hidden, drafted_count))  # [B, drafted, V]
            tokens, choices, q = draft_block(drafter, base, anchors, windows, rule, temperature, top_k, top_p)
            mx.async_eval(tokens, q)

        # 2. verify: the linear-attention states stay as they are, their inputs are recorded
        ids = mx.array(anchors)[:, None]
        if drafted_count:
            ids = mx.concatenate([ids.astype(tokens.dtype), tokens], axis=1)
        rows = 1 + drafted_count
        with target._capture_linear(None) as recorded:
            logits, fused = batched_forward(target, ids, caches, tap)
        scores = logits if stage is None else head.scored
        p = _distribution(scores, windows, choices, rule, temperature, top_k, top_p)  # [B, rows, V]

        # 3. accept
        accepted, next_index = accept(p, q, choices)
        next_token = next_index if stage is None else stage.to_token[next_index]
        mx.eval(accepted, next_token, fused, *([tokens] if drafted_count else []))
        accepted = [int(n) for n in accepted.tolist()]
        next_token = [int(token) for token in next_token.tolist()]
        drafts = tokens.tolist() if drafted_count else [[]] * size

        # 4. commit
        keep = [n + 1 for n in accepted]
        _commit(target, caches, recorded, keep, rows)
        for position, r in enumerate(active):
            n = accepted[position]
            committed = [int(token) for token in drafts[position][:n]] + [next_token[position]]
            if drafter is not None:
                drafter.update_context(
                    fused[position : position + 1, : n + 1], ctx_offset=cached[r], ctx_caches=contexts[r]
                )
            cached[r] += n + 1
            before = len(trackers[r].out_ids[0])
            trackers[r].commit(0, committed, accept_len=len(committed))
            appended = trackers[r].out_ids[0][before:]
            pending[r] = trackers[r].out_ids[0][-1]
            if window:
                history[r] = (history[r] + appended)[-window:]
            if on_commit and on_commit(r, appended):
                trackers[r].finished[0] = True  # the caller ends this row (a pause, an end marker)
        if inspect:
            inspect(active, caches, trackers)
        retire()

    seconds = perf_counter() - started
    return [tracker.results(seconds)[0] for tracker in trackers], prefill_seconds
