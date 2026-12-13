"""One DSpark round: propose a block, verify it once, keep the part the target agrees with.

The round is the reason the draft model exists, and it is exact: greedy rounds commit exactly
the tokens one-at-a-time decoding would, and sampled rounds commit tokens drawn from the
target's own truncated distribution. The accept test below is standard speculative sampling, so
a wider block changes how many tokens a round costs, never what it produces.

Layout of a round. ``anchor`` is the token the previous round drew but has not run through the
target yet, so the cache holds everything before it:

    cache ......... | anchor  d0  d1  d2 ... d(k-1)
    verify rows       0      1   2   3       k

Row ``i`` of the verification forward holds the token at row ``i``, so the target's row ``0``
predicts ``d0`` and row ``k`` predicts the token after the last draft (the bonus token). A round
commits the accepted drafts plus that bonus token; the anchor and the accepted drafts stay in the
cache, and the bonus token becomes the next round's anchor.
"""

import torch

from .dspark import DSparkDrafter  # noqa: F401  (re-exported for callers that build rounds)


def tap_buffer(order):
    """The dict to hand ``runner.prefill``/``extend``: the target fills the keys it is given."""
    return {visit: None for visit in order}


def tap_features(taps, order):
    """``{layer: [1, rows, width]}`` -> ``[rows, len(order) * width]``, concatenated in order."""
    try:
        return torch.cat([taps[visit] for visit in order], dim=-1)[0]
    except KeyError as missing:
        raise KeyError(f"the target did not report a tap at layer {missing}; the drafter reads {list(order)}") from None


def _commit(runner, drafter, accepted, anchor, tokens, taps):
    """Keep the anchor and the accepted drafts, and tell the drafter about them."""
    runner.commit(accepted + 1, [anchor] + tokens)
    drafter.append(tap_features(taps, drafter.taps)[: accepted + 1])


@torch.inference_mode()
def greedy_round(runner, drafter, anchor, *, count=None, taps=None):
    """Propose, verify and accept a block under greedy decoding.

    Returns ``(committed, accepted, drafted)``: the token ids this round adds, how many drafts
    were accepted, and how many were proposed. A fully accepted block commits one token more
    than it drafted — the bonus token of the verification pass.
    """
    taps = tap_buffer(drafter.taps) if taps is None else taps
    tokens, rows, _ = drafter.draft(anchor, lambda row: (row.argmax(dim=-1), None), count)
    best = runner.verify([anchor] + tokens, taps).argmax(dim=-1).tolist()
    accepted = 0
    for index, row in enumerate(rows):
        # Row ``i`` holds draft ``i`` and scores draft ``i + 1``.
        if row != best[index]:
            break
        accepted += 1
    committed = tokens[:accepted] + [int(drafter.token_of(best[accepted]))]
    _commit(runner, drafter, accepted, anchor, tokens, taps)
    return committed, accepted, len(tokens)


@torch.inference_mode()
def sampled_round(runner, drafter, anchor, *, probs, sample, count=None, taps=None):
    """Propose, verify and accept a block under the stage's sampling recipe.

    ``probs(logits)`` maps ``[rows, vocabulary]`` to the truncated probabilities the recipe
    defines, and ``sample(probs_row)`` draws one row index from them. Both the draft and the
    verifier use ``probs``: the draft's ``q`` and the target's ``p`` must be distributions over
    the same kept rows for the accept test to hold.
    """
    taps = tap_buffer(drafter.taps) if taps is None else taps

    def choose(row):
        probabilities = probs(row[None])[0]
        return sample(probabilities), probabilities

    tokens, rows, choices = drafter.draft(anchor, choose, count)
    q = torch.stack(choices)
    target = probs(runner.verify([anchor] + tokens, taps))
    picked = torch.tensor(rows, dtype=torch.int64, device=target.device)
    positions = torch.arange(len(tokens), device=target.device)
    p_taken = target[positions, picked]
    q_taken = q[positions, picked]
    passed = torch.rand(len(tokens), device=target.device) < torch.minimum(
        torch.ones_like(p_taken), p_taken / q_taken.clamp_min(1e-9)
    )
    accepted = int(passed.long().cumprod(dim=0).sum())
    if accepted < len(tokens):
        # The standard residual: redraw from what the target wanted and the draft did not.
        residual = (target[accepted] - q[accepted]).clamp_min(0)
        next_token = int(drafter.token_of(sample(residual / residual.sum().clamp_min(1e-9))))
    else:
        next_token = int(drafter.token_of(sample(target[accepted])))
    committed = tokens[:accepted] + [next_token]
    _commit(runner, drafter, accepted, anchor, tokens, taps)
    return committed, accepted, len(tokens)
