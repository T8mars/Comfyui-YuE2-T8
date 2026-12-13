"""Fixed-address caches of one sequence: KV for the full layers, conv and recurrence for GDN.

A HIP graph replay is only valid if every tensor the captured kernels read or write stays at
the address it had at capture time. These caches therefore own their storage for the life of
the runner: a stage resets them with ``zero_()`` / ``fill_()`` in place, never by allocating
new tensors, and the decode loop advances ``ctx`` with an in-place add so the Triton attention
kernel reads the live sequence length from device memory instead of a captured constant.

The recurrent state is float32 because the released `models/lm/config.json` says
``mamba_ssm_dtype: float32``; vLLM uses the same width for this checkpoint. A bf16 recurrence
drifts over the thousands of music tokens a stage generates. The convolution state and the KV
cache stay in the weights' bfloat16, as Transformers' cache does.
"""

import torch

# The KV cache of the last stage is the longest: 24 576 tokens at 25 tokens a second.
DEFAULT_CONTEXT = 24576


class GDNStateCache:
    """Per-visit convolution and recurrent state of the gated delta rule layers.

    The convolution state holds ``kernel - 1`` columns: that is what ``causal_conv1d_update``
    expects, and concatenating one new token to it gives exactly one kernel-wide window.
    Transformers' own cache keeps ``kernel`` columns and trims the extra output; the extra
    column is not needed and its kernel would reject it.
    """

    def __init__(self, slots, conv_dim, conv_kernel, num_v_heads, head_k_dim, head_v_dim, dtype, device):
        self.conv = torch.zeros(slots, 1, conv_dim, conv_kernel - 1, dtype=dtype, device=device)
        self.rec = torch.zeros(slots, 1, num_v_heads, head_k_dim, head_v_dim, dtype=torch.float32, device=device)
        self.state_len = conv_kernel - 1

    def conv_state(self, slot):
        return self.conv[slot]

    def rec_state(self, slot):
        return self.rec[slot]

    def reset(self):
        self.conv.zero_()
        self.rec.zero_()

    def snapshot(self):
        """A copy to restore after a graph-capture dry run has advanced the state."""
        return self.conv.clone(), self.rec.clone()

    def restore(self, saved):
        conv, rec = saved
        self.conv.copy_(conv)
        self.rec.copy_(rec)


class StaticKVCache:
    """One contiguous K/V pair per full-attention visit, plus the live sequence length."""

    def __init__(self, slots, max_seq, kv_heads, head_dim, dtype, device):
        self.k = torch.zeros(slots, max_seq, kv_heads, head_dim, dtype=dtype, device=device)
        self.v = torch.zeros(slots, max_seq, kv_heads, head_dim, dtype=dtype, device=device)
        # int32 for the Triton kernel's ``tl.load``; the graph advances it with ``add_``.
        self.ctx = torch.zeros(1, dtype=torch.int32, device=device)
        self._slot = torch.zeros(1, dtype=torch.int64, device=device)
        self.slots = slots
        self.max_seq = max_seq
        self.kv_heads = kv_heads
        self.head_dim = head_dim

    def k_layer(self, slot):
        return self.k[slot]

    def v_layer(self, slot):
        return self.v[slot]

    def reset(self):
        self.ctx.zero_()

    def begin_prefill(self, length):
        """Prefill writes rows ``0..length`` of every layer and sets the shared length."""
        if length > self.max_seq:
            raise ValueError(f"the prefix is {length} tokens, the KV cache holds {self.max_seq}")
        self.ctx.fill_(length)

    def begin_decode(self, count=1):
        """The write position of this step, then advance the length the attention reads.

        No host synchronisation: the caller knows the sequence length too and checks it
        against ``max_seq`` outside the captured region, so this stays replay-safe. ``count``
        is more than one for a speculative verification block, which writes that many rows.
        """
        self._slot.copy_(self.ctx)
        self.ctx.add_(count)
        return self._slot

    def write_prefill(self, slot, keys, values):
        """``keys`` / ``values`` are ``[1, length, kv_heads, head_dim]`` from position 0."""
        length = keys.shape[1]
        self.k[slot, :length] = keys[0]
        self.v[slot, :length] = values[0]

    def write_decode(self, slot, index, keys, values):
        """``index`` is the device-side write position; no host synchronisation.

        ``keys`` / ``values`` are ``[count, kv_heads, head_dim]``: one row for a normal step,
        several for a verification block, written to ``index, index + 1, ...``.
        """
        count = keys.shape[0]
        if count == 1:
            self.k[slot].index_copy_(0, index, keys)
            self.v[slot].index_copy_(0, index, values)
            return
        rows = index + torch.arange(count, device=index.device)
        self.k[slot].index_copy_(0, rows, keys)
        self.v[slot].index_copy_(0, rows, values)
