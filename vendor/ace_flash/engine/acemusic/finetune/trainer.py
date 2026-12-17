"""Single-song microbatches. Train one frozen-backbone objective at a time."""

from __future__ import annotations

import gc
import math
from pathlib import Path
import random
import time
import uuid

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import adapter
from .data import FIRST, LAST, STOPS, check_ids, dataset, json_write, latent, child


def language(models, device, depth):
    from ..backend.pytorch.lm_transformers import AceMusicFlashTransformersLM

    lm = AceMusicFlashTransformersLM(Path(models) / "lm", device="cpu", depth=depth)
    if (lm.first, lm.last) != (FIRST, LAST) or set(lm.stops) != set(STOPS) or lm.text_limit != STOPS[0]:
        raise ValueError("ACE tokenizer mismatch")
    lm.device = torch.device(device)
    lm.model.to(lm.device)
    return lm


def acoustic(models, device):
    from ..backend.pytorch.dit import AceMusicFlashDiT

    dit = AceMusicFlashDiT(Path(models) / "dit", "cpu", activate=lambda name: None)
    dit.device = torch.device(device)

    # Stage the text towers for conditioning, then keep only the denoiser resident.
    def activate(name):
        if name != "dit":
            dit.encoders[name][1].to(dit.device)
        else:
            dit.model.to(dit.device)

    dit.activate = activate
    return dit


@torch.no_grad()
def condition(dit, request):
    try:
        return [t.detach().cpu() for t in dit._conditions(request)[0]]
    finally:
        for _, encoder in dit.encoders.values():
            encoder.to("cpu")


def teacher(prefix, target, device):
    # At position len(prefix)-1 the next token is target[0]. Batch size 1, no padding.
    check_ids(prefix, LAST, "prefix")
    check_ids(target, LAST, "target")
    ids = torch.tensor(prefix + target, device=device, dtype=torch.long)
    return ids[:-1][None], ids[len(prefix) :]


def token_loss(lm, row, task, recompute=True):
    ids, truth = teacher(row["prefix"], row["target"], lm.device)
    hidden = lm.model.model(input_ids=ids, use_cache=False).last_hidden_state[0, -len(truth) :]
    table = lm.model.lm_head.weight
    if task == "music":
        # Mirror the sampling mask. Only supervise a stop actually present in the archive.
        stop_ids = sorted(lm.stops)
        targets = truth - lm.first
        count = lm.last - lm.first + 1
        for index, stop in enumerate(stop_ids):
            targets = torch.where(truth == stop, count + index, targets)
        if (targets < 0).any() or (truth > lm.last).any():
            raise ValueError("Invalid music target")

        def logits(x):
            return torch.cat([F.linear(x, table[lm.first : lm.last + 1]), F.linear(x, table[stop_ids])], dim=-1)
    else:
        targets = truth
        if (targets >= lm.text_limit).any():
            raise ValueError("Invalid ABC target")

        def logits(x):
            return F.linear(x, table[: lm.text_limit])

    def part(x, y):
        return F.cross_entropy(logits(x).float(), y, reduction="sum")

    # Checkpoint the high-memory logits so autograd never retains a whole song's vocabulary.
    total = hidden.new_zeros((), dtype=torch.float32)
    chunk = 128 if task == "music" else 32
    for start in range(0, len(truth), chunk):
        x, y = hidden[start : start + chunk], targets[start : start + chunk]
        total = total + (checkpoint(part, x, y, use_reentrant=False) if recompute else part(x, y))
    return total / len(truth)


def flow_pair(clean, noise, t):
    # Archives store the final ODE state directly, before decoder normalization.
    # t=1 is noise and Euler integrates toward 0. dx/dt = eps - x0.
    return (1 - t) * clean + t * noise, noise - clean


def flow_loss(dit, cached, seed, recompute=True):
    codes, clean, texts = cached
    device = dit.device
    clean = clean.to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(clean.shape, device=device, generator=gen)
    t = torch.rand((1,), generator=gen, device=device)
    x, velocity = flow_pair(clean, noise, t)
    frames = len(codes)
    padded = frames + frames % 2
    source = dit.silence.repeat(math.ceil(padded / len(dit.silence)), 1)[:padded].to(device)
    mask = (torch.arange(padded, device=device) < frames).long()
    args = (
        torch.cat((x, source[frames:])),
        source,
        mask,
        torch.cat((codes, codes[-1:].expand(padded - frames))).to(device),
        t,
        *(v.to(device) for v in texts),
    )
    value = checkpoint(dit.model, *args, use_reentrant=False) if recompute else dit.model(*args)
    return F.mse_loss(value[:frames].float(), velocity)


def optimizer(params, lr, mode, device):
    if mode not in ("auto", "adamw", "adamw8bit"):
        raise ValueError("Invalid optimizer")
    if device.type == "cuda" and mode != "adamw":
        try:
            import bitsandbytes as bnb

            if bnb.cextension.lib.compiled_with_cuda:
                return bnb.optim.AdamW8bit(params, lr=lr)
        except (ImportError, AttributeError, RuntimeError, OSError):
            if mode == "adamw8bit":
                raise
    if mode == "adamw8bit":
        raise ValueError("AdamW8bit requires a CUDA-enabled bitsandbytes installation")
    return torch.optim.AdamW(params, lr=lr)


def train(
    home,
    models,
    dataset_id,
    *,
    steps=10,
    rank=8,
    layers=1,
    save_every=0,
    patience=0,
    min_delta=0.0,
    lr=0.0003,
    accumulation=1,
    seed=42,
    device="cpu",
    optim="auto",
    recompute=True,
    progress=lambda event: None,
):
    device = torch.device(device)
    if (
        device.type not in ("cpu", "cuda")
        or not 1 <= steps <= 10000
        or not 1 <= accumulation <= 64
        or not 1e-7 <= lr <= 0.01
        or type(rank) is not int
        or rank not in adapter.RANKS
        or type(layers) is not int
        or layers not in adapter.LAYER_COUNTS
        or type(save_every) is not int
        or not 0 <= save_every <= 10000
        or type(patience) is not int
        or not 0 <= patience <= 10000
        or type(min_delta) not in (int, float)
        or not 0 <= min_delta <= 100
    ):
        raise ValueError("Invalid training device or hyperparameters")
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    )
    try:
        with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices=devices):
            if devices:
                with torch.cuda.device(device):
                    if not torch.cuda.is_bf16_supported():
                        raise ValueError("BF16 CUDA support required. Choose CPU on older devices.")
                torch.cuda.reset_peak_memory_stats(device)
            return _fit(
                Path(home),
                Path(models),
                dataset_id,
                steps,
                rank,
                lr,
                accumulation,
                seed,
                device,
                optim,
                recompute,
                progress,
                layers,
                save_every,
                patience,
                min_delta,
            )
    finally:
        gc.collect()
        if devices:
            torch.cuda.empty_cache()


def _fit(
    home,
    models,
    dataset_id,
    steps,
    rank,
    lr,
    accumulation,
    seed,
    device,
    optim,
    recompute,
    progress,
    layers,
    save_every,
    patience,
    min_delta,
):
    folder, data = dataset(home, dataset_id)
    task, depth = data["task"], data["depth"]
    rows = [r for r in data["rows"] if r["split"] == "train"]
    valid = [r for r in data["rows"] if r["split"] == "validation"]
    if not rows or {r["group"] for r in rows} & {r["group"] for r in valid}:
        raise ValueError("Invalid train/validation split")
    if patience and not valid:
        raise ValueError("Early stopping needs a validation song. Add another song or set patience to 0.")
    interval = save_every or (math.ceil(steps / 4) if valid else steps)
    progress(dict(stage="loading", task=task))
    base = adapter.base_hash(models, task)
    if task == "dit":
        backend = acoustic(models, device)
        cache = {}
        for i, row in enumerate(rows + valid):
            progress(dict(stage="conditions", completed=i, total=len(rows) + len(valid)))
            cache[row["id"]] = (
                torch.tensor(row["codes"]),
                torch.from_numpy(latent(folder, row)),
                condition(backend, row["condition"]),
            )
        backend.model.to(device)

        def loss(row, noise_seed, grad):
            return flow_loss(backend, cache[row["id"]], noise_seed, grad and recompute)
    else:
        backend = language(models, device, depth)

        def loss(row, noise_seed, grad):
            return token_loss(backend, row, task, grad and recompute)

    factors = adapter.attach(backend.model, task, rank, seed, layers)
    params = list(factors.values())
    if {id(p) for p in backend.model.parameters() if p.requires_grad} != {id(p) for p in params}:
        raise RuntimeError("Unexpected trainable base parameter")
    frozen = [(p, p._version) for p in backend.model.parameters() if not p.requires_grad]
    opt = optimizer(params, lr, optim, device)

    # The same probe, timesteps and noise are replayed across candidate checkpoints.
    # Keep their random streams independent of the optimization samples.
    trials = 4 if task == "dit" else 1

    @torch.no_grad()
    def evaluate(step):
        results = {}
        for name, songs in (("probe", rows[:1]), ("validation", valid)):
            if songs:
                values = []
                for i, song in enumerate(songs):
                    trials_loss = []
                    for t in range(trials):
                        progress(
                            dict(
                                stage=name, completed=i * trials + t, total=len(songs) * trials, step=step, steps=steps
                            )
                        )
                        value = loss(song, seed + 2**36 + i * trials + t, False).item()
                        if not math.isfinite(value):
                            raise ValueError("Non-finite evaluation loss")
                        trials_loss.append(value)
                    values.append(sum(trials_loss) / trials)
                results[name] = sum(values) / len(values)
                if name == "validation":
                    results["per_song"] = values
        return results

    before = evaluate(0)
    run_id = uuid.uuid4().hex
    checkpoints = []
    stale = 0
    best_value = threshold = before.get("validation", math.inf)
    best = None

    def persist(step, measures, *, baseline=False):
        info = dict(
            task=task,
            depth=depth,
            rank=rank,
            layers=layers,
            base=base,
            dataset=dataset_id,
            selected_step=step,
            seed=seed,
            steps=steps,
            lr=lr,
            accumulation=accumulation,
            optimizer=type(opt).__name__,
            recompute=recompute,
            run_id=run_id,
        )
        weights = factors
        if baseline:
            # A zero B matrix gives an exact, loadable reference with no model change.
            weights = {k: torch.zeros_like(p) if k.endswith(".b") else p for k, p in factors.items()}
        identifier = adapter.save(home, weights, info)
        loaded, tensors = adapter.read(home, identifier)
        if any(not torch.equal(tensors[k], p.detach().cpu()) for k, p in weights.items()):
            raise RuntimeError("Adapter readback mismatch")
        item = dict(
            **loaded,
            adapter=identifier,
            before=before,
            after=measures,
            completed_steps=step,
            validation_improved=measures["validation"] < before["validation"] if valid else None,
            selection="checkpoint",
            frozen=True,
        )
        json_write(child(home / "adapters", identifier, ".json"), item)
        return item

    rng = random.Random(seed)
    order = []
    trace = []
    for step in range(steps):
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for micro in range(accumulation):
            progress(dict(stage="training", step=step, steps=steps, micro=micro))
            if not order:
                order = rows.copy()
                rng.shuffle(order)
            loss_value = loss(order.pop(), seed + step * accumulation + micro, True) / accumulation
            if not torch.isfinite(loss_value):
                raise ValueError("Non-finite training loss")
            loss_value.backward()
            total += loss_value.item()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        event = dict(
            step=step + 1,
            steps=steps,
            loss=total,
            grad_norm=float(norm),
            seconds=round(time.perf_counter() - start, 4),
        )
        trace.append(event)
        progress(dict(stage="step", **event))
        if step + 1 == steps or (step + 1) % interval == 0:
            with adapter.deployment_weights(backend.model, task, factors):
                measurements = evaluate(step + 1)
            if any(p._version != version for p, version in frozen):
                raise RuntimeError("A frozen base parameter changed")
            if not any(p.count_nonzero().item() for name, p in factors.items() if name.endswith(".b")):
                raise RuntimeError("No adapter update")
            candidate = persist(step + 1, measurements)
            checks = dict(step=step + 1, adapter=candidate["adapter"], sha256=candidate["sha256"], **measurements)
            checkpoints.append(checks)
            score = measurements.get("validation", math.inf)
            if not valid or score < best_value:
                best, best_value = candidate, score
            if valid:
                if score < threshold - min_delta:
                    threshold, stale = score, 0
                else:
                    stale += 1
            progress(dict(stage="checkpoint", steps=steps, stale=stale, **checks))
            if patience and stale >= patience:
                break
    if best is None:
        best = persist(0, before, baseline=True)
    after = best["after"]
    report = dict(
        best,
        selection=("baseline" if not best["selected_step"] else "validation") if valid else "last",
        validation_wins=sum(x < y for x, y in zip(after.get("per_song", []), before.get("per_song", []))),
        validation_songs=len(valid),
        trials=trials,
        checkpoints=checkpoints,
        device=str(device),
        peak_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else 0,
        save_every=interval,
        patience=patience,
        min_delta=min_delta,
        stopped_early=len(trace) < steps,
        completed_steps=len(trace),
        trace=trace,
    )
    json_write(child(home / "adapters", best["adapter"], ".json"), report)
    return report
