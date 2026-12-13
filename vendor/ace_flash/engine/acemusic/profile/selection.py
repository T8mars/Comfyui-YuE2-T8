"""Discover runnable profile recipes and validate choices before starting any workers."""

from .device import Unavailable, configuration, detect, routes
from .runner import LEVELS, SUITE, load_suite


def catalog(args):
    device = detect(args)
    preferred = routes(args, device)[0]
    candidates = [preferred]
    if not args.commands:
        native = "mlx" if device["unified_memory"] else "pytorch"
        candidates = list(dict.fromkeys([preferred, native, "cpp"]))
    choices = []
    # Why a backend has no row, so a client with no device to select can say what is missing
    # instead of only that nothing matched.
    unavailable = {}
    for backend in candidates:
        bits = []
        lm = None
        reason = None
        for precision in [None] if backend == "configured" else [4, 8, 16]:
            try:
                config, _, _ = configuration(args, device, backend, precision)
                bits.append(precision)
                lm = config.lm_backend
            except Unavailable as error:
                # The last width tried is 16 bits, the released checkpoint every other width
                # is made from: with no weights at all, "no INT4 checkpoint" would send the
                # user looking for a quantized model before they have any.
                reason = str(error)
                continue
        if not bits:
            unavailable[backend] = reason or "No installed precision can start"
            continue
        gpu = device["gpu"]
        adapters = gpu.get("adapters") if backend == "pytorch" else None
        for adapter in adapters or [{"name": gpu.get("name") or device["arch"], "selector": None}]:
            choices.append(
                dict(
                    id=f"{backend}-{len(choices)}",
                    backend=backend,
                    # llama.cpp can sample the tokens for the PyTorch audio models.
                    lm=lm,
                    name=adapter["name"],
                    total_mib=adapter.get("total_mib", gpu.get("total_mib")),
                    unified_memory=device["unified_memory"],
                    selector=adapter["selector"],
                    runtime=gpu.get("runtime"),
                    bits=bits,
                    concurrency=list(LEVELS) if backend != "cpp" and backend != "pytorch" else [1],
                )
            )
    suite = load_suite(SUITE.with_name("suite-v2.json"))
    samples = [dict(id=s["id"], caption=s["caption"], language=s["language"], kind=s["kind"]) for s in suite["samples"]]
    # Which environment the routes above were checked in. A machine whose workers are
    # installed in another interpreter, or not at all, otherwise only reports that no
    # device matched, which is the one thing the caller cannot act on.
    audio = device.get("audio_environment") or {}
    options = dict(
        models=str(args.models),
        ram_mib=device.get("ram_mib"),
        devices=choices,
        unavailable=unavailable,
        python=str(args.audio_python),
        packages=audio.get("packages") or {},
        revision=device.get("revision"),
        samples=samples,
        defaults=[s["id"] for s in load_suite()["samples"]],
    )
    if audio.get("probe_error"):
        options["probe_error"] = audio["probe_error"]
    return options


def validate(selection, options):
    if not isinstance(selection, dict):
        raise ValueError("Expected profile selection")
    device = next((d for d in options["devices"] if d["id"] == selection.get("device")), None)
    if not device:
        raise ValueError("Select an available device")
    result = dict(
        backend=device["backend"],
        # The language-model runtime the route pairs with its audio models.
        lm=device.get("lm"),
        selector=device["selector"],
        runtime=device["runtime"],
        device=device["name"],
    )
    for field, allowed in (
        ("samples", [s["id"] for s in options["samples"]]),
        ("bits", device["bits"]),
        ("modes", ["stream", "whole"]),
        ("concurrency", device["concurrency"]),
    ):
        values = selection.get(field)
        if (
            not isinstance(values, list)
            or not values
            or any(not any(type(v) is type(a) and v == a for a in allowed) for v in values)
        ):
            raise ValueError(f"Invalid profile selection: {field}")
        result[field] = [v for v in allowed if v in values]
    return result
