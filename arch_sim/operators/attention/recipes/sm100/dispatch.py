"""SM100 FlashInfer decode choices for the published TP1 capture protocol."""

from math import ceil

from arch_sim.core.errors import MissingEvidence, Unsupported
from arch_sim.hardware.registry import architecture
from arch_sim.operators.attention.selection import decision, launch, placement

from . import worker_geometry as geo


def dense(device, bank, b):
    src = bank["dispatch"].get(str(b))
    if not src:
        raise Unsupported("missing matched CTA geometry")
    sms = device["num_sms"]
    # The runner sizes the grid from the capture bound, not the live KV length.
    splits = min(ceil(8192 / (2 * 256)), max(1, sms // (8 * b)))
    reason = "capture length and target CTA budget"
    fallback = None
    assumptions = []
    modes = ("persistent",) if splits == 1 else ("global_split",)
    if splits > 1:
        # cuOccupancyMaxActiveClusters also depends on the physical topology.
        # Retain observed one-wave CGA layouts only. The backend alternative
        # uses global reduction at the same split count.
        if (b, splits) in ((1, 16), (4, 5)):
            reason = "global reduction observed for this grid on B200"
        elif splits > architecture(device["resource_arch"]).cluster_limit:
            fallback = "cluster exceeds portable width"
        elif (b, splits) not in ((4, 2), (4, 4), (8, 2)):
            fallback = "one-wave cluster residency unconfirmed"
        else:
            modes = ("cluster", "global_split")
            assumptions.append("one-wave cluster residency as on B200")
    cards = {c["mode"]: c for c in bank["dispatch"].values()}
    for mode in modes:
        card = cards.get(mode)
        if not card or mode not in bank["shell_us"]:
            if mode == "cluster":
                fallback = "cluster service unavailable"
                continue
            raise MissingEvidence("missing GQA dispatch service: " + mode)
        group = splits if mode == "cluster" else 1
        grid = [splits, 8, b]
        try:
            resources = placement(
                device, mode, card["block"][0], card["registers"], card["shared_memory"], width=group
            )
            launch(resources, grid)
            if mode == "cluster" and resources["waves"] > 1:
                raise Unsupported("cluster requires multiple waves")
        except Unsupported as exc:
            if mode != "cluster":
                raise
            fallback = str(exc)
            continue
        result = decision(
            src["mode"],
            mode,
            reason=reason,
            checks="compiled CTA, portable cluster",
            assumptions=assumptions if mode == "cluster" else (),
            fallback=fallback,
            source_grid=src["grid"],
            splits=splits,
            **resources,
        )
        return dict(card, grid=grid, cluster_size=group), result
    raise MissingEvidence("no GQA service")


def absorbed(device, bank, b, length, width):
    sms = device["num_sms"]
    cards = bank["dispatch"]
    src = cards.get(str(b)) or cards.get("4")
    if not src:
        raise MissingEvidence("missing source MLA launch card")
    # SwapsMmaAb: eight query groups per request and <=1024 KV per split.
    groups = b * 8
    internal = groups <= sms and ceil(8192 / min(32, max(1, sms // groups))) <= 1024
    key = ("1" if b == 1 else "2") if internal else "4"
    if key not in cards:
        raise MissingEvidence("missing MLA launch card")
    card = dict(cards[key])
    mode = card["mode"]
    if mode not in bank["main"]:
        raise MissingEvidence("missing MLA main service")
    if width == 1:
        card["main_kernel"] = card["main_kernel"].replace("QkvBfloat16", "QkvE4m3")
        if card["reducer_kernel"]:
            card["reducer_kernel"] = card["reducer_kernel"].replace("512, false,", "512, true,")
    if sms < b * card["partners"] * (1 if not internal else 8 * card["v_parts"]):
        raise Unsupported("infeasible MLA CTA group")
    if not internal and sms // (2 * b) == 1:
        # The same 2-CTA tile now finishes locally. Keep the main tile
        # services and remove all partial-result traffic and reduction.
        mode = "persistent_2cta"
        card.update(
            mode=mode,
            reducer_block=None,
            reducer_kernel=None,
            main_kernel=card["main_kernel"]
            .replace("MultiCtasKvGmemSep", "")
            .replace("Static", "Persistent"),
        )
    qty = geo.work(b, length, card, sms, width)
    # B200 launch attributes replayed with both KV formats. No latency fit.
    shared = (
        (178448 if width == 2 else 174352)
        if internal
        else (224040 if width == 2 else 207656) + 96 * (mode == "persistent_2cta")
    )
    resources = placement(
        device, mode, card["main_block"][0], 128 if internal else 168, shared, width=card["partners"]
    )
    launch(resources, qty["grid"])
    reducer = None
    if qty["reducer_grid"]:
        reducer = placement(device, "mla reduction", 512, 60, 0, tmem=0)
        launch(reducer, qty["reducer_grid"])
    result = decision(
        src["mode"],
        mode,
        reason="target KV split budget and query grouping",
        checks="main and reduction CTA" if reducer else "main CTA",
        splits=qty["reserved_splits"],
        reducer=reducer,
        workspace_bytes=qty["partial_workspace_reserved_bytes"] or 0,
        fallback="shared 2-CTA main service without reducer" if mode == "persistent_2cta" else None,
        **resources,
    )
    return card, qty, result
