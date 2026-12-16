"""QuantFP8 activation kernels. Durations include the first wave of each launch."""

from math import ceil

from arch_sim.hardware.registry import source_spec


def activation(profile, g, supply, used):
    m, k = g["m"], g["k"]
    sm, c = supply["sm"], supply["quant_clock"]
    elements = m * k
    token = profile["precision"] == "fp8"
    groups = m if token else m * ceil(k / 128)
    kernels = []

    def parameter(name):
        used.add(("activation", name))
        return profile["activation"][name]

    def emit(role, blocks, threads, traffic, base, extra):
        bounds = {
            "issue": (base + extra) / c,
            "l2": traffic / (profile["l2_bw"] * (sm / source_spec()["num_sms"]) * c),
            "hbm": traffic / (supply["aux_hbm"] * supply["hbm"])
            if 3 * elements + 4 * groups > supply["l2"]
            else 0.0,
        }
        kernels.append(
            {
                "role": role,
                "blocks": blocks,
                "threads": threads,
                "bytes": traffic,
                "first_wave_us": base / c,
                "lanes_us": bounds,
                "us": max(bounds.values()),
            }
        )

    if token:
        tiles = ceil(k / 1024)
        first = parameter("launch_us")
        if tiles > int(m == 1):
            first += parameter("tile_us") * (tiles - int(m == 1))
        waves = max(m / sm - 1, 0)
        tail = waves * (parameter("row_wave_us") + tiles * parameter("tile_wave_us")) if waves else 0
        emit("row", m, 256, 5 * elements + 4 * m, first, tail)
    else:
        # Only unaligned multi-group or single-group inputs reach this path.
        family = "deep" if g["family"] == "deep" else "cutlass"
        single = k <= 128

        def block(role, ctas, threads, traffic):
            if single:
                prefix = "exact" if k == 128 else "short"
                base = parameter(prefix + "_us")
                # A short row supplies both passes. At K=128 the conversion
                # gets a full CTA per row and has its own first-wave cost.
                partial = m < sm and (role == "reduce" or k < 128 or m == 1)
                wave = "convert" if k < 128 and role == "convert" else prefix
            else:
                base = parameter("padded_us") if m > 1 else 0
                partial = m == 1
                wave = role
            if partial:
                used.add(("quant", "launch_us"))
                initial = profile["input"][family]["multigroup"]["launch_us"]
                base = initial + (base - initial) * min(m / sm, 1) if single else initial
            tail = ceil(ctas / sm) - 1
            extra = tail * parameter(wave + "_wave_us") if tail else 0
            emit(role, ctas, threads, traffic, base, extra)

        fused = m == 1 and k < 128
        reduction = groups if k < 128 or m == 1 else ceil(groups / 8)
        block("reduce", reduction, 64, (3 if fused else 2) * elements + 4 * groups)
        if not fused:
            block("convert", m if k == 128 else ceil(elements / 256), 128, 3 * elements + 4 * groups)
        if not single and m > 1:
            block("transpose", ceil(m / 8), 32, 8 * groups)
    g["quant_service"] = {"groups": groups, "launches": len(kernels), "kernels": kernels}
    return sum(x["us"] for x in kernels)
