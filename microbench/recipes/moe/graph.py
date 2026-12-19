from unittest.mock import patch

import torch


def timed(function, samples=12, repeats=8):
    for _ in range(3):
        result = function()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        begin.record()
        for _ in range(repeats):
            result = function()
        end.record()
    graph.replay()
    torch.cuda.synchronize()
    values = []
    for _ in range(samples):
        graph.replay()
        end.synchronize()
        values.append(begin.elapsed_time(end) * 1e3 / repeats)
    return result, values


def capture(functions):
    markers = {f"moe_fixture_route_{i}": i for i in range(len(functions))}
    cuda = torch.profiler.ProfilerActivity.CUDA
    cpu = torch.profiler.ProfilerActivity.CPU
    with torch.profiler.profile(activities=[cpu, cuda]) as profiler:
        for name, fn in zip(markers, functions):
            with torch.profiler.record_function(name):
                fn()
                torch.cuda.synchronize()
    events = profiler.events()
    windows = [(e.time_range.start, e.time_range.end, markers[e.name]) for e in events if e.name in markers]
    traces = [[] for _ in functions]
    for event in sorted(events, key=lambda e: e.time_range.start):
        if event.name in markers or not str(event.device_type).endswith("CUDA"):
            continue
        for start, end, index in windows:
            if start <= event.time_range.start <= end:
                traces[index].append(
                    {
                        "name": event.name,
                        "duration_us": event.device_time_total,
                        "start_us": event.time_range.start - start,
                    }
                )
                break
    if any(not events for events in traces):
        raise RuntimeError("missing a CUDA profiling window")
    return traces


def split_graph_trace(events, seed_count):
    if not events:
        raise ValueError("empty measured CUDA Graph")
    first = events[0]["name"]
    starts = [i for i, event in enumerate(events) if event["name"] == first]
    if len(starts) != seed_count:
        raise ValueError(f"observed {len(starts)} seed starts for {seed_count} routing inputs")
    result = []
    for start, stop in zip(starts, starts[1:] + [len(events)], strict=True):
        start_time = events[start]["start_us"]
        result.append(
            [event | {"start_us": event["start_us"] - start_time} for event in events[start:stop]]
        )
    return result


def trace_graph(function, shape, seed_count):
    function()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # CUPTI traces the payload graph without external timer nodes.
    with torch.cuda.graph(graph):
        output = function()
    graph.replay()
    torch.cuda.synchronize()
    if output.shape != shape or not torch.isfinite(output).all().item():
        raise RuntimeError("invalid CUDA Graph output")
    return split_graph_trace(capture([graph.replay])[0], seed_count), graph, output


def pdl_control(call, shape, precision, samples):
    from flashinfer import fused_moe

    if precision == "mxfp4_mxfp8":
        import flashinfer as fused_moe

    name = {
        "mxfp4_mxfp8": "trtllm_fp4_block_scale_routed_moe",
        "bf16": "trtllm_bf16_moe",
        "fp8": "trtllm_fp8_per_tensor_scale_moe",
        "fp8_block": "trtllm_fp8_block_scale_moe",
        "nvfp4": "trtllm_fp4_block_scale_moe",
    }[precision]
    original = getattr(fused_moe, name)
    observations = []
    baseline = None
    for enabled in (True, False):
        interceptions = 0

        def launch(enabled=enabled, **kwargs):
            nonlocal interceptions
            interceptions += 1
            return original(**(kwargs | {"enable_pdl": enabled}))

        with patch.object(fused_moe, name, launch):
            trace, _, output = trace_graph(call, shape, 1)
            _, elapsed = timed(call, samples=samples, repeats=1)
        if not interceptions:
            raise ValueError(f"the selected MoE path did not call {name}")
        if baseline is None:
            baseline = output
        observations.append(
            {
                "enable_pdl": enabled,
                "trace": trace[0],
                "samples_us": elapsed,
                "comparable_output": torch.allclose(baseline, output, rtol=0.015, atol=0.0005),
            }
        )
    return observations
