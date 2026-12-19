"""Generate shared services from their owners before compacting operator profiles."""

from arch_sim.core.codec import digest, load


def build(production, linear, experts, worker, families):
    services = load("configs/recipes/services.json")
    services["attention_tile"].update(values=worker["tile_rates"], source=worker["sources"]["tile_rates"])
    sources = experts["fp8_block"]["sources"]
    services["expert_memory"].update(
        values={k: experts["fp8"][k] for k in ("bandwidth", "ready")},
        source=sources["resource_bf16"],
    )
    services["expert_mma"].update(values=experts["fp8"]["mma_ns"], source=sources["mma"])
    services["auxiliary"].update(values=experts["fp8"]["aux"], source=sources["auxiliary"])
    services["linear"].update(
        values={k: linear["fp8"][k] for k in ("hbm", "l2_bw")}, source=production["profile_id"]
    )
    services["packets"].update(
        values=worker["memory"], source=[worker["sources"]["resource_profile"], families["hardware"]["id"]]
    )
    services["projection"].update(
        values=families["projection"]["parameters"], source=worker["sources"]["projection"]
    )
    return {"services": services, "id": digest(services)}


def family_refs(families):
    refs = {
        "tile_rates": "attention_tile",
        "hardware.memory": "packets",
        "projection.parameters": "projection",
    }
    params = families["v41"]["v41_resources"]["parameters"]
    for group in ("rates", "graph", "projection", "aux"):
        for field in params[group]:
            refs[f"v41.v41_resources.parameters.{group}.{field}"] = "projection." + field
    return refs
