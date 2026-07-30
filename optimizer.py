"""
optimizer.py — least-cost, carbon-aware economic dispatch.

Same PuLP formulation as the notebook, but GENERATORS and DISPATCH_CAP are passed
in (from the loaded bundle) rather than hardcoded, so the app and the notebook can
never quietly drift apart on cost/carbon/capacity assumptions.
"""
import pulp


def cheapest_mix(demand_mwh, avail, region, generators, dispatch_cap, carbon_weight=0.0):
    """Least-cost dispatch to meet one hour's demand.

    demand_mwh     : forecast demand to meet (MWh)
    avail          : {"wind": MWh, "solar": MWh} — actual/available renewable output
    region         : region key into dispatch_cap
    generators     : {name: {"cost": $/MWh, "carbon": tCO2/MWh, "dispatchable": bool}}
    dispatch_cap   : {region: {name: MW ceiling}} for dispatchable sources
    carbon_weight  : $/tCO2 shadow price; 0 = pure cost, higher = greener

    Returns (mix, total_cost, total_carbon, solve_status).
    """
    prob = pulp.LpProblem("dispatch", pulp.LpMinimize)
    g = {}
    for u, spec in generators.items():
        if not spec["dispatchable"]:
            cap = max(0.0, avail.get(u, 0.0))
        else:
            cap = dispatch_cap.get(region, {}).get(u, 0.0)
        g[u] = pulp.LpVariable(f"g_{u}", 0, cap)

    prob += pulp.lpSum(g[u] * (generators[u]["cost"] +
                                carbon_weight * generators[u]["carbon"]) for u in g)
    prob += pulp.lpSum(g.values()) >= demand_mwh, "meet_demand"
    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    mix = {u: round(g[u].value() or 0.0, 1) for u in g}
    total_cost = round(pulp.value(prob.objective) or 0.0, 0)
    total_carbon = round(sum(mix[u] * generators[u]["carbon"] for u in mix), 1)
    return mix, total_cost, total_carbon, pulp.LpStatus[prob.status]


def carbon_sweep(demand_mwh, avail, region, generators, dispatch_cap,
                  prices=(0, 25, 50, 100, 200)):
    """Run cheapest_mix across a range of carbon prices — the clean-vs-cheap tradeoff."""
    rows = []
    for cw in prices:
        mix, cost, carbon, status = cheapest_mix(demand_mwh, avail, region,
                                                   generators, dispatch_cap, cw)
        rows.append({"carbon_price": cw, "cost": cost, "carbon": carbon,
                     "status": status, "mix": mix})
    return rows
