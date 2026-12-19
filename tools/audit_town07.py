"""Audit the archived evaluation matrix without CARLA or PyTorch."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "G1 PPO": "g1_ppo_seed0_432747",
    "G2 BC-PPO": "g2_bc_to_ppo_seed0_432747_v1",
    "A-v1": "a_adaptive_kl_seed0_432747_v1",
    "A-v2": "a_adaptive_kl_seed0_v2",
    "G2+B": "branch_b_g2",
    "G2+mix": "branch_b_g2_no_clamp",
    "G2+flag": "branch_b_g2_clamp_only",
    "A-v2+B": "branch_ab_joint",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit():
    route = ROOT / "a0_modern/reproduction/routes/route-cycles.json"
    sha = hashlib.sha256(route.read_bytes()).hexdigest()
    cycle = json.loads(route.read_bytes())["towns"]["Town07"]["cycle"]
    target = len(cycle["waypoints"]) * 3 - 2
    require(target == 3448, "unexpected route target")
    plan = json.loads((route.parents[1] / "manual_balance_from_ep180_v1.json").read_bytes())
    require(plan["route_sha256"] == sha, "curriculum mismatch")
    results = {}
    for name, folder in GROUPS.items():
        obj = json.loads((ROOT / "runs" / ("eval_" + folder) / "eval_results.json").read_bytes())
        rows = obj["episodes"]
        require(obj["town"] == "Town07" and obj["route_sha256"] == sha, name + ": route")
        require(len(rows) == obj["episodes_count"] == 10, name + ": count")
        require(sorted(x["seed"] for x in rows) == list(range(1000, 1010)), name + ": seeds")
        for row in rows:
            require(0 < row["steps"] <= 7500, name + ": step count")
            require(math.isclose(row["route_completion"], min(1, row["waypoint_reached"]/target)), name + ": WP")
        for key, field in [("reward", "reward"), ("completion", "route_completion"),
                           ("center_lane_deviation", "center_lane_deviation"), ("waypoint", "waypoint_reached")]:
            require(math.isclose(mean(x[field] for x in rows), obj[key + "_mean"], rel_tol=1e-6), name + ": " + key)
        reasons = Counter(x["termination_reason"] for x in rows)
        require(reasons == obj["termination_distribution"], name + ": reasons")
        require(obj["success_rate"] == reasons["route_complete"]/10, name + ": successes")
        if "clamp_triggers_mean" in obj:
            require(mean(x["clamp_triggers"] for x in rows) == obj["clamp_triggers_mean"], name + ": clamp")
        results[name] = obj
    for a, b in [("G2 BC-PPO", "G2+B"), ("G2+B", "G2+mix"), ("G2+B", "G2+flag"), ("A-v2", "A-v2+B")]:
        require(results[a]["checkpoint_sha256"] == results[b]["checkpoint_sha256"], a + " vs " + b)
    return results


if __name__ == "__main__":
    print("group      ckpt       WP      RC     dev    return     Hz   end reasons")
    for label, d in audit().items():
        hz = mean(row["control_frequency_hz"] for row in d["episodes"])
        print(f"{label:10} {d['checkpoint_sha256'][:8]} {d['waypoint_mean']:5.1f} "
              f"{d['completion_mean']:7.2%} {d['center_lane_deviation_mean']:7.4f} "
              f"{d['reward_mean']:8.2f} {hz:6.2f}  {d['termination_distribution']}")
    print("OK: 8 groups / 80 recorded episodes. Metadata and arithmetic only.")
