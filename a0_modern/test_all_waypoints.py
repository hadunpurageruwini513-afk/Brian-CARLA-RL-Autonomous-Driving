import json
import os
import carla

client = carla.Client("localhost", 2000)
client.set_timeout(10.0)
world = client.get_world()
carla_map = world.get_map()

route_file = "/root/autodl-tmp/carla-thesis/a0_modern/reproduction/routes/route-cycles.json"
with open(route_file, "r") as f:
    data = json.load(f)

waypoints_records = data["towns"]["Town07"]["cycle"]["waypoints"]
print(f"Total Town07 waypoints in JSON: {len(waypoints_records)}")

resolved = 0
xodr_matched = 0
loc_matched = 0
max_diff = 0.0

for r in waypoints_records:
    wp = carla_map.get_waypoint_xodr(int(r["road_id"]), int(r["lane_id"]), float(r["s"]))
    if wp is not None:
        xodr_matched += 1
    else:
        loc = carla.Location(x=float(r["x"]), y=float(r["y"]), z=float(r["z"]))
        wp = carla_map.get_waypoint(loc)
        if wp is not None:
            loc_matched += 1
            diff = loc.distance(wp.transform.location)
            if diff > max_diff:
                max_diff = diff
    if wp is not None:
        resolved += 1

print(f"Resolved: {resolved}/{len(waypoints_records)}")
print(f"Via xodr: {xodr_matched}, via location: {loc_matched}")
print(f"Max distance deviation: {max_diff:.4f} meters")
