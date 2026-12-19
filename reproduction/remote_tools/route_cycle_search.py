#!/usr/bin/env python3
"""Find a continuous directed cycle that extends each repository route.

This diagnostic intentionally uses the repository's original route prefix and
only searches CARLA ``Waypoint.next`` successors after that prefix.  A cycle is
accepted only when it returns to the same road/lane near the starting point
with a matching forward direction; an opposite-lane geometric return is not a
valid result.
"""

import argparse
import collections
import json
import math
import time

import carla


ROUTE_CONFIG = {
    "Town02": {"spawn_index": 1, "source_steps": 780, "switch_step": 650},
    "Town07": {"spawn_index": 38, "source_steps": 750, "switch_step": 650},
}


def distance(a, b):
    dx = a.x - b.x
    dy = a.y - b.y
    dz = a.z - b.z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def unit_dot(a, b):
    an = math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z)
    bn = math.sqrt(b.x * b.x + b.y * b.y + b.z * b.z)
    if an == 0.0 or bn == 0.0:
        return -1.0
    return (a.x * b.x + a.y * b.y + a.z * b.z) / (an * bn)


def state_key(waypoint):
    # CARLA waypoint ids are stable for points sampled at the same location.
    return int(waypoint.id)


def waypoint_record(waypoint):
    location = waypoint.transform.location
    rotation = waypoint.transform.rotation
    return {
        "id": int(waypoint.id),
        "road_id": int(waypoint.road_id),
        "section_id": int(waypoint.section_id),
        "lane_id": int(waypoint.lane_id),
        "s": float(waypoint.s),
        "x": float(location.x),
        "y": float(location.y),
        "z": float(location.z),
        "yaw": float(rotation.yaw),
    }


def build_source_route(world_map, town):
    config = ROUTE_CONFIG[town]
    spawn = world_map.get_spawn_points()[config["spawn_index"]]
    current = world_map.get_waypoint(
        spawn.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    route = [current]

    for step in range(config["source_steps"]):
        successors = current.next(1.0)
        if not successors:
            raise RuntimeError("source route has no successor at step {}".format(step))
        if town == "Town07":
            current = successors[0] if step < config["switch_step"] else successors[-1]
        else:
            current = successors[-1] if step < config["switch_step"] else successors[0]
        route.append(current)
    return route


def reconstruct_path(parent, waypoint_by_key, end_key):
    keys = []
    key = end_key
    while key is not None:
        keys.append(key)
        key = parent[key]
    keys.reverse()
    return [waypoint_by_key[key] for key in keys]


def search_continuation(source_route, resolution, max_nodes, close_distance, min_dot):
    start = source_route[0]
    source_end = source_route[-1]
    start_forward = start.transform.get_forward_vector()
    queue = collections.deque([source_end])
    start_key = state_key(source_end)
    parent = {start_key: None}
    waypoint_by_key = {start_key: source_end}
    depth = {start_key: 0}
    expanded = 0
    best = None
    found_key = None

    while queue and expanded < max_nodes:
        current = queue.popleft()
        current_key = state_key(current)
        current_depth = depth[current_key]
        expanded += 1

        if current_depth > 0:
            d = distance(current.transform.location, start.transform.location)
            dot = unit_dot(current.transform.get_forward_vector(), start_forward)
            same_lane = (
                current.road_id == start.road_id and current.lane_id == start.lane_id
            )
            candidate = {
                "distance_m": d,
                "forward_dot": dot,
                "same_road_lane": bool(same_lane),
                "continuation_steps": current_depth,
                "waypoint": waypoint_record(current),
            }
            if best is None or (
                (not best["same_road_lane"] and same_lane)
                or (best["same_road_lane"] == same_lane and d < best["distance_m"])
            ):
                best = candidate
            if same_lane and d <= close_distance and dot >= min_dot:
                found_key = current_key
                break

        for successor in current.next(resolution):
            key = state_key(successor)
            if key in parent:
                continue
            parent[key] = current_key
            waypoint_by_key[key] = successor
            depth[key] = current_depth + 1
            queue.append(successor)

    path = None
    if found_key is not None:
        path = reconstruct_path(parent, waypoint_by_key, found_key)
    return {
        "found": found_key is not None,
        "expanded_nodes": expanded,
        "visited_nodes": len(parent),
        "queue_remaining": len(queue),
        "best_candidate": best,
        "continuation": path,
    }


def route_length(waypoints):
    total = 0.0
    for left, right in zip(waypoints, waypoints[1:]):
        total += distance(left.transform.location, right.transform.location)
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--towns", nargs="+", default=["Town07", "Town02"])
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--max-nodes", type=int, default=100000)
    parser.add_argument("--close-distance", type=float, default=1.5)
    parser.add_argument("--min-forward-dot", type=float, default=0.95)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    results = {
        "client_version": client.get_client_version(),
        "server_version": client.get_server_version(),
        "parameters": {
            "resolution_m": args.resolution,
            "max_nodes": args.max_nodes,
            "close_distance_m": args.close_distance,
            "min_forward_dot": args.min_forward_dot,
        },
        "towns": {},
    }

    for town in args.towns:
        if town not in ROUTE_CONFIG:
            raise ValueError("unsupported town: {}".format(town))
        started = time.time()
        world = client.get_world()
        current_name = world.get_map().name.split("/")[-1]
        if current_name != town:
            world = client.load_world(town)
        world_map = world.get_map()
        source_route = build_source_route(world_map, town)
        search = search_continuation(
            source_route,
            args.resolution,
            args.max_nodes,
            args.close_distance,
            args.min_forward_dot,
        )
        continuation = search.pop("continuation")
        town_result = {
            "map_name": world_map.name,
            "spawn_points": len(world_map.get_spawn_points()),
            "source_waypoints": len(source_route),
            "source_length_m": route_length(source_route),
            "source_start": waypoint_record(source_route[0]),
            "source_end": waypoint_record(source_route[-1]),
            "search": search,
            "elapsed_seconds": time.time() - started,
        }
        if continuation is not None:
            full_route = source_route + continuation[1:]
            town_result["cycle"] = {
                "continuation_waypoints": len(continuation) - 1,
                "full_waypoints": len(full_route),
                "full_length_m": route_length(full_route),
                "closure_distance_m": distance(
                    full_route[-1].transform.location,
                    full_route[0].transform.location,
                ),
                "closure_forward_dot": unit_dot(
                    full_route[-1].transform.get_forward_vector(),
                    full_route[0].transform.get_forward_vector(),
                ),
                "waypoints": [waypoint_record(wp) for wp in full_route],
            }
        results["towns"][town] = town_result
        print(
            "{} found={} expanded={} visited={} elapsed={:.2f}s".format(
                town,
                search["found"],
                search["expanded_nodes"],
                search["visited_nodes"],
                town_result["elapsed_seconds"],
            ),
            flush=True,
        )

    with open(args.output, "w") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print("ROUTE_CYCLE_SEARCH_COMPLETE {}".format(args.output), flush=True)


if __name__ == "__main__":
    main()
