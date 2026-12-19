import argparse
import json
import math

import carla


def geometric_length(records):
    return sum(
        math.sqrt(
            (right["x"] - left["x"]) ** 2
            + (right["y"] - left["y"]) ** 2
            + (right["z"] - left["z"]) ** 2
        )
        for left, right in zip(records, records[1:])
    )


def waypoint_key(waypoint):
    return (
        int(waypoint.road_id),
        int(waypoint.section_id),
        int(waypoint.lane_id),
        round(float(waypoint.s), 4),
    )


def location(record):
    return carla.Location(
        x=float(record["x"]),
        y=float(record["y"]),
        z=float(record["z"]),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("route_file")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    args = parser.parse_args()

    with open(args.route_file) as handle:
        data = json.load(handle)
    town = data["towns"]["Town07"]
    records = town["cycle"]["waypoints"]

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world_map = client.get_world().get_map()
    spawn = world_map.get_spawn_points()[38]
    current = world_map.get_waypoint(
        spawn.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    author_route = [current]
    branches = []
    for index in range(750):
        candidates = current.next(1.0)
        branches.append(len(candidates))
        current = candidates[0] if index < 650 else candidates[-1]
        author_route.append(current)

    mismatches = []
    max_xyz_error = 0.0
    for index, (waypoint, record) in enumerate(zip(author_route, records[:751])):
        expected = (
            int(record["road_id"]),
            int(record["section_id"]),
            int(record["lane_id"]),
            round(float(record["s"]), 4),
        )
        xyz_error = waypoint.transform.location.distance(location(record))
        max_xyz_error = max(max_xyz_error, xyz_error)
        if waypoint_key(waypoint) != expected or xyz_error > 0.25:
            mismatches.append((index, waypoint_key(waypoint), expected, xyz_error))

    first_length = geometric_length(records[:751])
    full_length = geometric_length(records)
    print("world_map={}".format(world_map.name))
    print("cycle_metadata={}".format(
        {key: value for key, value in town["cycle"].items() if key != "waypoints"}
    ))
    print("stored_waypoints={}".format(len(records)))
    print("stored_segments={}".format(len(records) - 1))
    print("stored_geom_length_m={:.3f}".format(full_length))
    print("first_750_segments_geom_length_m={:.3f}".format(first_length))
    print("continuation_geom_length_m={:.3f}".format(
        geometric_length(records[750:])
    ))
    print("author_points={}".format(len(author_route)))
    print("first751_mismatches={}".format(len(mismatches)))
    print("first_mismatches={}".format(mismatches[:5]))
    print("first751_max_xyz_error_m={:.9f}".format(max_xyz_error))
    print("author_endpoint_to_stored750_m={:.9f}".format(
        author_route[-1].transform.location.distance(location(records[750]))
    ))
    print("stored750_to_start_m={:.3f}".format(
        location(records[750]).distance(location(records[0]))
    ))
    print("stored_last_to_start_m={:.3f}".format(
        location(records[-1]).distance(location(records[0]))
    ))
    print("branch_points_author={}".format(
        [(index, count) for index, count in enumerate(branches) if count > 1]
    ))
    print("paper_three_laps_m={:.3f}".format(3 * first_length))
    print("current_three_laps_m={:.3f}".format(3 * full_length))


if __name__ == "__main__":
    main()
