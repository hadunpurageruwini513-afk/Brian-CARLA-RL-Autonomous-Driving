import carla
client = carla.Client("localhost", 2000)
client.set_timeout(10.0)
world = client.get_world()
carla_map = world.get_map()
print("Map name:", carla_map.name)

record = {"lane_id": -1, "road_id": 769, "s": 0.5792865592321363, "x": 14.858646392822266, "y": -240.4867706298828, "z": 0.11126337200403214}
wp_xodr = carla_map.get_waypoint_xodr(record["road_id"], record["lane_id"], record["s"])
print("wp_xodr:", wp_xodr)

loc = carla.Location(x=record["x"], y=record["y"], z=record["z"])
wp_loc = carla_map.get_waypoint(loc)
print("wp_loc:", wp_loc)
if wp_loc:
    print(f"wp_loc details: road_id={wp_loc.road_id}, lane_id={wp_loc.lane_id}, s={wp_loc.s}")
