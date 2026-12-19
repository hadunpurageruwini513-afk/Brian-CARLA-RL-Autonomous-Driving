import carla

client = carla.Client("localhost", 2000)
client.set_timeout(10.0)
world = client.get_world()
actors = world.get_actors()
destroyed = 0
for a in actors:
    if "vehicle" in a.type_id or "sensor" in a.type_id or "walker" in a.type_id:
        try:
            a.destroy()
            destroyed += 1
        except Exception:
            pass
print(f"Destroyed {destroyed} orphaned actors.")
