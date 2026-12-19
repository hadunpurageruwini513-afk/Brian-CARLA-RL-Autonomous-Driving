import os
import sys

try:
    import carla
except ImportError:
    egg = os.environ.get("CARLA_EGG_PATH")
    if egg and os.path.exists(egg):
        sys.path.append(egg)
    import carla

from simulation.settings import PORT, TIMEOUT, HOST

class ClientConnection:
    def __init__(self, town):
        self.client = None
        self.town = town

    def setup(self):
        self.client = carla.Client(HOST, PORT)
        self.client.set_timeout(TIMEOUT)
        world = self.client.get_world()
        current_map = world.get_map().name
        if self.town not in current_map and ("Carla/Maps/" + self.town) not in current_map:
            self.world = self.client.load_world(self.town)
        else:
            self.world = world
        self.world.set_weather(carla.WeatherParameters.CloudyNoon)
        return self.client, self.world
