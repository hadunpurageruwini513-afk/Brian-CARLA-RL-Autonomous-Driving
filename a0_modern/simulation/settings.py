import os

HOST = os.environ.get("CARLA_HOST", "localhost")
PORT = int(os.environ.get("CARLA_PORT", "2000"))
TIMEOUT = float(os.environ.get("CARLA_TIMEOUT", "30.0"))

CAR_NAME = 'model3'
EPISODE_LENGTH = int(os.environ.get("CARLA_EPISODE_LENGTH", "7500"))
NUMBER_OF_VEHICLES = int(os.environ.get("CARLA_NUMBER_OF_VEHICLES", "0"))
NUMBER_OF_PEDESTRIAN = int(os.environ.get("CARLA_NUMBER_OF_PEDESTRIANS", "0"))
CONTINUOUS_ACTION = True
VISUAL_DISPLAY = os.environ.get("CARLA_VISUAL_DISPLAY", "0") == "1"

RGB_CAMERA = 'sensor.camera.rgb'
SSC_CAMERA = 'sensor.camera.semantic_segmentation'
