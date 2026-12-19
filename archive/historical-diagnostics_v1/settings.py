'''
All the parameters used in the Simulation has been documented here.

Easily modifiable paramters with the quick access in this settings.py file \
    to achieve quick modifications especially during the training sessions.

Names of the parameters are self-explanatory therefore elimating the use of further comments.
'''
import os



HOST = "localhost"
PORT = 2000
TIMEOUT = 20.0

CAR_NAME = 'model3'
EPISODE_LENGTH = 120
NUMBER_OF_VEHICLES = int(os.environ.get('CARLA_NUMBER_OF_VEHICLES', '0'))
NUMBER_OF_PEDESTRIAN = int(os.environ.get('CARLA_NUMBER_OF_PEDESTRIANS', '0'))
CONTINUOUS_ACTION = True
VISUAL_DISPLAY = os.environ.get('CARLA_VISUAL_DISPLAY', '0') == '1'


RGB_CAMERA = 'sensor.camera.rgb'
SSC_CAMERA = 'sensor.camera.semantic_segmentation'

