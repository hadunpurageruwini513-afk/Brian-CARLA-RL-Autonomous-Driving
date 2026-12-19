import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulation.connection import ClientConnection

client, world = ClientConnection("Town07").setup()
print(f"Connected successfully! Active map: {world.get_map().name}")
