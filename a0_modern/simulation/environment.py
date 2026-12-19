import time
import traceback
import json
import os
import random
import numpy as np
try:
    import pygame
except ImportError:
    pygame = None
from simulation.connection import carla
from simulation.sensors import CameraSensor, CameraSensorEnv, CollisionSensor
from simulation.settings import *


class CarlaEnvironment():

    def __init__(
        self,
        client,
        world,
        town,
        checkpoint_frequency=100,
        continuous_action=True,
        progress_reward_scale=0.0,
        terminal_penalty=10.0,
        max_simulation_seconds=900.0,
        enable_dual_stream=False,
        arbitration_gain=1.5,
        max_arbitration_alpha=0.8,
        enable_guardrail_clamp=True,
        **kwargs,
    ) -> None:


        self.client = client
        self.world = world
        self.blueprint_library = self.world.get_blueprint_library()
        self.map = self.world.get_map()
        self.action_space = self.get_discrete_action_space()
        self.continous_action_space = continuous_action
        self.display_on = VISUAL_DISPLAY
        self.vehicle = None
        self.settings = None
        self.current_waypoint_index = 0
        self.checkpoint_waypoint_index = 0
        self.fresh_start=True
        self.checkpoint_frequency = checkpoint_frequency
        self.progress_reward_scale = float(progress_reward_scale)
        self._curriculum_update_enabled = True
        self.episode_start_waypoint_index = 0
        self.terminal_penalty = float(terminal_penalty)
        self.max_simulation_seconds = float(max_simulation_seconds)
        self.enable_dual_stream = bool(enable_dual_stream)
        self.arbitration_gain = float(arbitration_gain)
        self.max_arbitration_alpha = float(max_arbitration_alpha)
        self.enable_guardrail_clamp = bool(enable_guardrail_clamp)
        self.route_waypoints = None
        self.town = town
        self.paper_protocol = os.environ.get('CARLA_PAPER_PROTOCOL', '1') == '1'
        self.route_laps = int(os.environ.get('CARLA_ROUTE_LAPS', '3')) if self.paper_protocol else 1
        
        # Objects to be kept alive
        self.camera_obj = None
        self.image_frame = None
        self.env_camera_obj = None
        self.collision_obj = None
        self.lane_invasion_obj = None

        # Two very important lists for keeping track of our actors and their observations.
        self.sensor_list = list()
        self.actor_list = list()
        self.walker_list = list()
        self.create_pedestrians()


    def _simulation_elapsed_seconds(self):
        return float(self.world.get_snapshot().timestamp.elapsed_seconds)


    @property
    def guardrail_clamp_rate(self):
        return getattr(self, "guardrail_clamp_triggers", 0) / max(
            1, getattr(self, "total_control_steps", 0)
        )


    def _navigation_observation(self):
        normalized_distance_from_center = (
            self.distance_from_center / self.max_distance_from_center
        )
        signed_normalized_angle = self.angle / np.deg2rad(20)
        return np.array([
            self.throttle,
            self.velocity,
            self.previous_steer,
            normalized_distance_from_center,
            signed_normalized_angle,
        ], dtype=np.float32)


    def _load_paper_route(self):
        route_file = os.environ.get('CARLA_ROUTE_FILE')
        if route_file is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            route_file = os.path.join(project_root, 'reproduction', 'routes', 'route-cycles.json')
        with open(route_file, 'r') as handle:
            data = json.load(handle)
        records = data['towns'][self.town]['cycle']['waypoints']
        route = []
        for record in records:
            # XODR coordinates disambiguate overlapping junction geometry.
            waypoint = self.map.get_waypoint_xodr(
                int(record['road_id']),
                int(record['lane_id']),
                float(record['s']),
            )
            if waypoint is None:
                loc = carla.Location(x=float(record['x']), y=float(record['y']), z=float(record['z']))
                waypoint = self.map.get_waypoint(loc)
            if waypoint is None:
                raise RuntimeError('OpenDRIVE waypoint not found for {}: {}'.format(self.town, record))
            route.append(waypoint)
        if len(route) < 2:
            raise RuntimeError('Paper route is empty for {}'.format(self.town))
        closure = route[-1].transform.location.distance(route[0].transform.location)
        if closure > 1.5:
            raise RuntimeError('Paper route is not closed for {}: {:.3f}m'.format(self.town, closure))
        return route


    def _capture_camera_frame_for_episode_start(self):
        # Curriculum resets can teleport the vehicle after the sensor is
        # attached. Discard any frames captured before the final transform.
        self.camera_obj.front_camera.clear()
        self.image_frame = None
        return self._wait_for_camera_frame()


    def _wait_for_camera_frame(self, after_frame=None, timeout=5.0):
        """Return one strictly newer latest-only camera sample with timeout protection."""
        after_frame = None if after_frame is None else int(after_frame)
        start_time = time.time()
        while True:
            while len(self.camera_obj.front_camera) == 0:
                if time.time() - start_time > timeout:
                    raise TimeoutError(
                        'Camera frame wait timed out after {:.1f}s (after_frame={})'.format(
                            timeout, after_frame
                        )
                    )
                time.sleep(0.0005)
            sample = self.camera_obj.front_camera.pop()
            if not (
                isinstance(sample, tuple)
                and len(sample) == 2
                and isinstance(sample[0], (int, np.integer))
            ):
                if after_frame is not None:
                    raise RuntimeError(
                        'strict temporal semantics require camera frame ids'
                    )
                self.image_frame = None
                return sample
            frame, image = int(sample[0]), sample[1]
            if after_frame is not None and frame <= after_frame:
                if time.time() - start_time > timeout:
                    raise TimeoutError(
                        'No post-action camera frame after {:.1f}s '
                        '(latest_frame={}, after_frame={})'.format(
                            timeout, frame, after_frame
                        )
                    )
                time.sleep(0.0005)
                continue
            self.image_frame = frame
            return image


    def _update_curriculum_checkpoint(self):
        if self._curriculum_update_enabled and self.checkpoint_frequency is not None:
            self.checkpoint_waypoint_index = (
                self.current_waypoint_index // self.checkpoint_frequency
            ) * self.checkpoint_frequency


    # A reset function for reseting our environment.
    def reset(self, force_route_start=False):

        try:
            
            if len(self.actor_list) != 0 or len(self.sensor_list) != 0:
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.sensor_list])
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.actor_list])
                self.sensor_list.clear()
                self.actor_list.clear()
            self.remove_sensors()


            # Blueprint of our main vehicle
            vehicle_bp = self.get_vehicle(CAR_NAME)

            if self.town == "Town07":
                transform = self.map.get_spawn_points()[38] #Town7  is 38 
                self.total_distance = 750
            elif self.town == "Town02":
                transform = self.map.get_spawn_points()[1] #Town2 is 1
                self.total_distance = 780
            else:
                transform = random.choice(self.map.get_spawn_points())
                self.total_distance = 250

            self.vehicle = self.world.try_spawn_actor(vehicle_bp, transform)
            if self.vehicle is None:
                transform.location.z += 0.5
                self.vehicle = self.world.try_spawn_actor(vehicle_bp, transform)
            if self.vehicle is None:
                raise RuntimeError("Failed to spawn vehicle at transform {}".format(transform))
            self.actor_list.append(self.vehicle)


            # Camera Sensor
            self.camera_obj = CameraSensor(self.vehicle)
            self.sensor_list.append(self.camera_obj.sensor)

            # Third person view of our vehicle in the Simulated env
            if self.display_on:
                self.env_camera_obj = CameraSensorEnv(self.vehicle)
                self.sensor_list.append(self.env_camera_obj.sensor)

            # Collision sensor
            self.collision_obj = CollisionSensor(self.vehicle)
            self.collision_history = self.collision_obj.collision_data
            self.sensor_list.append(self.collision_obj.sensor)

            
            self.timesteps = 0
            self.rotation = self.vehicle.get_transform().rotation.yaw
            self.previous_location = self.vehicle.get_location()
            self.distance_traveled = 0.0
            self.center_lane_deviation = 0.0
            self.target_speed = 20.0 #km/h
            self.max_speed = 25.0
            self.min_speed = 8.0
            self.max_distance_from_center = 2.8
            self.throttle = float(0.0)
            self.previous_steer = float(0.0)
            self.velocity = float(0.0)
            self.distance_from_center = float(0.0)
            self.angle = float(0.0)
            self.center_lane_deviation = 0.0
            self.distance_covered = 0.0
            self.termination_reason = None
            self.episode_simulation_start = self._simulation_elapsed_seconds()
            self.episode_simulation_seconds = 0.0
            self.guardrail_clamp_triggers = 0
            self.dual_stream_active_steps = 0
            self.total_control_steps = 0


            if not getattr(self, "route_waypoints", None):
                if self.paper_protocol:
                    self.route_waypoints = self._load_paper_route()
                    self.total_distance = len(self.route_waypoints) - 1

            force_route_start = bool(force_route_start)
            if self.fresh_start or force_route_start:
                self.current_waypoint_index = 0
                if not self.paper_protocol:
                    # Waypoint nearby angle and distance from it
                    self.route_waypoints = list()
                    self.waypoint = self.map.get_waypoint(self.vehicle.get_location(), project_to_road=True, lane_type=(carla.LaneType.Driving))
                    current_waypoint = self.waypoint
                    self.route_waypoints.append(current_waypoint)
                    for x in range(self.total_distance):
                        if self.town == "Town07":
                            if x < 650:
                                next_waypoint = current_waypoint.next(1.0)[0]
                            else:
                                next_waypoint = current_waypoint.next(1.0)[-1]
                        elif self.town == "Town02":
                            if x < 650:
                                next_waypoint = current_waypoint.next(1.0)[-1]
                            else:
                                next_waypoint = current_waypoint.next(1.0)[0]
                        else:
                            next_waypoint = current_waypoint.next(1.0)[0]
                        self.route_waypoints.append(next_waypoint)
                        current_waypoint = next_waypoint
            else:
                # Teleport vehicle to last checkpoint
                waypoint = self.route_waypoints[self.checkpoint_waypoint_index % len(self.route_waypoints)]
                transform = waypoint.transform
                self.vehicle.set_transform(transform)
                self.current_waypoint_index = self.checkpoint_waypoint_index

            self._curriculum_update_enabled = not force_route_start
            self.episode_start_waypoint_index = self.current_waypoint_index
            self.navigation_obs = self._navigation_observation()

                        
            time.sleep(0.5)
            self.image_obs = self._capture_camera_frame_for_episode_start()
            self.collision_history.clear()

            self.episode_start_time = time.time()
            return [self.image_obs, self.navigation_obs]

        except Exception as e:
            traceback.print_exc()
            try:
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.sensor_list if x is not None])
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.actor_list if x is not None])
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.walker_list if x is not None])
            except Exception:
                pass
            self.sensor_list.clear()
            self.actor_list.clear()
            self.remove_sensors()
            if self.display_on and pygame is not None:
                pygame.quit()
            return None


# ----------------------------------------------------------------
# Step method is used for implementing actions taken by our agent|
# ----------------------------------------------------------------

    # A step function is used for taking inputs generated by neural net.
    def step(self, action_idx):
        try:
            self.timesteps += 1
            self.fresh_start = False

            # Frames accumulated while the policy was computing describe the
            # state before this action. Discard them, apply the action, then
            # require a camera sample from a strictly later CARLA world frame.
            input_camera_frame = self.image_frame
            self.camera_obj.front_camera.clear()
            action_world_frame = int(self.world.get_snapshot().frame)
            strict_after_frame = action_world_frame
            if input_camera_frame is not None:
                strict_after_frame = max(
                    strict_after_frame, int(input_camera_frame)
                )

            if self.continous_action_space:
                raw_steer = max(min(float(action_idx[0]), 1.0), -1.0)
                raw_throttle = max(min(float((action_idx[1] + 1.0) / 2.0), 1.0), 0.0)
                self.total_control_steps += 1

                # Branch B: Dual-Stream Arbitration & Safety Guardrail Shielding
                if getattr(self, "enable_dual_stream", False) and getattr(self, "route_waypoints", None):
                    # 1. Expert reference guidance via centerline / heading tracking
                    steer_heading = float(getattr(self, "angle", 0.0)) * 1.2
                    if hasattr(self, "current_waypoint") and hasattr(self, "next_waypoint") and hasattr(self, "location"):
                        wp_curr = self.current_waypoint.transform.location
                        wp_next = self.next_waypoint.transform.location
                        vec_line = np.array([wp_next.x - wp_curr.x, wp_next.y - wp_curr.y])
                        vec_car = np.array([self.location.x - wp_curr.x, self.location.y - wp_curr.y])
                        cross = vec_line[0] * vec_car[1] - vec_line[1] * vec_car[0]
                        side_sign = np.sign(cross) if abs(cross) > 1e-4 else 0.0
                        steer_crosstrack = -side_sign * np.arctan2(1.2 * float(getattr(self, "distance_from_center", 0.0)), max(float(getattr(self, "velocity", 0.0)) / 3.6, 2.0))
                    else:
                        steer_crosstrack = 0.0
                    guardrail_steer = float(np.clip(steer_heading + steer_crosstrack, -1.0, 1.0))

                    # Safe target speed in curves
                    curve_severity = min(abs(float(getattr(self, "angle", 0.0))) / np.deg2rad(15.0), 1.0)
                    safe_speed = 18.0 - curve_severity * 8.0
                    guardrail_throttle = 0.5 if getattr(self, "velocity", 0.0) < safe_speed else 0.1

                    # 2. Risk-adaptive dynamic arbitration weight alpha
                    lat_risk = min(float(getattr(self, "distance_from_center", 0.0)) / 2.0, 1.0)
                    head_risk = min(abs(float(getattr(self, "angle", 0.0))) / np.deg2rad(20.0), 1.0)
                    total_risk = 0.55 * lat_risk + 0.35 * head_risk + 0.10 * curve_severity
                    alpha = float(np.clip(total_risk * self.arbitration_gain, 0.0, self.max_arbitration_alpha))
                    if alpha > 0.05:
                        self.dual_stream_active_steps += 1

                    # 3. Dual-stream convex combination
                    raw_steer = (1.0 - alpha) * raw_steer + alpha * guardrail_steer
                    raw_throttle = (1.0 - alpha) * raw_throttle + alpha * guardrail_throttle

                    # 4. Critical boundary clamping shielding
                    if getattr(self, "enable_guardrail_clamp", True) and getattr(self, "distance_from_center", 0.0) > 2.2:
                        self.guardrail_clamp_triggers += 1
                        raw_steer = guardrail_steer
                        raw_throttle = min(raw_throttle, 0.15)

                applied_steer = self.previous_steer * 0.35 + raw_steer * 0.65
                applied_throttle = self.throttle * 0.6 + raw_throttle * 0.4

                applied_brake = 0.0
                if self.velocity > 22.0:
                    applied_throttle = 0.0
                    applied_brake = 0.4
                elif abs(self.angle) > np.deg2rad(12.0) and self.velocity > 15.0:
                    applied_throttle = 0.0
                    applied_brake = 0.3

                self.vehicle.apply_control(
                    carla.VehicleControl(
                        steer=applied_steer,
                        throttle=applied_throttle,
                        brake=applied_brake,
                    )
                )
                self.previous_steer = applied_steer
                self.throttle = applied_throttle
            else:
                steer = self.action_space[action_idx]
                if self.velocity < 20.0:
                    applied_throttle = 1.0
                else:
                    applied_throttle = 0.0
                applied_steer = self.previous_steer * 0.9 + steer * 0.1
                self.vehicle.apply_control(
                    carla.VehicleControl(
                        steer=applied_steer,
                        throttle=applied_throttle,
                    )
                )
                self.previous_steer = applied_steer
                self.throttle = applied_throttle

            # Traffic Light state
            if self.vehicle.is_at_traffic_light():
                traffic_light = self.vehicle.get_traffic_light()
                if traffic_light.get_state() == carla.TrafficLightState.Red:
                    traffic_light.set_state(carla.TrafficLightState.Green)

            self.image_obs = self._wait_for_camera_frame(
                after_frame=strict_after_frame
            )

            # All transition state, reward, and navigation values below are
            # sampled after the post-action camera frame has arrived.
            velocity = self.vehicle.get_velocity()
            self.velocity = np.sqrt(
                velocity.x**2 + velocity.y**2 + velocity.z**2
            ) * 3.6
            self.collision_history = self.collision_obj.collision_data

            # Rotation of the vehicle in correlation to the map/lane
            self.rotation = self.vehicle.get_transform().rotation.yaw

            # Location of the car
            self.location = self.vehicle.get_location()

            # Keep track of closest waypoint on the route
            previous_waypoint_index = self.current_waypoint_index
            waypoint_index = self.current_waypoint_index
            for _ in range(len(self.route_waypoints)):
                # Check if we passed the next waypoint along the route
                next_waypoint_index = waypoint_index + 1
                wp = self.route_waypoints[next_waypoint_index % len(self.route_waypoints)]
                dot = np.dot(self.vector(wp.transform.get_forward_vector())[:2],self.vector(self.location - wp.transform.location)[:2])
                if dot > 0.0:
                    waypoint_index += 1
                else:
                    break

            self.current_waypoint_index = waypoint_index
            waypoint_progress = max(0, self.current_waypoint_index - previous_waypoint_index)
            self.current_waypoint = self.route_waypoints[
                self.current_waypoint_index % len(self.route_waypoints)
            ]
            self.next_waypoint = self.route_waypoints[
                (self.current_waypoint_index + 1) % len(self.route_waypoints)
            ]
            self.distance_from_center = self.distance_to_line(
                self.vector(self.current_waypoint.transform.location),
                self.vector(self.next_waypoint.transform.location),
                self.vector(self.location),
            )
            self.center_lane_deviation += self.distance_from_center

            # Get angle difference between closest waypoint and vehicle forward vector
            fwd = self.vector(self.vehicle.get_velocity())
            wp_fwd = self.vector(self.current_waypoint.transform.rotation.get_forward_vector())
            self.angle = self.angle_diff(fwd, wp_fwd)

            # Update checkpoint for training
            if not self.fresh_start:
                self._update_curriculum_checkpoint()

            
            # Rewards are given below!
            done = False
            reward = 0
            self.termination_reason = None
            self.episode_simulation_seconds = max(
                0.0, self._simulation_elapsed_seconds() - self.episode_simulation_start
            )

            if len(self.collision_history) != 0:
                done = True
                reward = -self.terminal_penalty
                self.termination_reason = "collision"
            elif self.distance_from_center > self.max_distance_from_center:
                done = True
                reward = -self.terminal_penalty
                self.termination_reason = "offroad"
            elif self.episode_start_time + 10 < time.time() and self.velocity < 1.0:
                reward = -self.terminal_penalty
                done = True
                self.termination_reason = "stall"
            elif self.velocity > self.max_speed:
                reward = -self.terminal_penalty
                done = True
                self.termination_reason = "overspeed"

            # Parabolic centering factor: 1.0 when at center, 0.0 at 2.5m
            centering_factor = max(1.0 - (self.distance_from_center / 2.5)**2, 0.0)
            # Alignment factor: cosine of heading angle relative to waypoint
            angle_factor = max(float(np.cos(self.angle)), 0.0)

            if not done:
                if self.continous_action_space:
                    curve_severity = min(abs(self.angle) / np.deg2rad(15.0), 1.0)
                    optimal_speed = 18.0 - curve_severity * 6.0
                    speed_error = abs(self.velocity - optimal_speed)
                    speed_factor = max(0.0, 1.0 - speed_error / 10.0)

                    step_reward = (0.5 * centering_factor + 0.5 * angle_factor) * (0.3 + 0.7 * speed_factor)
                    progress_reward = self.progress_reward_scale * float(waypoint_progress)
                    reward = step_reward + progress_reward
                else:
                    reward = 1.0 * centering_factor * angle_factor

            route_target_index = self.route_laps * len(self.route_waypoints) - 2
            if self.current_waypoint_index >= route_target_index:
                done = True
                self.termination_reason = "route_complete"
                self.fresh_start = True
                if self.checkpoint_frequency is not None:
                    if self.checkpoint_frequency < self.total_distance//2:
                        self.checkpoint_frequency += 2
                    else:
                        self.checkpoint_frequency = None
                        self.checkpoint_waypoint_index = 0
            elif self.episode_simulation_seconds >= self.max_simulation_seconds:
                done = True
                self.termination_reason = "timeout"

            self.navigation_obs = self._navigation_observation()

            # Remove everything that has been spawned in the env
            if done:
                self.center_lane_deviation = self.center_lane_deviation / self.timesteps
                self.distance_covered = abs(
                    self.current_waypoint_index - self.episode_start_waypoint_index
                )
                
                for sensor in self.sensor_list:
                    sensor.destroy()
                
                self.remove_sensors()
                
                for actor in self.actor_list:
                    actor.destroy()
            
            return [self.image_obs, self.navigation_obs], reward, done, [
                self.distance_covered,
                self.center_lane_deviation,
            ]

        except Exception as e:
            traceback.print_exc()
            try:
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.sensor_list if x is not None])
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.actor_list if x is not None])
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.walker_list if x is not None])
            except Exception:
                pass
            self.sensor_list.clear()
            self.actor_list.clear()
            self.remove_sensors()
            if self.display_on and pygame is not None:
                pygame.quit()
            return None



# -------------------------------------------------
# Creating and Spawning Pedestrians in our world |
# -------------------------------------------------

    # Walkers are to be included in the simulation yet!
    def create_pedestrians(self):
        try:

            # Our code for this method has been broken into 3 sections.

            # 1. Getting the available spawn points in  our world.
            # Random Spawn locations for the walker
            walker_spawn_points = []
            for i in range(NUMBER_OF_PEDESTRIAN):
                spawn_point_ = carla.Transform()
                loc = self.world.get_random_location_from_navigation()
                if (loc != None):
                    spawn_point_.location = loc
                    walker_spawn_points.append(spawn_point_)

            # 2. We spawn the walker actor and ai controller
            # Also set their respective attributes
            for spawn_point_ in walker_spawn_points:
                walker_bp = random.choice(
                    self.blueprint_library.filter('walker.pedestrian.*'))
                walker_controller_bp = self.blueprint_library.find(
                    'controller.ai.walker')
                # Walkers are made visible in the simulation
                if walker_bp.has_attribute('is_invincible'):
                    walker_bp.set_attribute('is_invincible', 'false')
                # They're all walking not running on their recommended speed
                if walker_bp.has_attribute('speed'):
                    walker_bp.set_attribute(
                        'speed', (walker_bp.get_attribute('speed').recommended_values[1]))
                else:
                    walker_bp.set_attribute('speed', 0.0)
                walker = self.world.try_spawn_actor(walker_bp, spawn_point_)
                if walker is not None:
                    walker_controller = self.world.spawn_actor(
                        walker_controller_bp, carla.Transform(), walker)
                    self.walker_list.append(walker_controller.id)
                    self.walker_list.append(walker.id)
            all_actors = self.world.get_actors(self.walker_list)

            # set how many pedestrians can cross the road
            #self.world.set_pedestrians_cross_factor(0.0)
            # 3. Starting the motion of our pedestrians
            for i in range(0, len(self.walker_list), 2):
                # start walker
                all_actors[i].start()
            # set walk to random point
                all_actors[i].go_to_location(
                    self.world.get_random_location_from_navigation())

        except:
            traceback.print_exc()
            self.client.apply_batch(
                [carla.command.DestroyActor(x) for x in self.walker_list])


# ---------------------------------------------------
# Creating and Spawning other vehciles in our world|
# ---------------------------------------------------


    def set_other_vehicles(self):
        try:
            # NPC vehicles generated and set to autopilot
            # One simple for loop for creating x number of vehicles and spawing them into the world
            for _ in range(0, NUMBER_OF_VEHICLES):
                spawn_point = random.choice(self.map.get_spawn_points())
                bp_vehicle = random.choice(self.blueprint_library.filter('vehicle'))
                other_vehicle = self.world.try_spawn_actor(
                    bp_vehicle, spawn_point)
                if other_vehicle is not None:
                    other_vehicle.set_autopilot(True)
                    self.actor_list.append(other_vehicle)
            print("NPC vehicles have been generated in autopilot mode.")
        except:
            traceback.print_exc()
            self.client.apply_batch(
                [carla.command.DestroyActor(x) for x in self.actor_list])


# ----------------------------------------------------------------
# Extra very important methods: their names explain their purpose|
# ----------------------------------------------------------------

    # Setter for changing the town on the server.
    def change_town(self, new_town):
        self.world = self.client.load_world(new_town)


    # Getter for fetching the current state of the world that simulator is in.
    def get_world(self) -> object:
        return self.world


    # Getter for fetching blueprint library of the simulator.
    def get_blueprint_library(self) -> object:
        return self.world.get_blueprint_library()


    # Action space of our vehicle. It can make eight unique actions.
    # Continuous actions are broken into discrete here!
    def angle_diff(self, v0, v1):
        angle = np.arctan2(v1[1], v1[0]) - np.arctan2(v0[1], v0[0])
        if angle > np.pi: angle -= 2 * np.pi
        elif angle <= -np.pi: angle += 2 * np.pi
        return angle


    def distance_to_line(self, A, B, p):
        num   = np.linalg.norm(np.cross(B - A, A - p))
        denom = np.linalg.norm(B - A)
        if np.isclose(denom, 0):
            return np.linalg.norm(p - A)
        return num / denom


    def vector(self, v):
        if isinstance(v, carla.Location) or isinstance(v, carla.Vector3D):
            return np.array([v.x, v.y, v.z])
        elif isinstance(v, carla.Rotation):
            return np.array([v.pitch, v.yaw, v.roll])


    def get_discrete_action_space(self):
        action_space = \
            np.array([
            -0.50,
            -0.30,
            -0.10,
            0.0,
            0.10,
            0.30,
            0.50
            ])
        return action_space

    # Main vehicle blueprint method
    # It picks a random color for the vehicle everytime this method is called
    def get_vehicle(self, vehicle_name):
        blueprint = self.blueprint_library.filter(vehicle_name)[0]
        if blueprint.has_attribute('color'):
            color = random.choice(
                blueprint.get_attribute('color').recommended_values)
            blueprint.set_attribute('color', color)
        return blueprint


    # Spawn the vehicle in the environment
    def set_vehicle(self, vehicle_bp, spawn_points):
        # Main vehicle spawned into the env
        spawn_point = random.choice(spawn_points) if spawn_points else carla.Transform()
        self.vehicle = self.world.try_spawn_actor(vehicle_bp, spawn_point)


    # Clean up method
    def remove_sensors(self):
        for s in (self.camera_obj, self.collision_obj, self.lane_invasion_obj, self.env_camera_obj):
            if s is not None and hasattr(s, "sensor") and s.sensor is not None:
                try:
                    s.sensor.stop()
                except Exception:
                    pass
        self.camera_obj = None
        self.collision_obj = None
        self.lane_invasion_obj = None
        self.env_camera_obj = None
        self.front_camera = None
        self.collision_history = None
        self.wrong_maneuver = None
