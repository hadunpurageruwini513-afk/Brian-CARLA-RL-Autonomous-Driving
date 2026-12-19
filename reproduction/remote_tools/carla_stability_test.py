#!/usr/bin/env python3
"""One-hour asynchronous CARLA 0.9.8 semantic-camera stability test."""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import carla


class CameraStats(object):
    def __init__(self):
        self.lock = threading.Lock()
        self.callbacks = 0
        self.first_frame = None
        self.last_arrival_frame = None
        self.min_frame = None
        self.max_frame = None
        self.arrival_gap_events = 0
        self.out_of_order_arrivals = 0
        self.duplicate_frames = 0
        self.seen_frames = set()

    def callback(self, image):
        frame = int(image.frame)
        with self.lock:
            if self.first_frame is None:
                self.first_frame = frame
            if frame in self.seen_frames:
                self.duplicate_frames += 1
            else:
                self.seen_frames.add(frame)
            if self.last_arrival_frame is not None:
                if frame > self.last_arrival_frame + 1:
                    self.arrival_gap_events += 1
                elif frame < self.last_arrival_frame:
                    self.out_of_order_arrivals += 1
            self.last_arrival_frame = frame
            self.min_frame = frame if self.min_frame is None else min(self.min_frame, frame)
            self.max_frame = frame if self.max_frame is None else max(self.max_frame, frame)
            self.callbacks += 1

    def snapshot(self):
        with self.lock:
            unique_frames = len(self.seen_frames)
            observed_span = (
                self.max_frame - self.min_frame + 1
                if self.min_frame is not None and self.max_frame is not None
                else 0
            )
            return {
                "callbacks": self.callbacks,
                "first_frame": self.first_frame,
                "last_arrival_frame": self.last_arrival_frame,
                "min_frame": self.min_frame,
                "max_frame": self.max_frame,
                "unique_frames": unique_frames,
                "observed_frame_span": observed_span,
                "missing_frames_in_observed_span": observed_span - unique_frames,
                "arrival_gap_events": self.arrival_gap_events,
                "out_of_order_arrivals": self.out_of_order_arrivals,
                "duplicate_frames": self.duplicate_frames,
            }


def gpu_sample():
    query = (
        "utilization.gpu,memory.used,power.draw,temperature.gpu,"
        "name,driver_version"
    )
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu={}".format(query),
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.STDOUT,
        ).decode("utf-8", "replace").strip()
        fields = [part.strip() for part in raw.split(",")]
        return {
            "gpu_util_percent": float(fields[0]),
            "memory_used_mib": float(fields[1]),
            "power_draw_w": float(fields[2]),
            "temperature_c": float(fields[3]),
            "name": fields[4],
            "driver_version": fields[5],
        }
    except Exception as exc:
        return {"error": repr(exc)}


def write_json_atomic(path, value):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def actor_counts(world):
    actors = world.get_actors()
    return {
        "vehicles": len(actors.filter("vehicle.*")),
        "walkers": len(actors.filter("walker.pedestrian.*")),
        "sensors": len(actors.filter("sensor.*")),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--town", default="Town07")
    parser.add_argument("--duration-seconds", type=float, default=3600.0)
    parser.add_argument("--control-period", type=float, default=0.05)
    parser.add_argument("--sample-period", type=float, default=60.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.get_world()
    if world.get_map().name.split("/")[-1] != args.town:
        world = client.load_world(args.town)
    world_map = world.get_map()
    settings = world.get_settings()
    before = actor_counts(world)
    if before["vehicles"] or before["walkers"] or before["sensors"]:
        raise RuntimeError("stability world is not empty: {}".format(before))
    if settings.synchronous_mode:
        raise RuntimeError("paper protocol requires asynchronous CARLA")

    blueprints = world.get_blueprint_library()
    vehicle_blueprints = blueprints.filter("vehicle.tesla.model3")
    if not vehicle_blueprints:
        vehicle_blueprints = blueprints.filter("vehicle.*")
    spawn_index = 38 if args.town == "Town07" else 1
    vehicle = world.try_spawn_actor(
        vehicle_blueprints[0], world_map.get_spawn_points()[spawn_index]
    )
    if vehicle is None:
        raise RuntimeError("failed to spawn stability-test vehicle")

    camera = None
    stats = CameraStats()
    rpc_errors = []
    samples = []
    completed = False
    start_wall = time.monotonic()
    start_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    control_calls = 0
    first_snapshot = None
    last_snapshot = None
    result = {
        "completed": False,
        "python": sys.version.split()[0],
        "client_version": client.get_client_version(),
        "server_version": client.get_server_version(),
        "map": world_map.name,
        "synchronous_mode": bool(settings.synchronous_mode),
        "requested_duration_seconds": args.duration_seconds,
        "started_at_utc": start_iso,
        "actors_before": before,
        "samples": samples,
        "rpc_errors": rpc_errors,
    }
    write_json_atomic(args.output, result)

    try:
        camera_bp = blueprints.find("sensor.camera.semantic_segmentation")
        camera_bp.set_attribute("image_size_x", "160")
        camera_bp.set_attribute("image_size_y", "80")
        camera_bp.set_attribute("fov", "90")
        camera = world.spawn_actor(
            camera_bp,
            carla.Transform(carla.Location(x=1.5, z=2.4)),
            attach_to=vehicle,
        )
        camera.listen(stats.callback)
        vehicle.apply_control(
            carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True)
        )
        next_control = time.monotonic()
        next_sample = start_wall
        while True:
            now = time.monotonic()
            elapsed = now - start_wall
            if elapsed >= args.duration_seconds:
                completed = True
                break
            if now >= next_control:
                try:
                    vehicle.apply_control(
                        carla.VehicleControl(
                            throttle=0.0, brake=1.0, hand_brake=True
                        )
                    )
                    snapshot = world.get_snapshot()
                    if first_snapshot is None:
                        first_snapshot = snapshot
                    last_snapshot = snapshot
                    control_calls += 1
                except Exception as exc:
                    rpc_errors.append(
                        {"elapsed_seconds": elapsed, "error": repr(exc)}
                    )
                next_control += args.control_period
                if next_control < now - args.control_period:
                    next_control = now + args.control_period
            if now >= next_sample:
                disk = shutil.disk_usage("/root/autodl-tmp")
                sample = {
                    "elapsed_seconds": elapsed,
                    "camera": stats.snapshot(),
                    "actors": actor_counts(world),
                    "gpu": gpu_sample(),
                    "disk_free_bytes": int(disk.free),
                }
                if last_snapshot is not None:
                    sample["simulation_frame"] = int(last_snapshot.frame)
                    sample["simulation_elapsed_seconds"] = float(
                        last_snapshot.timestamp.elapsed_seconds
                    )
                samples.append(sample)
                result["samples"] = samples
                result["rpc_errors"] = rpc_errors
                result["camera"] = stats.snapshot()
                write_json_atomic(args.output, result)
                print(
                    "STABILITY_SAMPLE elapsed={:.1f}s camera={} gaps={} "
                    "rpc_errors={} gpu_util={}".format(
                        elapsed,
                        sample["camera"]["callbacks"],
                        sample["camera"]["arrival_gap_events"],
                        len(rpc_errors),
                        sample["gpu"].get("gpu_util_percent"),
                    ),
                    flush=True,
                )
                next_sample += args.sample_period
            time.sleep(0.005)
    finally:
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass
            try:
                camera.destroy()
            except Exception:
                pass
        try:
            vehicle.destroy()
        except Exception:
            pass
        time.sleep(1.0)
        elapsed = time.monotonic() - start_wall
        final_camera = stats.snapshot()
        result.update(
            {
                "completed": completed,
                "elapsed_wall_seconds": elapsed,
                "ended_at_utc": datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat(),
                "control_calls": control_calls,
                "control_frequency_hz": control_calls / elapsed if elapsed else 0.0,
                "camera": final_camera,
                "camera_callback_hz": (
                    final_camera["callbacks"] / elapsed if elapsed else 0.0
                ),
                "rpc_errors": rpc_errors,
                "actors_after_cleanup": actor_counts(world),
            }
        )
        if first_snapshot is not None and last_snapshot is not None:
            result["simulation"] = {
                "first_frame": int(first_snapshot.frame),
                "last_frame": int(last_snapshot.frame),
                "elapsed_seconds": float(
                    last_snapshot.timestamp.elapsed_seconds
                    - first_snapshot.timestamp.elapsed_seconds
                ),
            }
            result["simulation"]["average_fps"] = (
                (int(last_snapshot.frame) - int(first_snapshot.frame)) / elapsed
                if elapsed
                else 0.0
            )
            result["simulation"]["realtime_factor"] = (
                result["simulation"]["elapsed_seconds"] / elapsed
                if elapsed
                else 0.0
            )
        write_json_atomic(args.output, result)

    clean = result["actors_after_cleanup"] == {
        "vehicles": 0,
        "walkers": 0,
        "sensors": 0,
    }
    if not completed or rpc_errors or not clean or final_camera["callbacks"] == 0:
        print("CARLA_STABILITY_TEST_FAILED", flush=True)
        return 1
    print("CARLA_STABILITY_TEST_PASSED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
