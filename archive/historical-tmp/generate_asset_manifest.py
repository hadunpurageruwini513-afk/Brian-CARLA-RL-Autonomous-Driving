from __future__ import annotations

import hashlib
import json
import math
import platform
from datetime import datetime
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ROUTE_SHA256 = "8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f"
EXPECTED_A0_VAE_SHA256 = "e4235d63abad34730babb69e5393f916ae6b7ab69c720279b98179b563ed3525"
EXPECTED_RECORDER_SHA256 = "beaa5e6bf65efd9080ecd4310a8bdc1c1914ae1c21dbf38c7b14ea52cd345de2"


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def route_record(path: Path) -> dict:
    digest = sha256(path)
    result = {
        "path": rel(path),
        "size_bytes": path.stat().st_size,
        "sha256": digest,
        "expected_sha256": EXPECTED_ROUTE_SHA256,
        "sha256_matches_expected": digest == EXPECTED_ROUTE_SHA256,
        "json_valid": False,
        "client_version": None,
        "server_version": None,
        "towns": [],
        "total_waypoints": 0,
        "all_cycles_closed": False,
    }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        result["json_valid"] = True
        result["client_version"] = data.get("client_version")
        result["server_version"] = data.get("server_version")
        close_threshold = data.get("parameters", {}).get("close_distance_m")
        for town_name, town in sorted(data.get("towns", {}).items()):
            cycle = town.get("cycle", {})
            waypoints = cycle.get("waypoints", [])
            closure_distance = cycle.get("closure_distance_m")
            search_found = town.get("search", {}).get("found") is True
            closed = bool(
                search_found
                and isinstance(closure_distance, (int, float))
                and isinstance(close_threshold, (int, float))
                and math.isfinite(closure_distance)
                and closure_distance <= close_threshold
            )
            result["towns"].append(
                {
                    "town": town_name,
                    "map_name": town.get("map_name"),
                    "waypoint_count": len(waypoints),
                    "declared_full_waypoints": cycle.get("full_waypoints"),
                    "closure_distance_m": closure_distance,
                    "close_distance_threshold_m": close_threshold,
                    "search_found": search_found,
                    "is_closed_loop": closed,
                    "closure_test": "search.found == true and closure_distance_m <= parameters.close_distance_m",
                }
            )
        result["total_waypoints"] = sum(item["waypoint_count"] for item in result["towns"])
        result["all_cycles_closed"] = bool(result["towns"]) and all(
            item["is_closed_loop"] for item in result["towns"]
        )
    except Exception as exc:
        result["parse_error"] = f"{type(exc).__name__}: {exc}"
    return result


def candidate_model_paths() -> list[Path]:
    roots = [ROOT / "autoencoder" / "model", ROOT / "reproduction"]
    roots.extend(path for path in ROOT.glob(".codex-*") if path.is_dir())
    found: set[Path] = set()
    for scan_root in roots:
        if scan_root.is_dir():
            for pattern in ("*.pth", "*.pt"):
                found.update(path.resolve() for path in scan_root.rglob(pattern) if path.is_file())
    return sorted(found, key=lambda path: rel(path).lower())


def image_channels(image: Image.Image) -> int:
    return len(image.getbands())


def dataset_record(directory: Path) -> dict:
    files = sorted((path for path in directory.rglob("*") if path.is_file()), key=lambda path: rel(path).lower()) if directory.is_dir() else []
    samples = []
    for path in files[:5]:
        item = {"path": rel(path), "decode_ok": False}
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
                item.update(
                    {
                        "decode_ok": True,
                        "decoder": "PIL.Image.verify+load",
                        "format": image.format,
                        "width": image.width,
                        "height": image.height,
                        "mode": image.mode,
                        "channels": image_channels(image),
                    }
                )
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
        samples.append(item)
    return {
        "path": rel(directory),
        "exists": directory.is_dir(),
        "file_count_recursive": len(files),
        "sample_policy": "first 5 files by case-insensitive relative-path sort, recursive",
        "sample_count": len(samples),
        "all_samples_decode_ok": len(samples) == 5 and all(item["decode_ok"] for item in samples),
        "samples": samples,
    }


def main() -> None:
    route_paths = sorted(ROOT.rglob("route-cycles.json"), key=lambda path: rel(path).lower())
    routes = [route_record(path) for path in route_paths]
    model_paths = candidate_model_paths()
    models = [
        {"path": rel(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in model_paths
    ]
    historical_vae_matches = [item["path"] for item in models if item["sha256"] == EXPECTED_A0_VAE_SHA256]

    recorder_path = ROOT / ".codex-tmp" / "record_best_checkpoint_demo.py"
    recorder_exists = recorder_path.is_file()
    recorder_digest = sha256(recorder_path) if recorder_exists else None

    datasets = {
        split: dataset_record(ROOT / "autoencoder" / "dataset" / split)
        for split in ("train", "test")
    }

    route_ok = bool(routes) and all(
        item["json_valid"] and item["sha256_matches_expected"] and item["all_cycles_closed"]
        for item in routes
    )
    datasets_ok = all(item["exists"] and item["all_samples_decode_ok"] for item in datasets.values())
    recorder_ok = recorder_exists and recorder_digest == EXPECTED_RECORDER_SHA256
    historical_vae_present = bool(historical_vae_matches)
    gate_status = "PASSED" if route_ok and datasets_ok and recorder_ok and historical_vae_present else "PARTIAL"

    manifest = {
        "schema_version": 1,
        "gate": "G1",
        "target_mode": "A0-modern",
        "generated_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "workspace": {
            "path": str(ROOT),
            "git_checkout_detected": (ROOT / ".git").exists(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "pillow_version": Image.__version__,
            "opencv_available": False,
            "opencv_note": "cv2 import failed in the audit environment; PIL was used for decode validation.",
        },
        "route_audit": {
            "search": "recursive workspace search for route-cycles.json",
            "files_found": len(routes),
            "files": routes,
            "status": "PASS" if route_ok else "FAIL",
        },
        "vae_candidate_audit": {
            "search_roots": ["autoencoder/model", ".codex-*", "reproduction"],
            "extensions": [".pth", ".pt"],
            "candidate_count": len(models),
            "candidates": models,
            "historical_a0_weight": {
                "expected_sha256": EXPECTED_A0_VAE_SHA256,
                "present": historical_vae_present,
                "matching_paths": historical_vae_matches,
                "status": "PRESENT" if historical_vae_present else "MISSING",
            },
            "status": "PASS" if historical_vae_present else "PARTIAL",
        },
        "dataset_audit": {
            "count_method": "recursive Path.rglob file count",
            "decode_library": "Pillow",
            "splits": datasets,
            "status": "PASS" if datasets_ok else "FAIL",
        },
        "recorder_audit": {
            "path": rel(recorder_path),
            "exists": recorder_exists,
            "size_bytes": recorder_path.stat().st_size if recorder_exists else None,
            "sha256": recorder_digest,
            "expected_sha256": EXPECTED_RECORDER_SHA256,
            "sha256_matches_expected": recorder_ok,
            "status": "PASS" if recorder_ok else "FAIL",
        },
        "historical_baseline": {
            "name": "A0 checkpoint (L03)",
            "status": "UNRECOVERABLE",
        },
        "gate_assessment": {
            "status": gate_status,
            "criteria": {
                "route_assets_valid_and_historical_hash_matched": route_ok,
                "dataset_samples_decodable": datasets_ok,
                "recorder_historical_hash_matched": recorder_ok,
                "historical_a0_vae_weight_present": historical_vae_present,
                "historical_a0_checkpoint_l03_recoverable": False,
            },
            "reason": "Required historical A0 VAE weight is missing and the A0 checkpoint (L03) is UNRECOVERABLE; usable local route, dataset, recorder, and alternative VAE candidates were still audited.",
        },
    }
    (ROOT / "asset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
