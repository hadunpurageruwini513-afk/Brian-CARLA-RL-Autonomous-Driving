#!/usr/bin/env python3
"""Resumably hydrate promised Git blobs in bounded fetch-pack batches."""

import argparse
import json
import os
import subprocess
import sys
import time


def missing_objects(repository):
    output = subprocess.check_output(
        [
            "git",
            "-C",
            repository,
            "rev-list",
            "--objects",
            "--all",
            "--missing=print",
        ],
        universal_newlines=True,
    )
    result = []
    for line in output.splitlines():
        if not line.startswith("?"):
            continue
        result.append(line[1:].split(" ", 1)[0])
    return result


def atomic_json_write(value, path):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def fetch_batch(repository, remote_name, object_ids, timeout):
    command = [
        "git",
        "-C",
        repository,
        "-c",
        "http.version=HTTP/1.1",
        "-c",
        "http.lowSpeedLimit=1",
        "-c",
        "http.lowSpeedTime=300",
        "fetch",
        "--no-tags",
        "--no-recurse-submodules",
        "--filter=blob:limit=2147483648",
        remote_name,
    ]
    command.extend(object_ids)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        return 124, stdout, stderr + "\nfetch-pack timeout"
    return process.returncode, stdout, stderr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()

    repository = os.path.abspath(args.repository)
    remote_name = "origin"
    remote_url = subprocess.check_output(
        ["git", "-C", repository, "remote", "get-url", "origin"],
        universal_newlines=True,
    ).strip()
    initial_missing = missing_objects(repository)
    state = {
        "format": "git-promisor-hydration-v1",
        "repository": repository,
        "remote": remote_url,
        "initial_missing": len(initial_missing),
        "batch_size": args.batch_size,
        "completed_batches": 0,
        "fetched_objects": 0,
        "failures": [],
        "started_unix": time.time(),
        "complete": False,
    }
    atomic_json_write(state, args.output)

    pending = initial_missing
    batches = [
        pending[index : index + args.batch_size]
        for index in range(0, len(pending), args.batch_size)
    ]
    if args.max_batches is not None:
        batches = batches[: args.max_batches]

    for batch_number, object_ids in enumerate(batches, 1):
        success = False
        for attempt in range(1, args.retries + 1):
            started = time.time()
            returncode, stdout, stderr = fetch_batch(
                repository, remote_name, object_ids, args.timeout
            )
            missing_now = set(missing_objects(repository))
            missing_after = [oid for oid in object_ids if oid in missing_now]
            if not missing_after:
                success = True
                print(
                    "GIT_HYDRATE_BATCH_OK batch={} objects={} attempt={} wall={:.1f}s".format(
                        batch_number, len(object_ids), attempt, time.time() - started
                    ),
                    flush=True,
                )
                break
            failure = {
                "batch": batch_number,
                "attempt": attempt,
                "returncode": returncode,
                "missing_after": len(missing_after),
                "stderr_tail": stderr[-2000:],
                "stdout_tail": stdout[-1000:],
            }
            state["failures"].append(failure)
            atomic_json_write(state, args.output)
            print(
                "GIT_HYDRATE_BATCH_RETRY batch={} attempt={} rc={} missing={}".format(
                    batch_number, attempt, returncode, len(missing_after)
                ),
                flush=True,
            )
            time.sleep(min(3 * attempt, 15))
        if not success:
            state["stopped_at_batch"] = batch_number
            state["remaining_now"] = len(missing_objects(repository))
            atomic_json_write(state, args.output)
            print("GIT_HYDRATION_STOPPED_AFTER_RETRIES", flush=True)
            return 2
        state["completed_batches"] += 1
        state["fetched_objects"] += len(object_ids)
        state["remaining_now"] = len(missing_objects(repository))
        atomic_json_write(state, args.output)

    remaining = missing_objects(repository)
    state["remaining_now"] = len(remaining)
    state["complete"] = len(remaining) == 0
    state["elapsed_seconds"] = time.time() - state["started_unix"]
    atomic_json_write(state, args.output)
    print(
        "GIT_HYDRATION_FINISHED complete={} remaining={}".format(
            state["complete"], len(remaining)
        ),
        flush=True,
    )
    return 0 if state["complete"] else 3


if __name__ == "__main__":
    sys.exit(main())
