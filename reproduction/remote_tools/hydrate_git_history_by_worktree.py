#!/usr/bin/env python3
"""Hydrate every historical tree through a dedicated clean Git worktree."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time


def run(command, timeout):
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        preexec_fn=os.setsid,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        return 124, stdout, stderr + "\ncheckout timeout"
    return process.returncode, stdout, stderr


def output(command):
    return subprocess.check_output(command, universal_newlines=True).strip()


def missing_count(repository):
    value = output(
        [
            "git",
            "-C",
            repository,
            "rev-list",
            "--objects",
            "--all",
            "--missing=print",
        ]
    )
    return sum(1 for line in value.splitlines() if line.startswith("?"))


def atomic_json_write(value, path):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True)
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()

    repository = os.path.abspath(args.repository)
    worktree = os.path.abspath(args.worktree)
    commits = output(
        ["git", "-C", repository, "rev-list", "--reverse", "--all"]
    ).splitlines()
    status = output(["git", "-C", worktree, "status", "--porcelain"])
    if status:
        raise RuntimeError("hydration worktree is not clean")

    state = {
        "format": "git-history-worktree-hydration-v1",
        "repository": repository,
        "worktree": worktree,
        "commit_count": len(commits),
        "initial_missing": missing_count(repository),
        "completed": [],
        "failures": [],
        "complete": False,
        "started_unix": time.time(),
    }
    atomic_json_write(state, args.output)

    for index, commit in enumerate(commits, 1):
        success = False
        for attempt in range(1, args.retries + 1):
            started = time.time()
            command = [
                "git",
                "-C",
                worktree,
                "-c",
                "http.version=HTTP/1.1",
                "-c",
                "http.lowSpeedLimit=1",
                "-c",
                "http.lowSpeedTime=600",
                "-c",
                "gc.auto=0",
                "checkout",
                "--detach",
                commit,
            ]
            returncode, stdout, stderr = run(command, args.timeout)
            clean = output(["git", "-C", worktree, "status", "--porcelain"])
            current = output(["git", "-C", worktree, "rev-parse", "HEAD"])
            if returncode == 0 and current == commit and not clean:
                success = True
                remaining = missing_count(repository)
                record = {
                    "index": index,
                    "commit": commit,
                    "attempt": attempt,
                    "wall_seconds": time.time() - started,
                    "remaining_missing": remaining,
                }
                state["completed"].append(record)
                atomic_json_write(state, args.output)
                print(
                    "HISTORY_CHECKOUT_OK index={}/{} commit={} attempt={} "
                    "remaining={} wall={:.1f}s".format(
                        index,
                        len(commits),
                        commit[:12],
                        attempt,
                        remaining,
                        record["wall_seconds"],
                    ),
                    flush=True,
                )
                break
            failure = {
                "index": index,
                "commit": commit,
                "attempt": attempt,
                "returncode": returncode,
                "current": current,
                "dirty": bool(clean),
                "stdout_tail": stdout[-1000:],
                "stderr_tail": stderr[-3000:],
            }
            state["failures"].append(failure)
            atomic_json_write(state, args.output)
            print(
                "HISTORY_CHECKOUT_RETRY index={} commit={} attempt={} rc={} dirty={}".format(
                    index, commit[:12], attempt, returncode, bool(clean)
                ),
                flush=True,
            )
            if clean:
                state["stopped_reason"] = "worktree became dirty"
                atomic_json_write(state, args.output)
                return 4
            time.sleep(min(5 * attempt, 30))
        if not success:
            state["stopped_at_index"] = index
            state["remaining_missing"] = missing_count(repository)
            atomic_json_write(state, args.output)
            return 2

    remaining = missing_count(repository)
    state["remaining_missing"] = remaining
    state["complete"] = remaining == 0
    state["elapsed_seconds"] = time.time() - state["started_unix"]
    atomic_json_write(state, args.output)
    print(
        "GIT_HISTORY_HYDRATION_FINISHED complete={} remaining={}".format(
            state["complete"], remaining
        ),
        flush=True,
    )
    return 0 if state["complete"] else 3


if __name__ == "__main__":
    sys.exit(main())
