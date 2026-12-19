#!/usr/bin/env python3
"""Compare an archive tree with a Git commit and seed matching blob objects.

This is intended for interrupted partial clones.  It never edits archive files
or refs.  Files whose Git blob ids match the selected commit are inserted into
the clone's object database with ``git hash-object -w``; all mismatches and
missing paths are recorded for review/fetching.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time


def git_blob_id(path):
    size = os.path.getsize(path)
    digest = hashlib.sha1()
    digest.update("blob {}\0".format(size).encode("ascii"))
    with open(path, "rb") as handle:
        while True:
            block = handle.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest(), size


def tree_entries(repository, revision):
    raw = subprocess.check_output(
        ["git", "-C", repository, "ls-tree", "-r", "-z", "--full-tree", revision]
    )
    entries = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        metadata, path_bytes = record.split(b"\t", 1)
        mode, kind, object_id = metadata.decode("ascii").split()
        path = path_bytes.decode("utf-8", "surrogateescape")
        entries.append(
            {"mode": mode, "kind": kind, "object_id": object_id, "path": path}
        )
    return entries


def atomic_json_write(value, path):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def seed_objects(repository, matched_source_paths):
    process = subprocess.Popen(
        ["git", "-C", repository, "hash-object", "-w", "--stdin-paths"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    stdout, stderr = process.communicate(
        "".join(path + "\n" for path in matched_source_paths)
    )
    if process.returncode != 0:
        raise RuntimeError("git hash-object failed: {}".format(stderr.strip()))
    written = [line for line in stdout.splitlines() if line]
    if len(written) != len(matched_source_paths):
        raise RuntimeError(
            "hash-object output count mismatch: expected={} actual={}".format(
                len(matched_source_paths), len(written)
            )
        )
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True)
    parser.add_argument("--archive-root", required=True)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    repository = os.path.abspath(args.repository)
    archive_root = os.path.abspath(args.archive_root)
    started = time.time()
    entries = tree_entries(repository, args.revision)
    matched_paths = []
    matched_source_paths = []
    matched_expected_ids = []
    mismatches = []
    matched_bytes = 0

    for index, entry in enumerate(entries, 1):
        path = entry["path"]
        source = os.path.join(archive_root, *path.split("/"))
        if entry["kind"] != "blob":
            mismatches.append(
                {"path": path, "status": "unsupported_kind", "kind": entry["kind"]}
            )
            continue
        if entry["mode"] == "120000":
            mismatches.append(
                {"path": path, "status": "symlink_requires_manual_check"}
            )
            continue
        if not os.path.isfile(source):
            mismatches.append({"path": path, "status": "missing_from_archive"})
            continue
        actual_id, size = git_blob_id(source)
        if actual_id != entry["object_id"]:
            mismatches.append(
                {
                    "path": path,
                    "status": "blob_mismatch",
                    "expected": entry["object_id"],
                    "actual": actual_id,
                    "bytes": size,
                }
            )
            continue
        matched_paths.append(path)
        matched_source_paths.append(source)
        matched_expected_ids.append(entry["object_id"])
        matched_bytes += size
        if index % 1000 == 0:
            print(
                "ARCHIVE_COMPARE_PROGRESS checked={} matched={} mismatches={}".format(
                    index, len(matched_paths), len(mismatches)
                ),
                flush=True,
            )

    written_ids = seed_objects(repository, matched_source_paths)
    if written_ids != matched_expected_ids:
        raise RuntimeError("written object ids do not match commit tree order")

    result = {
        "format": "archive-to-git-head-comparison-v1",
        "repository": repository,
        "archive_root": archive_root,
        "revision_requested": args.revision,
        "revision_resolved": subprocess.check_output(
            ["git", "-C", repository, "rev-parse", args.revision],
            universal_newlines=True,
        ).strip(),
        "tree_entries": len(entries),
        "matched_files": len(matched_paths),
        "matched_bytes": matched_bytes,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json_write(result, args.output)
    print(
        "ARCHIVE_GIT_SEED_COMPLETE matched={} bytes={} mismatches={} output={}".format(
            len(matched_paths), matched_bytes, len(mismatches), args.output
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
