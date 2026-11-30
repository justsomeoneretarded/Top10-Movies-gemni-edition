"""Small, verified handoff between scene/script preparation and final production.

Only the current job's existing checkpoint allowlist is transferred. No footage,
credentials, model weights, or Python caches are copied into this artifact.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile

from . import checkpoint_snapshot as checkpoints

VERSION = 1
RECEIPT = "story-stage.json"


def script_digest(script):
    value = json.dumps(checkpoints.clean_json(script), ensure_ascii=False,
                       sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(value).hexdigest()


def mark_ready(work: Path, *, scene_titles=()):
    if not checkpoints.JOB.fullmatch(work.name):
        raise ValueError("Invalid story job key")
    script = json.loads((work / "script.json").read_text())
    if (not isinstance(script, dict) or not isinstance(script.get("package"), dict)
            or not isinstance(script.get("sections"), list) or not script["sections"]
            or any(not isinstance(section, dict) or not section.get("paragraphs")
                   for section in script["sections"])):
        raise ValueError("Incomplete story handoff")
    if (not isinstance(scene_titles, (list, tuple)) or len(scene_titles) > 15
            or any(not isinstance(title, str) or len(title) > 250 for title in scene_titles)):
        raise ValueError("Invalid story scene-context provenance")
    receipt = {"version": VERSION, "job_key": work.name,
               "scene_context_titles": list(dict.fromkeys(scene_titles)),
               "script_sha256": script_digest(script),
               "run_id": os.getenv("GITHUB_RUN_ID", ""),
               "commit": os.getenv("GITHUB_SHA", "")}
    from movie_pipeline.core import save_json
    save_json(work / RECEIPT, receipt)
    return receipt


def validate_ready(work: Path):
    marker, script_path = work / RECEIPT, work / "script.json"
    if marker.is_symlink() or script_path.is_symlink():
        raise ValueError("Unsafe story handoff")
    receipt = json.loads(marker.read_text())
    script = json.loads(script_path.read_text())
    if (receipt.get("version") != VERSION or receipt.get("job_key") != work.name
            or receipt.get("script_sha256") != script_digest(script)):
        raise ValueError("Story handoff does not match the reviewed script")
    for env, field in (("GITHUB_RUN_ID", "run_id"), ("GITHUB_SHA", "commit")):
        if os.getenv(env) and receipt.get(field) != os.environ[env]:
            raise ValueError("Story handoff belongs to another run or code revision")
    return receipt


def find_ready(workspace: Path):
    root = workspace / "work" / "jobs"
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Story handoff directory missing")
    found = []
    for entry in list(root.iterdir())[:512]:
        if entry.is_symlink() or not entry.is_dir() or not checkpoints.JOB.fullmatch(entry.name):
            continue
        try:
            receipt = validate_ready(entry)
        except (FileNotFoundError, ValueError, TypeError, KeyError):
            continue
        found.append((entry, receipt))
    if len(found) != 1:
        raise ValueError("Exactly one current-run reviewed story is required")
    return found[0]


def create_archive(workspace: Path, output: Path):
    workspace = workspace.resolve()
    work, _ = find_ready(workspace)
    manifest = checkpoints.create_snapshot(workspace, output, only_job=work.name, include_audio=False)
    members = {row["path"] for row in manifest["files"]}
    needed = {str(PurePosixPath("work", "jobs", work.name, name))
              for name in ("script.json", RECEIPT)}
    if not needed.issubset(members):
        output.unlink(missing_ok=True)
        raise ValueError("Reviewed story was not fully included in the bounded handoff")
    return manifest


def restore_archive(workspace: Path, archive: Path):
    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="movie-story-handoff-") as temporary:
        isolated = Path(temporary)
        checkpoints.restore_snapshot(isolated, archive)
        work, _ = find_ready(isolated)
        # Reviewed JSON wins over an older ordinary cache entry. Other jobs,
        # verified speech, model/Python caches and media remain untouched.
        count = 0
        for source in work.rglob("*.json"):
            relative = PurePosixPath(*source.relative_to(isolated).parts)
            if source.is_symlink() or not checkpoints.allowed_job_file(relative):
                continue
            parent = checkpoints.destination_parent(workspace, relative)
            target = workspace.joinpath(*relative.parts)
            if target.is_symlink():
                raise ValueError("Unsafe story handoff destination")
            descriptor, name = tempfile.mkstemp(prefix=".story-", dir=parent)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(source.read_bytes())
                os.replace(name, target)
            finally:
                if os.path.exists(name):
                    os.unlink(name)
            count += 1
        validate_ready(workspace / "work" / "jobs" / work.name)
        return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("create", "restore"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.mode == "create":
        result = create_archive(args.workspace, args.archive)
        print(json.dumps({"selected_count": result["selected_count"],
                          "selected_bytes": result["selected_bytes"]}))
    else:
        print(json.dumps({"restored_count": restore_archive(args.workspace, args.archive)}))


if __name__ == "__main__":
    main()
