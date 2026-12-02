"""Install isolated per-section artifacts without flattening audio or manifests."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import shutil
from movie_pipeline import production_stages as stages
from movie_pipeline.core import PipelineError

MAX_FILES = 256
MAX_PART_BYTES = 128 * 1024 * 1024
ALLOWED = re.compile(r"(?:[0-9a-f]{64}\.wav|voice-(?:dry|before-pacing|after-pacing)\.wav|manifest\.json|contract\.json)\Z")


def install(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise PipelineError("Completed narration artifacts are missing")
    found = set()
    for artifact in sorted(root.iterdir()):
        match = re.fullmatch(r"stage-voice-(intro|outro|cta|film-[0-9]{1,2})", artifact.name)
        if not match or artifact.is_symlink() or not artifact.is_dir():
            raise PipelineError("Unexpected narration artifact")
        part = stages.valid_part(match[1], cta=True)
        if part in found:
            raise PipelineError("Duplicate narration part")
        found.add(part)
        files = list(artifact.iterdir())
        if len(files) > MAX_FILES or sum(path.stat().st_size for path in files if path.is_file()) > MAX_PART_BYTES:
            raise PipelineError("Oversized narration artifact")
        for source in files:
            if source.is_symlink() or not source.is_file() or not ALLOWED.fullmatch(source.name):
                raise PipelineError("Unsafe narration artifact member")
        marker = artifact / "manifest.json"
        value = json.loads(marker.read_text())
        if (value.get("version") != stages.VERSION or value.get("binding") != stages.binding()
                or value.get("sha256") != stages.digest(value.get("payload"))
                or value.get("payload", {}).get("part") != part):
            raise PipelineError("Narration artifact belongs to a different request or worker")
        rows = ([value["payload"]["audio"]] if part == "cta"
                else [row["audio"] for row in value["payload"]["paragraphs"]])
        for row in rows:
            expected = stages.ROOT / "voices" / part / (row["sha256"] + ".wav")
            if str(expected) != row["path"]:
                raise PipelineError("Narration audio has an invalid destination")
            source = artifact / expected.name
            if (source.stat().st_size != row["bytes"] or stages.file_hash(source) != row["sha256"]):
                raise PipelineError("Narration audio failed transfer verification")
        target = stages.safe_file(stages.ROOT / "voices" / part, required=False)
        target.mkdir(parents=True, exist_ok=True)
        for source in files:
            destination = stages.safe_file(target / source.name, required=False)
            shutil.copyfile(source, destination)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(f"Installed {len(install(args.directory))} isolated narration parts.")


if __name__ == "__main__":
    main()
