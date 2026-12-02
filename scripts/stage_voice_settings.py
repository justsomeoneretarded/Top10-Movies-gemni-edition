"""Expose voice concurrency only after validating the leader's locked route."""
import os
from movie_pipeline import production_stages as stages

def main():
    contract = stages.read_packet(stages.ROOT / "voices" / "intro" / "contract.json")
    if contract.get("backend") not in {"local", "gemini"}:
        raise ValueError("Invalid established voice route")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        stream.write(f"voice_parallel={1 if contract['backend'] == 'gemini' else 4}\n")

if __name__ == "__main__":
    main()
