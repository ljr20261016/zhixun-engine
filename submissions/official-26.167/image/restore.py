"""Reconstruct the released Harness byte-for-byte from the team's frozen v10 TAR."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Frozen school v10 image TAR")
    parser.add_argument("output", type=Path, help="New output TAR path")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if sha256(args.base) != manifest["base_sha256"]:
        raise SystemExit("The input is not the frozen v10 archive")
    extras = root / "members"
    encoded_members = manifest["entries"]
    for entry in encoded_members:
        if not entry.get("extra"):
            continue
        data = extras / entry["extra"]
        if sha256(data) != entry["sha256"]:
            raise SystemExit(f"Delta member checksum mismatch: {entry['extra']}")
    with tarfile.open(args.base, "r:") as base, args.output.open("xb") as stream:
        with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as output:
            for entry in encoded_members:
                name = entry["name"]
                if not entry.get("extra"):
                    member = base.getmember(name)
                    output.addfile(member, base.extractfile(member))
                    continue
                data = extras / entry["extra"]
                info = tarfile.TarInfo(name)
                info.size = data.stat().st_size
                info.mode = entry["mode"]
                with data.open("rb") as member:
                    output.addfile(info, member)
    if sha256(args.output) != manifest["image_sha256"]:
        raise SystemExit("Reconstructed image hash mismatch")
    print(f"Verified {args.output} ({manifest['image_sha256']})")


if __name__ == "__main__":
    main()

