#!/usr/bin/env bash
# Zips the model to ship, 23M with 8-bit weights, from out/ and records the zip in
# manifest.json's "release" entry, which install_model.sh downloads from.
#
#   release_models.sh <tag>             # zips and records; commit manifest.json, push, then:
#   release_models.sh <tag> --publish   # creates the GitHub release with the zip
#
# The model must match manifest.json's content hash (checked with the export's venv).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="fianchettolab/emula"
tag="${1:?Usage: $0 <tag> [--publish]}"
publish="${2:-}"
venv="$here/.venv"
zips="$here/out/release"
name="maia3-23m"
model="$name-int8.mlpackage"

if [[ "$publish" == "--publish" ]]; then
    if [[ "$(plutil -extract release.tag raw -o - "$here/manifest.json")" != "$tag" ]]; then
        echo "manifest.json records another release; run $0 $tag first." >&2
        exit 1
    fi
    gh release create "$tag" --repo "$repo" --title "$tag" \
        --notes "Maia-3 23M for Core ML with 8-bit weights, checked against manifest.json." \
        "$zips/$model.zip"
    exit 0
fi

rm -rf "$zips"
mkdir -p "$zips"
"$venv/bin/python" - "$here/out/$model" "$here" "$name" <<'EOF'
import json, sys
from pathlib import Path
path, here, key = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(here))
from export_maia3 import describe
artifacts = json.loads((here / "manifest.json").read_text())["models"][key]["artifacts"]
expected = next(a["content_sha256"] for a in artifacts if a["file"] == path.name)
sys.exit(0 if describe(path)["content_sha256"] == expected else f"{path.name} doesn't match manifest.json")
EOF
(cd "$here/out" && zip -qrX "$zips/$model.zip" "$model")

"$venv/bin/python" - "$here" "$tag" "$name" "$zips/$model.zip" <<'EOF'
import hashlib, json, sys
from pathlib import Path
here, tag, key, zip_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
manifest_path = here / "manifest.json"
manifest = json.loads(manifest_path.read_text())
asset = {
    "file": zip_path.name,
    "bytes": zip_path.stat().st_size,
    "sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
}
manifest["release"] = {"tag": tag, "assets": {key: asset}}
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
print(f"{asset['file']}: {asset['bytes']} bytes, sha256 {asset['sha256']}")
EOF
echo "Recorded $tag in manifest.json. Commit and push it, then run: $0 $tag --publish"
