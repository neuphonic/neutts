#!/usr/bin/env python3
"""pins.py - checks the inputs against inputs.sha256 (fetch.sh --check, build.sh), or writes inputs.sha256 for new ones.

    pins.py check DIR      every file inputs.sha256 lists is in DIR and right, and DIR holds no other
    pins.py write DIR      inputs.sha256's lines for DIR's files, on stdout (making a new version)

A file is pinned by the SHA-256 of its bytes, except five that Phonon's Core ML exporter writes (EXPORT_FORMS): each
export writes the time into bundle.json, new random ids into each Manifest.json, and the same model.mlmodel bytes in a
different order. Those are pinned by the SHA-256 of a form that leaves out the time, the ids and the order, so a fresh
export from the same exporter and checkpoint matches. Their weights, tokenizer and voice are pinned by their bytes.
"""
import hashlib
import json
import sys
from pathlib import Path

PINS = Path(__file__).resolve().parent / "inputs.sha256"
EXPORT = "./phonon/ios/phonon-40m-multilingual/"
REORDERED = ("flow-c1200.mlpackage/Data/com.apple.CoreML/model.mlmodel",
             "mimi-c266.mlpackage/Data/com.apple.CoreML/model.mlmodel")
IDS = ("flow-c1200.mlpackage/Manifest.json", "mimi-c266.mlpackage/Manifest.json")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def bundle_form(b):   # bundle.json without its time and the hashes of the files that change from export to export
    j = json.loads(b)
    j.pop("built", None)
    for f in j.get("files", []):
        if f.get("path") in REORDERED + IDS:
            f.pop("sha256", None)
    return canonical_json(j)


def manifest_form(b):   # Manifest.json with its entries named by path, not by random id
    j = json.loads(b)
    entries = j.get("itemInfoEntries", {})
    root = entries.get(j.get("rootModelIdentifier"), {}).get("path")
    j["itemInfoEntries"] = sorted(entries.values(), key=lambda e: e.get("path", ""))
    j["rootModelIdentifier"] = root
    return canonical_json(j)


def reordered_form(b):   # the bytes, in order
    return bytes(sorted(b))


EXPORT_FORMS = {EXPORT + "bundle.json": bundle_form, **{EXPORT + p: manifest_form for p in IDS},
                **{EXPORT + p: reordered_form for p in REORDERED}}


def digest(root, rel):
    b = (root / rel).read_bytes()
    form = EXPORT_FORMS.get(rel)
    return sha(form(b) if form else b)


def files(root):
    return sorted("./" + str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name != ".DS_Store")


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("check", "write"):
        sys.exit(__doc__)
    root = Path(sys.argv[2])
    if not root.is_dir():
        sys.exit(f"pins.py: no folder {root}")
    if sys.argv[1] == "write":
        for rel in files(root):
            print(f"{digest(root, rel)}  {rel}")
        return
    pins = dict(reversed(line.split("  ", 1)) for line in PINS.read_text().splitlines() if line.strip())
    bad = []
    for rel, want in sorted(pins.items()):
        if not (root / rel).is_file():
            bad.append(f"missing  {rel}")
        elif digest(root, rel) != want:
            bad.append(f"differs  {rel}")
    bad += [f"extra    {rel}" for rel in files(root) if rel not in pins]
    for line in bad:
        print(line, file=sys.stderr)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
