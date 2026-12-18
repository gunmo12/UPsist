"""Export only the small deployable CPU API and the model notebook; never secrets/weights."""
import argparse
from pathlib import Path
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--release-notes", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pubspec = (ROOT.parent / "mobile_flutter/pubspec.yaml").read_text(encoding="utf-8")
    version = re.search(r"^version:\s*([\w.-]+)(?:\+\d+)?\s*$", pubspec, re.MULTILINE)
    if version is None:
        parser.error("mobile_flutter/pubspec.yaml must contain a version")
    version = version[1]
    files = ["Dockerfile", ".dockerignore", ".gcloudignore", "requirements.txt",
             "SPLIT_BACKEND.md", "FIREBASE_AUTH.md", "scripts/create_cloud_secrets.py"]
    files.extend(line[1:] for line in (ROOT / ".dockerignore").read_text().splitlines()
                 if line.startswith("!app/") and line.endswith(".py"))
    notes_name = f"UPDATE_v{version}.md"
    with zipfile.ZipFile(args.output_dir / f"UPsist-API-Deploy-v{version}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT / name, "colab-server/" + name)
        if args.release_notes:
            archive.write(args.release_notes, notes_name)
    for name in ["UPsist_Colab_Model_Only.ipynb", "UPsist-Model-Worker.zip", "SPLIT_BACKEND.md"]:
        shutil.copy2(ROOT / name, args.output_dir / name)
    if args.release_notes:
        shutil.copy2(args.release_notes, args.output_dir / notes_name)
    print(f"Exported v{version} API bundle, notebook and worker archive.")


if __name__ == "__main__":
    main()
