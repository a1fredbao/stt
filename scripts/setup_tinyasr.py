"""Install the pinned tinyasr native library and selected local models."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "native/tinyasr-manifest.json"
MODEL_FILES = {"en": "en-ru-uk.tzf", "zh": "zh.tzf"}


def verified(path, expected, size=None):
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def install_file(url, target, digest, *, model=None):
    size = model["size"] if model else None
    if verified(target, digest, size):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {target.name}", file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(prefix=".tinyasr-", dir=target.parent) as staging:
        downloaded = Path(staging) / "download"
        request = urllib.request.Request(url, headers={"User-Agent": "stt-local/1"})
        with (
            urllib.request.urlopen(request, timeout=90) as response,
            downloaded.open("wb") as stream,
        ):
            shutil.copyfileobj(response, stream)
        if model:
            if not verified(
                downloaded, model["compressed_sha256"], model["compressed_size"]
            ):
                raise RuntimeError(f"Checksum mismatch for {target.name}.gz")
            unpacked = Path(staging) / "unpacked"
            with gzip.open(downloaded, "rb") as source, unpacked.open("wb") as stream:
                shutil.copyfileobj(source, stream)
            downloaded = unpacked
        if not verified(downloaded, digest, size):
            raise RuntimeError(f"Checksum mismatch for {target.name}")
        downloaded.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--languages", nargs="+", choices=tuple(MODEL_FILES), default=list(MODEL_FILES)
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the native library even if installed",
    )
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("This installer builds a macOS library")
    manifest = json.loads(MANIFEST.read_text())
    revision = manifest["revision"]
    base = f"https://raw.githubusercontent.com/dkaraush/tinyasr/{revision}"
    library = ROOT / ".build/tinyasr" / revision / "libtinyasr.dylib"
    destination = ROOT / "models/tinyasr"
    cache = ROOT / ".work" / "tinyasr-src" / revision
    languages = set(args.languages)
    models = ["silero_vad.onnx", *(MODEL_FILES[lang] for lang in sorted(languages))]
    if len(languages) == len(MODEL_FILES):
        models.append("tinylid.bin")

    if args.rebuild or not library.is_file():
        if not shutil.which("cargo"):
            parser.error("Cargo and Rust (edition 2024) are required to build tinyasr")
        with ThreadPoolExecutor(max_workers=5) as pool:
            for future in [
                pool.submit(install_file, f"{base}/{path}", cache / path, digest)
                for path, digest in manifest["sources"].items()
            ]:
                future.result()
        library.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache / "LICENSE", library.parent / "LICENSE")
        with tempfile.TemporaryDirectory(prefix="build-", dir=cache) as staging:
            target = Path(staging)
            subprocess.run(
                [
                    "cargo",
                    "rustc",
                    "--offline",
                    "--manifest-path",
                    str(cache / "Cargo.toml"),
                    "--target-dir",
                    str(target),
                    "--release",
                    "--features",
                    "c-api",
                    "--lib",
                    "--crate-type",
                    "cdylib",
                ],
                check=True,
            )
            (target / "release/libtinyasr.dylib").replace(library)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = []
        for name in models:
            item = manifest["models"][name]
            futures.append(
                pool.submit(
                    install_file,
                    f"{base}/models/{name}.gz",
                    destination / name,
                    item["sha256"],
                    model=item,
                )
            )
        for future in futures:
            future.result()
    print(
        f"Verified tinyasr models in {destination}: {', '.join(models)}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
