#!/usr/bin/env python3
"""Generate model definitions only after verifying a public, immutable Hub revision."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request

if __package__:
    from .package_text import RKNN3, ROOT
else:
    from package_text import RKNN3, ROOT


def verify(url, digest, metadata):
    if (metadata.get("lfs") or {}).get("sha256"):
        if metadata["lfs"]["sha256"] != digest:
            raise ValueError(f"Hub checksum mismatch for {url}")
        return
    # Small graphs can be ordinary Git blobs. Never fetch an unbounded response.
    limit = 16 * 1024 * 1024
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Cannot verify {url}")


def definitions(model, family, revision):
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Expected a full Hub commit SHA")
    tested = json.loads((ROOT / "conversion/board-tested.json").read_text())[model]
    repo = f"HanzoHuang/{model}-{family}"
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    with urllib.request.urlopen(url, timeout=30) as response:
        info = json.load(response)
    if info["sha"] != revision or info["id"] != repo or info["private"]:
        raise ValueError("Expected a public model at the selected revision")
    metadata = {item["rfilename"]: item for item in info["siblings"]}
    result = {}
    for chip, files in tested.items():
        native = chip == "rk3572"
        if family == "RKLLM":
            if chip not in ("rk3576", "rk3588"):
                continue
            variant, prefix = "w8a8", chip.upper()
            env = {"RKLLM_TOOLKIT_VERSION": "1.3.1"}
        else:
            if chip not in ("rk3572", "rk1820"):
                continue
            variant = "w4a16-1.2.0" if model == "MiniCPM5-2B" else "w4a16"
            prefix = f"{chip.upper()}/w4a16"
            tag = RKNN3.format("rk3572" if native else "rk182x").split(":")[1]
            env = dict(RKNN3_TOOLKIT_VERSION="1.2.0", MODEL_ALIAS=model, HOST_RUNTIME_TAG=tag,
                       ARTIFACT_SOURCE="huggingface", HF_REPO_ID=repo, HF_REVISION=revision,
                       VALIDATION_STATUS="passed")
        for file, digest in files.items():
            path = f"{prefix}/{file}"
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{path}"
            verify(url, digest, metadata[path])
            key = {".rkllm": "MODEL", ".rknn": "MODEL", ".weight": "WEIGHT",
                   ".gguf": "VOCAB", ".bin": "EMBED"}[Path(file).suffix]
            env.update({key + "_URL": url, key + "_FILE": file, key + "_SHA256": digest})
        destination = Path("models/llm") / model.lower() / chip / (variant + ".env")
        result[destination] = "".join(f"{key}={value}\n" for key, value in env.items())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["MiniCPM5-1B", "MiniCPM5-2B"])
    parser.add_argument("family", choices=["RKLLM", "RKNN3"])
    parser.add_argument("revision")
    parser.add_argument("output", type=Path, help="new staging directory outside the Docker repository")
    args = parser.parse_args()
    files = definitions(args.model, args.family, args.revision)
    args.output.mkdir(parents=True, exist_ok=False)
    for path, content in files.items():
        dest = args.output / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)
        print(dest)


if __name__ == "__main__":
    main()
