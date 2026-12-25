"""Record exactly which converted models a test uses, for the release manifest.

    python describe_model.py models/main-2-8bit models/base-8bit --out models.json

If the output file exists, the models must still match it. Exit code 1 if they do not.
"""

import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGES = ("vllm", "vllm-metal", "mlx", "mlx-lm", "transformers")


def sha256(*paths):
    """One hash over the files' contents, in the order given."""
    digest = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
    return digest.hexdigest()


def describe(folder):
    weights = sorted(folder.glob("*.safetensors"))
    if not weights:
        raise SystemExit(f"{folder} has no model weights.")
    return {
        "weights_sha256": sha256(*weights),
        "chat_template_sha256": sha256(folder / "chat_template.jinja"),
        "config_sha256": sha256(folder / "config.json"),
        "conversion": json.loads((folder / "conversion.json").read_text()),
    }


def package_versions():
    found = {}
    for name in PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return found


def hardware():
    if platform.system() != "Darwin":
        return platform.platform()

    def sysctl(name):
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()

    memory = int(sysctl("hw.memsize")) // 2**30
    return f"{sysctl('machdep.cpu.brand_string')}, {memory} GB, macOS {platform.mac_ver()[0]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    now = {
        "models": {m.name: describe(m) for m in args.models},
        "hardware": hardware(),
        "packages": package_versions(),
    }
    if args.out.exists() and json.loads(args.out.read_text()) != now:
        print(f"This does not match {args.out}, which was written when the test began.")
        return 1
    args.out.write_text(json.dumps(now, indent=2) + "\n")
    for name, model in now["models"].items():
        print(f"  {name}: weights {model['weights_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
