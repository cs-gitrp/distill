"""Puts the name finder's model into the image, at fixed revisions, and shows that it works without the internet."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

WEIGHTS = "3003753fba99e40645cf088c7367a2c6211fc174897dc64f1f9c147c29d18d2d"
TRY = "from names import NameFinder; print(NameFinder()('Asha Kulkarni lives in Pune.'))"


def fetch(name: str, revision: str, files: list[str]) -> Path:
    folder = Path(snapshot_download(name, revision=revision, allow_patterns=files))
    main = folder.parent.parent / "refs" / "main"  # the server asks for no revision, so this is the one it finds
    main.parent.mkdir(exist_ok=True)
    main.write_text(revision)
    return folder


model = fetch(
    "urchade/gliner_multi_pii-v1", "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d", ["gliner_config.json", "*.bin"]
)
with (model / "pytorch_model.bin").open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
        sys.exit("these are other weights")
fetch(  # the words it was trained on; its own weights are in the file above
    "microsoft/mdeberta-v3-base",
    "a0484667b22365f84929a935b5e50a51f71f159d",
    ["config.json", "tokenizer_config.json", "spm.model"],
)
offline = os.environ | {"HF_HUB_OFFLINE": "1"}
found = subprocess.run([sys.executable, "-c", TRY], env=offline, check=True, stdout=subprocess.PIPE, text=True).stdout
if found.strip() != "[(0, 13)]":
    sys.exit(f"it should find one name, and finds {found}")
