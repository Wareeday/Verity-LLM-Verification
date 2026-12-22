import os
from pathlib import Path
from urllib.request import urlretrieve

from integrity import FILES, valid

root = Path(os.getenv("VERITY_MODEL", Path(__file__).resolve().parent / "model"))
root.mkdir(exist_ok=True)
for name, digest in FILES:
    dest = root / Path(name).name
    if valid(dest, digest):
        continue
    temp = dest.with_suffix(".part")
    print("Downloading", name)
    urlretrieve(
        "https://huggingface.co/Xenova/nli-deberta-v3-xsmall/resolve/main/" + name, temp
    )
    if not valid(temp, digest):
        temp.unlink(missing_ok=True)
        raise RuntimeError("Unexpected model checksum. Check upstream version.")
    temp.replace(dest)
