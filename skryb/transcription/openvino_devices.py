"""How the OpenVINO engines keep the models they compiled for a device.

Compiling for an NPU takes a minute or more, so OpenVINO saves what it compiled. The name it gives the file covers
the NPU driver's version and the folder, so each driver update and a moved models folder compiled everything again,
and it reads all the weights on every start to make that name. Ours says only what decides the contents.
"""

import hashlib
from pathlib import Path


def saved_as(folder: Path, graph: Path, device: str, config: dict, frames: int = 0) -> tuple[dict, Path]:
    """The options that make OpenVINO keep *graph*, compiled like this, under a name of ours in *folder*; and that file.

    OpenVINO still checks its own version when it opens the file, and compiles again when it refuses it.
    """
    weights = graph.with_suffix(".bin").stat()
    made_from = repr((graph.name, weights.st_size, weights.st_mtime_ns, device, frames, sorted(config.items())))
    # Seven bytes: OpenVINO's Python layer refuses a number of 2**63 or more.
    name = int.from_bytes(hashlib.blake2b(made_from.encode(), digest_size=7).digest(), "little")
    return {**config, "CACHE_DIR": str(folder), "CACHE_BLOB_ID": name}, folder / f"{name}.blob"
