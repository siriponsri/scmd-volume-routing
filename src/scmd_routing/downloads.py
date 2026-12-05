"""Download and verify public inputs against their frozen SHA-256 digests."""

import gzip
import hashlib
import json
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def read_config(name):
    return json.loads(files("scmd_routing").joinpath("configs", name + ".json").read_bytes())


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def validate_file(path, entry):
    """Check original published bytes, including when locally stored as gzip."""
    if not path.is_file():
        return False
    if path.suffix != ".gz":
        return path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"]
    digest = hashlib.sha256()
    size = 0
    try:
        with gzip.open(path, "rb") as source:
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                if size > entry["bytes"]:
                    return False
                digest.update(chunk)
    except (OSError, EOFError):
        return False
    return size == entry["bytes"] and digest.hexdigest() == entry["sha256"]


def download_verified(path, entry):
    """Verify the incoming stream before atomically publishing the local file."""
    if validate_file(path, entry):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=path.name + ".", suffix=".part", dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        digest = hashlib.sha256()
        size = 0
        with urlopen(entry["url"], timeout=120) as response, opener(temporary, "wb") as target:
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > entry["bytes"]:
                    raise ValueError(f"Published byte count exceeded for {path.name}")
                digest.update(chunk)
                target.write(chunk)
        if size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Published size or SHA-256 mismatch for {path.name}")
        temporary.replace(path)
        return path
    finally:
        temporary.unlink(missing_ok=True)


def raw_csv_path(raw, filename):
    plain = raw / filename
    packed = plain.with_suffix(".csv.gz")
    return packed if packed.is_file() else plain


class ScmdFiles:
    """Resolve the benchmark's monthly filename convention for either vintage."""

    def __init__(self, directory, vintage="finalised"):
        self.directory = directory
        self.vintage = vintage

    def __truediv__(self, filename):
        if self.vintage == "provisional":
            filename = filename.replace("scmd_final_", "scmd_provisional_", 1)
        return self.directory / filename


def scmd_entries(vintage, end):
    return [row for row in read_config("scmd_files")[vintage] if row["month"] <= end]


def scmd_inputs(root, vintage, end, *, fetch=False):
    raw = ScmdFiles(root / vintage, vintage)
    prefix = "final" if vintage == "finalised" else "provisional"
    for entry in scmd_entries(vintage, end):
        month = entry["month"]
        filename = f"scmd_{prefix}_{month}.csv"
        path = raw_csv_path(raw.directory, filename)
        if fetch:
            if not validate_file(path, entry):
                download_verified(raw.directory / (filename + ".gz"), entry)
        elif not validate_file(path, entry):
            raise ValueError(f"{vintage} SCMD {month} is missing or changed. Run scmd-routing fetch.")
    return raw


ASSET_PATHS = {
    "khan_notebook": "references/khan.ipynb",
    "chile_archive": "references/chile.zip",
    "chronos_config": "chronos-2/config.json",
    "chronos_weights": "chronos-2/model.safetensors",
}


def asset(root, config, name, *, fetch=False):
    path = root / ASSET_PATHS[name]
    entry = config["source_files"][name]
    if fetch:
        return download_verified(path, entry)
    if not validate_file(path, entry):
        raise ValueError(f"{name} is missing or changed. Run scmd-routing fetch.")
    return path
