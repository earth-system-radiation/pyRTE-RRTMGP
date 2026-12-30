"""Data download utilities and file name enums (lists) for pyRTE-RRTMGP."""

import filecmp
import hashlib
import os
import platform
import tarfile
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from filelock import FileLock


class GasOpticsFiles(StrEnum):
    """Enumeration of default RRTMGP gas optics data files.

    This enum defines the available pre-configured gas optics data files that can be
    used with RRTMGP. The files contain absorption coefficients and other optical
    properties needed for radiative transfer calculations.
    """

    LW_G128 = "rrtmgp-gas-lw-g128.nc"
    """Longwave gas optics file with 128 g-points"""

    LW_G256 = "rrtmgp-gas-lw-g256.nc"
    """Longwave gas optics file with 256 g-points"""

    SW_G112 = "rrtmgp-gas-sw-g112.nc"
    """Shortwave gas optics file with 112 g-points"""

    SW_G224 = "rrtmgp-gas-sw-g224.nc"
    """Shortwave gas optics file with 224 g-points"""


class CloudOpticsFiles(StrEnum):
    """Enumeration of default RRTMGP cloud optics data files.

    This enum defines the available pre-configured cloud optics data files that can be
    used with RRTMGP. The files contain cloud optical properties needed for radiative
    transfer calculations.
    """

    LW_BND = "rrtmgp-clouds-lw-bnd.nc"
    """Longwave cloud optics file with band points"""

    LW_G128 = "rrtmgp-clouds-lw-g128.nc"
    """Longwave cloud optics file with 128 g-points"""

    LW_G256 = "rrtmgp-clouds-lw-g256.nc"
    """Longwave cloud optics file with 256 g-points"""

    SW_BND = "rrtmgp-clouds-sw-bnd.nc"
    """Shortwave cloud optics file with band points"""

    SW_G112 = "rrtmgp-clouds-sw-g112.nc"
    """Shortwave cloud optics file with 112 g-points"""

    SW_G224 = "rrtmgp-clouds-sw-g224.nc"
    """Shortwave cloud optics file with 224 g-points"""


class AerosolOpticsFiles(StrEnum):
    """Enumeration of default RRTMGP aerosol optics data files.

    This enum defines the available pre-configured aerosol optics data files that can be
    used with RRTMGP. The files contain aerosol optical properties needed for radiative
    transfer calculations.
    """

    LW_MERRA = "rrtmgp-aerosols-merra-lw.nc"
    SW_MERRA = "rrtmgp-aerosols-merra-sw.nc"


# URL of the file to download
REF: str = "v1.9"  # Can be a tag (e.g. "v1.8.2") or branch name (e.g. "main")
DATA_URL: str = (
    "https://github.com/earth-system-radiation/rrtmgp-data/archive/refs/"
    f"{'tags' if REF.startswith('v') else 'heads'}/{REF}.tar.gz"
)


def get_cache_dir() -> str:
    """Get the system-specific cache directory for pyrte_rrtmgp data.

    Returns:
        str: Path to the cache directory
    """
    # Determine the system cache folder
    if platform.system() == "Windows":
        cache_path = os.getenv("LOCALAPPDATA", "")
    elif platform.system() == "Darwin":
        cache_path = os.path.expanduser("~/Library/Caches")
    else:
        cache_path = os.getenv("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    cache_path = os.path.join(cache_path, "pyrte_rrtmgp")

    # Create the directory if it doesn't exist
    os.makedirs(cache_path, exist_ok=True)

    return cache_path


def download_rrtmgp_data() -> str:
    """Download and extract RRTMGP data files.

    Downloads the RRTMGP data files from GitHub if not already present in the cache,
    verifies the checksum, and extracts the contents.

    Returns:
        str: Path to the extracted data directory

    Raises:
        requests.exceptions.RequestException: If download fails
        tarfile.TarError: If extraction fails
    """
    cache_dir = Path(get_cache_dir())
    archive = cache_dir / f"{REF}.tar.gz"
    checksum_file = cache_dir / f"{archive.name}.sha256"
    data_dir = cache_dir / f"rrtmgp-data-{REF.removeprefix('v')}"
    marker = data_dir / ".pyrte-extracted.sha256"

    # A lock per release is shared by processes, not just by Python threads.
    with FileLock(str(archive) + ".lock"):
        checksum = _get_file_checksum(archive) if archive.is_file() else ""
        download = not checksum or (
            checksum_file.is_file() and checksum_file.read_text() != checksum
        )
        if not download and marker.is_file() and marker.read_text() == checksum:
            return str(data_dir)

        with TemporaryDirectory(dir=cache_dir) as temp:
            stage = Path(temp)
            source = archive
            if download:
                source = stage / archive.name
                with requests.get(DATA_URL, stream=True) as response:
                    response.raise_for_status()
                    with source.open("wb") as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                checksum = _get_file_checksum(source)

            with tarfile.open(source) as tar:
                tar.extractall(path=stage, filter="data")

            # Only complete extractions are made visible to subsequent callers.
            marker.unlink(missing_ok=True)
            _publish_extraction(stage / data_dir.name, data_dir)
            if download:
                source.replace(archive)
            (stage / checksum_file.name).write_text(checksum)
            (stage / checksum_file.name).replace(checksum_file)
            marker.write_text(checksum)
    return str(data_dir)


def _publish_extraction(staged: Path, target: Path) -> None:
    """Install a complete tree without truncating files in a legacy cache."""
    if not target.exists():
        staged.replace(target)
    elif staged.is_dir() and not staged.is_symlink():
        for member in staged.iterdir():
            _publish_extraction(member, target / member.name)
    elif not filecmp.cmp(staged, target, shallow=False):
        staged.replace(target)


def _get_file_checksum(filepath: Path) -> str:
    """Calculate the local archive's SHA256 checksum without buffering it in RAM."""
    with filepath.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
