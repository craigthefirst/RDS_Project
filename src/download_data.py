"""
Module for downloading and extracting the WSDM - KKBox's Music Recommendation Challenge dataset.

This script interacts with the Kaggle API to download the competition data
and unpacks the compressed 7z archives for downstream data analysis.
"""

import os
import sys
from pathlib import Path
import py7zr
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION_NAME = "kkbox-music-recommendation-challenge"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
EXTRACTED_DIR = DATA_DIR / "extracted"


def initialize_kaggle_api() -> KaggleApi:
    """Initialize and authenticate the Kaggle API client.

    Returns:
        KaggleApi: An authenticated Kaggle API client instance.

    Raises:
        RuntimeError: If authentication fails or credentials are missing.
    """
    try:
        api = KaggleApi()
        api.authenticate()
        print("Kaggle API authenticated successfully.")
        return api
    except Exception as exc:
        raise RuntimeError(
            f"Failed to authenticate Kaggle API. Ensure credentials or KAGGLE_API_TOKEN are set: {exc}"
        ) from exc


def download_competition_files(api: KaggleApi, download_dir: Path) -> list[Path]:
    """Download all files for the KKBox Music Recommendation Challenge.

    Args:
        api (KaggleApi): The authenticated Kaggle API client.
        download_dir (Path): The target directory to save downloaded archives.

    Returns:
        list[Path]: List of downloaded file paths.
    """
    download_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading competition files to: {download_dir}")

    # List files to check what exists
    file_list_resp = api.competition_list_files(COMPETITION_NAME)
    files = file_list_resp.files if hasattr(file_list_resp, "files") else []
    downloaded_paths = []

    for f in files:
        file_name = f.name
        dest_path = download_dir / file_name
        if dest_path.exists():
            print(f"File {file_name} already exists. Skipping download.")
        else:
            print(f"Downloading {file_name} ({f.total_bytes / (1024 * 1024):.2f} MB)...")
            api.competition_download_file(
                competition=COMPETITION_NAME,
                file_name=file_name,
                path=str(download_dir),
                force=False,
                quiet=False,
            )
        downloaded_paths.append(dest_path)

    print("All competition files downloaded successfully.")
    return downloaded_paths


def extract_7z_archive(archive_path: Path, output_dir: Path) -> Path:
    """Extract a single .7z archive file into the specified output directory.

    Args:
        archive_path (Path): Path to the .7z archive file.
        output_dir (Path): Directory where extracted contents should be placed.

    Returns:
        Path: Path to the output directory containing extracted files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_csv_name = archive_path.stem  # e.g., 'train.csv' from 'train.csv.7z'
    expected_extracted_file = output_dir / expected_csv_name

    if expected_extracted_file.exists():
        print(f"Extracted file {expected_extracted_file.name} already exists. Skipping extraction.")
        return expected_extracted_file

    print(f"Extracting {archive_path.name} to {output_dir}...")
    with py7zr.SevenZipFile(archive_path, mode="r") as z:
        z.extractall(path=output_dir)
    print(f"Extraction complete for {archive_path.name}.")
    return expected_extracted_file


def prepare_dataset(
    raw_dir: Path = RAW_DIR, extracted_dir: Path = EXTRACTED_DIR
) -> dict[str, Path]:
    """Download and extract all competition dataset files.

    Args:
        raw_dir (Path, optional): Directory where raw downloaded archives are saved.
        extracted_dir (Path, optional): Directory where uncompressed CSV files are stored.

    Returns:
        dict[str, Path]: Mapping of file names (without .7z) to extracted CSV paths.
    """
    api = initialize_kaggle_api()
    downloaded_files = download_competition_files(api, raw_dir)

    extracted_files = {}
    for archive in downloaded_files:
        if archive.name.endswith(".7z"):
            extracted_path = extract_7z_archive(archive, extracted_dir)
            extracted_files[archive.stem] = extracted_path

    print("\nDataset preparation finished:")
    for name, path in extracted_files.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  - {name}: {path} ({size_mb:.2f} MB)")

    return extracted_files


if __name__ == "__main__":
    prepare_dataset()

