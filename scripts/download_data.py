"""Download MovieLens ml-latest-small into ./data (about 1 MB)."""

from pathlib import Path

from cinematch.data import download

if __name__ == "__main__":
    path = download(Path("data"))
    print(f"MovieLens ready in {path}")
