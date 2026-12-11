#!/usr/bin/env python3
"""Download the NSL-KDD dataset (KDDTrain+/KDDTest+) and verify checksums.

The dataset is public. This script fetches the canonical CSV files and
checks their MD5 hashes against the values used in our experiments, so that
anyone reproducing the work trains on byte-identical data.
"""
import hashlib
import os
import urllib.request

FILES = {
    "data/KDDTrain.txt": (
        "https://raw.githubusercontent.com/HoaNP/NSL-KDD-DataSet/master/KDDTrain+.txt",
        "f5592a95d1d1428348dfa6ca9652a800",
    ),
    "data/KDDTest.txt": (
        "https://raw.githubusercontent.com/HoaNP/NSL-KDD-DataSet/master/KDDTest+.txt",
        "7c6d1b1af246690766394920d6b4c751",
    ),
}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs("data", exist_ok=True)
    for path, (url, expected) in FILES.items():
        if not os.path.exists(path):
            print(f"Downloading {url} -> {path}")
            urllib.request.urlretrieve(url, path)
        got = md5(path)
        status = "OK" if got == expected else "MISMATCH"
        print(f"{path}: md5={got} [{status}]")
        if got != expected:
            raise SystemExit(
                f"Checksum mismatch for {path}; expected {expected}, got {got}."
            )
    print("All files present and verified.")


if __name__ == "__main__":
    main()
