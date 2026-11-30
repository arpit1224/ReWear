"""
DATASET ACCESS
==============
The Zenodo dataset is ONE 26.8 GB zip file (clothing_v3.zip). This module can read
files from it in three ways, all with the same interface (`.names()`, `.read(name)`):

* RemoteZipSource - reads individual files straight from Zenodo using HTTP "range"
  requests (downloads only the bytes of the files you ask for - no 27 GB download).
* LocalZipSource  - reads from clothing_v3.zip if you downloaded it.
* LocalDirSource  - reads from the extracted folder.

Inside the zip every garment has up to four files that share one timestamp ID:
    station1/jan2024/front_2024_01_15_09_12_33.jpg
    station1/jan2024/back_2024_01_15_09_12_33.jpg
    station1/jan2024/brand_2024_01_15_09_12_33.jpg   (sometimes missing)
    station1/jan2024/labels_2024_01_15_09_12_33.json
"""
import json
import re
import struct
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
import http.client
from pathlib import Path

ID_PATTERN = re.compile(r"(front|back|brand|labels)_(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})")


def parse_name(name):
    """'station1/jan2024/front_2024_01_15_09_12_33.jpg' -> ('front', '2024_01_15_09_12_33')"""
    m = ID_PATTERN.search(Path(name).name)
    return (m.group(1), m.group(2)) if m else (None, None)


def garment_id_from_filename(filename):
    """Garment ID = the timestamp shared by the front/back/labels files of one garment."""
    return parse_name(filename)[1]


# --------------------------------------------------------------------------- #
# Remote (HTTP range requests)
# --------------------------------------------------------------------------- #
class _HttpRangeFile:
    """A read-only, seekable 'file' whose bytes are fetched over HTTP on demand.
    Only used once, so Python's zipfile can read the zip's table of contents."""

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = _http_range(self.url, self.pos, self.pos + n - 1)
        self.pos += len(data)
        return data


_rate_lock = threading.Lock()
_last_request = [0.0]


def _http_range(url, start, end, min_interval=0.25, retries=8):
    """GET bytes start..end (inclusive). Politely spaced; backs off when Zenodo says 429."""
    for attempt in range(retries):
        chunks = []
        request_start = start
        try:
            while request_start <= end:
                with _rate_lock:
                    wait = _last_request[0] + min_interval - time.time()
                    if wait > 0:
                        time.sleep(wait)
                    _last_request[0] = time.time()
                req = urllib.request.Request(
                    url,
                    headers={
                        "Range": f"bytes={request_start}-{end}",
                        "User-Agent": "garment-condition-ai/1.0",
                    },
                )
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        chunk = r.read()
                except http.client.IncompleteRead as e:
                    chunk = e.partial
                chunks.append(chunk)
                request_start += len(chunk)
                if not chunk:
                    break
            if request_start > end:
                return b"".join(chunks)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                retry_after = e.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after and retry_after.isdigit() else 5 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep(5 * (attempt + 1))
                continue
            raise


class RemoteZipSource:
    def __init__(self, url, cache_dir):
        self.url = url
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        index_file = self.cache_dir / "zenodo_zip_index.json"
        if index_file.exists():
            self.index = json.loads(index_file.read_text())
        else:
            print("Reading the table of contents of the remote zip (about 13 MB, once only)...")
            size = self._remote_size()
            with zipfile.ZipFile(_HttpRangeFile(url, size)) as z:
                self.index = {i.filename: [i.header_offset, i.compress_size, i.compress_type]
                              for i in z.infolist() if not i.filename.endswith("/")}
            index_file.write_text(json.dumps(self.index))
            print(f"  {len(self.index):,} files listed; index cached at {index_file}")

    def _remote_size(self):
        # A 1-byte range request returns the total size in the Content-Range header.
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers["Content-Range"].split("/")[-1])

    def names(self):
        return list(self.index)

    def read(self, name):
        offset, csize, ctype = self.index[name]
        # Local file header = 30 bytes + file name + "extra" field, then the data.
        raw = _http_range(self.url, offset, offset + 30 + len(name.encode()) + 1024 + csize)
        sig, _, _, method, _, _, _, _, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", raw[:30])
        if sig != 0x04034B50:
            raise IOError(f"Corrupt zip entry header for {name}")
        data = raw[30 + nlen + xlen: 30 + nlen + xlen + csize]
        if method == 8:            # deflate-compressed
            return zlib.decompress(data, -15)
        if method == 0:            # stored
            return data
        raise IOError(f"Unsupported compression method {method} for {name}")


# --------------------------------------------------------------------------- #
# Local sources
# --------------------------------------------------------------------------- #
class LocalZipSource:
    def __init__(self, zip_path):
        self.zip = zipfile.ZipFile(zip_path)
        self._lock = threading.Lock()

    def names(self):
        return [n for n in self.zip.namelist() if not n.endswith("/")]

    def read(self, name):
        with self._lock:
            return self.zip.read(name)


class LocalDirSource:
    def __init__(self, root):
        self.root = Path(root)

    def names(self):
        return [p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()]

    def read(self, name):
        return (self.root / name).read_bytes()


def open_source(local=None, url=None, cache_dir="data"):
    """local=None -> remote Zenodo; local=path/to/clothing_v3.zip or extracted folder."""
    if local:
        p = Path(local)
        if p.is_dir():
            return LocalDirSource(p)
        if p.suffix.lower() == ".zip":
            return LocalZipSource(p)
        raise ValueError(f"{p} is neither a folder nor a .zip file")
    return RemoteZipSource(url, cache_dir)


# --------------------------------------------------------------------------- #
# Understanding the label JSON files
# --------------------------------------------------------------------------- #
# The damage notes are often written in Swedish by the sorters.
SWEDISH_GLOSSARY = {
    "hål": "hole", "fläck": "stain", "fläckar": "stains", "smuts": "dirt", "smutsig": "dirty",
    "smutsigt": "dirty", "svett": "sweat", "söm": "seam", "ärm": "sleeve", "krage": "collar",
    "slitet": "worn", "slitage": "wear", "trasig": "broken", "nopprigt": "pilled", "gult": "yellow",
    "ben": "leg", "halsen": "neck", "innertyg": "lining", "dragkedja": "zipper", "lite": "slightly",
    "små": "small", "stor": "large", "väldigt": "very", "på": "on", "vid": "at", "och": "and",
    "ärmsluten": "cuffs", "ärmar": "sleeves", "framsida": "front", "baksida": "back", "fram": "front",
    "bak": "back", "rygg": "back", "nere": "lower", "uppe": "upper", "kant": "edge", "riva": "tear",
    "reva": "tear", "revor": "tears", "missfärgning": "discolouration", "blekt": "bleached",
    "flera": "several", "i": "in", "knä": "knee", "knäna": "knees", "ficka": "pocket", "midja": "waist",
    "axel": "shoulder", "rygg": "back", "foder": "lining", "luva": "hood", "mudd": "cuff", "fållen": "hem",
    "fåll": "hem", "färg": "colour", "fett": "grease", "blod": "blood", "bläck": "ink", "mögel": "mould",
}


def translate_damage_text(text):
    words = re.findall(r"\w+|\W+", text or "")
    return "".join(SWEDISH_GLOSSARY.get(w.lower(), w) for w in words).strip()


def _severity(value):
    """Normalise 'None'/'Minor'/'Major' and the older 'Yes'/'No' values."""
    v = str(value).strip() if value is not None else ""
    if v in ("Minor", "Major"):
        return v
    if v == "Yes":
        return "Yes (severity unknown)"
    if v in ("None", "No"):
        return "None"
    return "Not recorded"  # e.g. 'holes' did not exist before Nov 2022


def summarise_labels(label_json):
    """Pull the damage-related fields out of one labels_*.json dict."""
    d = label_json
    hints = []
    for suffix in ("", "2", "3"):
        loc = str(d.get(f"damage{suffix}loc", "None")).strip()
        txt = str(d.get(f"damage{suffix}", "")).strip()
        if loc not in ("None", "") or txt:
            hints.append({
                "view": d.get(f"damage{suffix}image", ""),
                "location": loc if loc not in ("None", "") else "unspecified",
                "note": txt,
                "note_english": translate_damage_text(txt),
            })
    return {
        "stains": _severity(d.get("stains")),
        "holes": _severity(d.get("holes")),
        "style_holes": bool(d.get("styleholes", False)),   # intentional holes, e.g. ripped jeans
        "condition": d.get("condition"),
        "type": d.get("type"),
        "colors": ", ".join(d.get("colors") or []),
        "hints": hints,
    }
