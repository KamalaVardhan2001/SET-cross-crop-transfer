import argparse, hashlib, json, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API = "https://data.mendeley.com/public-api/datasets"
DATASET, VERSION, FOLDER = "43d75vptz4", 3, "Compressed Data"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

def get_json(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def download(url, dest, checksum, size, tries=5):
    if dest.exists() and dest.stat().st_size == size and (not checksum or sha256(dest) == checksum):
        return "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for i in range(tries):
        try:
            h = hashlib.sha256()
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    f.write(chunk)
                    h.update(chunk)
            if checksum and h.hexdigest() != checksum:
                raise IOError("checksum mismatch")
            tmp.replace(dest)
            return "downloaded"
        except Exception as e:
            if i == tries - 1:
                tmp.unlink(missing_ok=True)
                return f"FAILED ({e})"
            time.sleep(3 * (i + 1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="java_plum_compressed", help="output folder")
    ap.add_argument("--zip", action="store_true", help="also create <out>.zip for uploading to Kaggle")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out)

    folders = get_json(f"{API}/{DATASET}/folders/{VERSION}")
    top = [f for f in folders if f.get("name") == FOLDER and not f.get("parent_id")]
    if not top:
        sys.exit(f"Folder '{FOLDER}' not found in dataset {DATASET} v{VERSION}")
    classes = [f for f in folders if f.get("parent_id") == top[0]["id"]]

    jobs = []
    for c in classes:
        files = get_json(f"{API}/{DATASET}/files?folder_id={c['id']}&version={VERSION}")
        if isinstance(files, dict):
            files = files.get("results", files.get("files", []))
        for fi in files:
            cd = fi.get("content_details", {})
            jobs.append((cd["download_url"], out / c["name"] / fi["filename"], cd.get("sha256_hash"), fi.get("size")))
        print(f"{c['name']:16s} {len(files):5d} files")
    total_mb = sum(j[3] or 0 for j in jobs) / 1e6
    print(f"Total: {len(jobs)} files, {total_mb:.0f} MB -> {out.resolve()}")

    counts, failed = {"downloaded": 0, "skipped": 0}, []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(download, *j): j for j in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res in counts:
                counts[res] += 1
            else:
                failed.append((futs[fut][1], res))
            if n % 50 == 0 or n == len(jobs):
                print(f"\r{n}/{len(jobs)} done", end="", flush=True)
    print(f"\nDownloaded {counts['downloaded']}, already present {counts['skipped']}, failed {len(failed)}")
    for p, why in failed:
        print("  ", p, why)
    if failed:
        sys.exit("Some files failed. Run the same command again to retry only those.")

    if args.zip:
        zpath = out.with_suffix(".zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(out.rglob("*")):
                if p.is_file() and not p.name.endswith(".part"):
                    z.write(p, Path(out.name) / p.relative_to(out))
        print(f"Zip for Kaggle: {zpath.resolve()} ({zpath.stat().st_size / 1e6:.0f} MB)")

if __name__ == "__main__":
    main()
