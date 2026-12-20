import os, sys, json, time, random, hashlib, io, math, warnings, glob, platform, shutil
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np, pandas as pd
from PIL import Image, ImageOps
warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None

def _env_list(name, default):
    v = os.environ.get(name)
    return [x.strip() for x in v.split(",") if x.strip()] if v else default

ON_KAGGLE = os.path.exists("/kaggle/input")
IN_NOTEBOOK = "ipykernel" in sys.modules
SMOKE = os.environ.get("SET_SMOKE") == "1"

DATA = Path("/kaggle/input") if ON_KAGGLE else Path(os.environ.get("SET_DATA", "./data")).expanduser()
OUT = Path("/kaggle/working/SET_v2") if ON_KAGGLE else Path(os.environ.get("SET_OUT", "./SET_v2_out")).expanduser()

MANGO_ROOT = os.environ.get("MANGO_ROOT")
JAVA_PATH = os.environ.get("JAVA_PATH")
LYCHEE_ROOT = os.environ.get("LYCHEE_ROOT")
APPLE_CSV = os.environ.get("APPLE_CSV")

STAGE = os.environ.get("SET_STAGE", "audit")
CHUNK = os.environ.get("SET_CHUNK", "auto")
TIME_BUDGET_H = float(os.environ.get("SET_BUDGET_H", 10.0))
T_START = time.time()
RUN_MODELS = _env_list("SET_MODELS", ["efficientnet_b0", "resnet50", "mobilenet_v3_large", "vit_b_16", "maxvit_t"])

MODELS = ["efficientnet_b0", "resnet50", "mobilenet_v3_large", "vit_b_16"]
HYBRID_MODELS = ["maxvit_t"]
HYBRID_FRACS = [0.25, 1.00]
ALL_MODELS = MODELS + HYBRID_MODELS
SEEDS = [17, 42, 2026]
TARGETS = ["java", "lychee"]
SOURCES = ["mango", "apple"]
CONTROL_FRACS = [0.10, 0.25, 1.00]
APPLE_CLASSES = ["healthy", "scab", "rust", "frog_eye_leaf_spot", "powdery_mildew", "complex"]
APPLE_PER_CLASS = 20 if SMOKE else 600
DINO_MODEL = "dinov2_vitb14"
FRACS = [0.10, 0.25, 0.50, 1.00]
CV_FOLDS, CV_SEED = 5, 17
CAM_SEED, CAM_FRACS = 17, [0.25, 1.00]
SPLIT_SEED = 314159
IMG, CACHE = 224, 256
EFF_BATCH, EPOCHS, PATIENCE, WARMUP_EPOCHS = 32, 30, 5, 1
LR_BACKBONE, LR_HEAD, WD = 1e-4, 1e-3, 1e-4
SSCD_URL = os.environ.get("SSCD_URL", "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt")
SSCD_GRID = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
SSCD_SURE = 0.90
RN_GRID = [0.93, 0.94, 0.95, 0.96, 0.965, 0.97, 0.975, 0.98, 0.985, 0.99, 0.995]
RN_SURE = 0.98
COS_GRID, SURE = SSCD_GRID, SSCD_SURE
XLABEL_MAX = 0.02
MAX_COMP_FRAC = 0.12
PHASH_STRICT = 2
KNN = 15

if SMOKE:
    SEEDS, FRACS, CV_FOLDS, EPOCHS, PATIENCE = [17], [0.5, 1.0], 2, 1, 1

def restore_previous():
    if not ON_KAGGLE: return
    if STAGE == "audit": return
    found = sorted({Path(r) for r, dirs, _ in os.walk("/kaggle/input", followlinks=True) if "manifests" in dirs})
    for src in found:
        if src.resolve() == OUT.resolve(): continue
        n = 0
        for f in src.rglob("*"):
            if f.is_file():
                dst = OUT / f.relative_to(src)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst); n += 1
        print(f"restored {n} files from earlier output {src}")
    if not found and STAGE == "train":
        print("No earlier output with a manifests/ folder found under /kaggle/input. Inputs attached:")
        for r, dirs, files in os.walk("/kaggle/input", followlinks=True):
            depth = Path(r).relative_to("/kaggle/input").parts
            if len(depth) <= 4:
                print("   ", r, f"({len(files)} files)")
            if len(depth) >= 4:
                dirs[:] = []

OUT.mkdir(parents=True, exist_ok=True)
restore_previous()
if STAGE == "train" and not (OUT / "manifests" / "lychee.csv").exists():
    if not ON_KAGGLE:
        raise SystemExit(f"STOP: no audit output in {OUT}. Set SET_OUT to the SET_v2 folder that contains manifests/ "
                         "(e.g. the unzipped Kaggle audit output), or run with SET_STAGE=all to audit here first.")
    raise SystemExit("STOP: the audit output was not found, so training cannot start (nothing was downloaded, no GPU time "
                     "used). Fix: in set_v2_audit, Save Version -> Quick Save with Advanced Settings -> 'Always save output', "
                     "check its Output tab shows SET_v2/manifests, then in this notebook Add Input -> Your Work -> "
                     "Notebooks -> set_v2_audit and commit again.")
for d in ["audit", "manifests", "cache", "emb", "runs", "preds", "ckpt", "logs", "tables", "figures"]:
    (OUT / d).mkdir(parents=True, exist_ok=True)

import torch, torchvision
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type != "cuda" and not SMOKE:
    raise RuntimeError("No CUDA GPU found. Check the torch install (step 1 of Local setup) or enable the Kaggle GPU.")
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1024**3 if DEVICE.type == "cuda" else 0
USE_AMP = DEVICE.type == "cuda"
MICRO = {m: EFF_BATCH for m in ALL_MODELS}
if VRAM_GB and VRAM_GB < 10:
    MICRO["vit_b_16"] = 8
    MICRO["resnet50"] = 16
    MICRO["maxvit_t"] = 8
NUM_WORKERS = 0 if (os.name == "nt" or SMOKE) else 2
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

print(f"Kaggle={ON_KAGGLE} device={DEVICE} {torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else ''} "
      f"VRAM={VRAM_GB:.1f}GB torch={torch.__version__} tv={torchvision.__version__}")
print("DATA:", DATA, "| OUT:", OUT, "| CHUNK:", CHUNK, "| models:", RUN_MODELS, "| micro-batches:", MICRO)

DOWNLOAD = os.environ.get("SET_DOWNLOAD", "1") == "1" and not SMOKE
DL_DIR = Path("/tmp/set_data") if ON_KAGGLE else Path(os.environ.get("SET_DL", "./downloads")).expanduser()
MENDELEY = "https://data.mendeley.com/public-api/datasets"
JAVA_DS, JAVA_VER, JAVA_FOLDER = "43d75vptz4", 3, "Compressed Data"
LYCHEE_DS, LYCHEE_VER, LYCHEE_FILE = "c3n2tc6jf4", 1, "Processed Image.zip"

def _get_json(url, tries=5):
    import urllib.request
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))

def _download(url, dest, sha256=None, size=None, tries=5):
    import urllib.request
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(tries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            h = hashlib.sha256()
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk); h.update(chunk)
            if sha256 and h.hexdigest() != sha256:
                raise IOError("checksum mismatch")
            tmp.rename(dest)
            return True
        except Exception as e:
            if i == tries - 1:
                print("  FAILED", dest.name, e)
                return False
            time.sleep(3 * (i + 1))

def _files(ds, ver, folder_id):
    js = _get_json(f"{MENDELEY}/{ds}/files?folder_id={folder_id}&version={ver}")
    return js if isinstance(js, list) else js.get("results", js.get("files", []))

def download_java():
    root = DL_DIR / "java_plum_mendeley"
    folders = _get_json(f"{MENDELEY}/{JAVA_DS}/folders/{JAVA_VER}")
    top = [f for f in folders if f.get("name") == JAVA_FOLDER and not f.get("parent_id")]
    assert top, f"folder '{JAVA_FOLDER}' not found in Mendeley dataset {JAVA_DS}"
    classes = [f for f in folders if f.get("parent_id") == top[0]["id"]]
    jobs = []
    for c in classes:
        for fi in _files(JAVA_DS, JAVA_VER, c["id"]):
            cd = fi.get("content_details", {})
            jobs.append((cd["download_url"], root / c["name"] / fi["filename"], cd.get("sha256_hash"), fi.get("size")))
    print(f"  Java Plum: {len(jobs)} files in {len(classes)} classes "
          + str({c['name']: sum(1 for j in jobs if j[1].parent.name == c['name']) for c in classes}))
    from concurrent.futures import ThreadPoolExecutor
    if not _download(*jobs[0][:2], tries=2):
        raise RuntimeError("Mendeley refused the file download (HTTP 403?). Add Java Plum as a Kaggle input instead.")
    with ThreadPoolExecutor(16) as ex:
        ok = list(ex.map(lambda j: _download(*j), jobs))
    print(f"  Java Plum: {sum(ok)}/{len(jobs)} downloaded -> {root}")
    return root

def download_lychee():
    import zipfile
    root = DL_DIR / "lychee_mendeley"
    meta = _get_json(f"{MENDELEY}/{LYCHEE_DS}")
    fi = [f for f in meta.get("files", []) if f.get("filename") == LYCHEE_FILE]
    assert fi, f"'{LYCHEE_FILE}' not found in Mendeley dataset {LYCHEE_DS}"
    fi = fi[0]; cd = fi.get("content_details", {})
    url = cd.get("download_url") or fi.get("download_url") or \
        f"https://data.mendeley.com/public-files/datasets/{LYCHEE_DS}/files/{fi['id']}/file_downloaded"
    z = DL_DIR / LYCHEE_FILE
    print(f"  Lychee: downloading {LYCHEE_FILE} ({fi.get('size', 0) / 1e6:.0f} MB)")
    if _download(url, z, cd.get("sha256_hash"), fi.get("size")):
        if not (root / ".done").exists():
            with zipfile.ZipFile(z) as zf:
                zf.extractall(root)
            (root / ".done").touch()
        print(f"  Lychee: extracted -> {root}")
    return root

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def _class_dirs(d):
    try:
        subs = [s for s in d.iterdir() if s.is_dir() and not s.name.startswith(".")]
    except (PermissionError, OSError):
        return []
    return [s for s in subs if any(f.suffix.lower() in EXTS for f in list(s.rglob("*"))[:200])]

def _n_images(p):
    return sum(1 for f in p.rglob("*") if f.suffix.lower() in EXTS)

CLASS_HINTS = {"mango": ["gallmidge", "cuttingweevil", "bacterialcanker"],
               "litchi": ["insecthole", "curlyleaf", "yellowmosaic", "anthrax"],
               "java": ["brownblight", "bacterialspot"]}

def find_class_root(base, keywords, must_contain):
    cands = []
    for root, dirs, _ in os.walk(base):
        p = Path(root)
        if len(p.relative_to(base).parts) > 7:
            dirs[:] = []
            continue
        low = str(p).lower()
        names = [d.lower() for d in dirs]
        normed = ["".join(ch for ch in n if ch.isalnum()) for n in names]
        hints = CLASS_HINTS.get(keywords[0], [])
        if not any(k in low for k in keywords) and not any(h in n for h in hints for n in normed):
            continue
        if len(dirs) >= 3 and len(_class_dirs(p)) >= 3:
            cands.append((any(must_contain in n for n in names), _n_images(p), p))
            dirs[:] = []
    if not cands:
        return None
    cands.sort(key=lambda t: (not t[0], -t[1]))
    if len(cands) > 1:
        print(f"  several candidate folders for {keywords[0]}:")
        for h, n, p in cands:
            print(f"    {n:6d} images  {'healthy class ' if h else 'no healthy class'}  {p}")
        print("  -> using the first; set the path explicitly in the config cell to override.")
    return cands[0][2]

def _find_any(keywords, must_contain, bases):
    for base in bases:
        if base.exists():
            r = find_class_root(base, keywords, must_contain)
            if r is not None:
                return r
    return None

def _java_parquet(base):
    if not base.exists():
        return None
    pq = [p for p in base.rglob("*.parquet") if "java" in str(p).lower() or "plum" in str(p).lower()]
    return pq[0] if pq else None

def _apple_csv(base):
    if not base.exists():
        return None
    for pat in ["train.csv", "*/train.csv", "*/*/train.csv"]:
        for c in base.glob(pat):
            try:
                cols = pd.read_csv(c, nrows=1).columns
            except Exception:
                continue
            if {"image", "labels"} <= set(cols) and (c.parent / "train_images").exists():
                return c
    return None

def locate(bases):
    m = Path(MANGO_ROOT) if MANGO_ROOT else _find_any(["mango"], "healthy", bases)
    l = Path(LYCHEE_ROOT) if LYCHEE_ROOT else _find_any(["litchi", "lychee"], "healthy", bases)
    if JAVA_PATH:
        j = Path(JAVA_PATH)
    else:
        j = None
        for base in bases:
            j = _java_parquet(base) or _find_any(["java", "plum", "jamun"], "healthy", [base])
            if j is not None:
                break
    a = Path(APPLE_CSV) if APPLE_CSV else None
    for base in ([] if a else bases):
        a = _apple_csv(base)
        if a is not None:
            break
    return {"mango": m, "java": j, "lychee": l, "apple": a}

EXPECTED_RAW = {"mango": 4000, "lychee": 4001}

SRC = locate([DATA])
_missing = [k for k, v in SRC.items() if v is None and k in ("java", "lychee")]
if _missing and DOWNLOAD and not (STAGE == "train" and (OUT / "manifests" / "lychee.csv").exists()):
    print("Not found in inputs:", _missing, "-> downloading from Mendeley Data (Internet must be ON)")
    for name, fn in [("java", download_java), ("lychee", download_lychee)]:
        if name in _missing:
            try:
                fn()
            except Exception as e:
                print(f"  {name}: download failed ({e}). Turn Internet ON, or add the dataset as a Kaggle input.")
    found = locate([DL_DIR])
    for k in _missing:
        SRC[k] = found[k]
for k, v in SRC.items():
    print(f"  {k:7s} source: {'input' if v is not None and str(v).startswith(str(DATA)) else 'download' if v is not None else 'MISSING'}")
for k, v in SRC.items():
    n = "" if v is None or str(v).endswith((".parquet", ".csv")) else f"  ({_n_images(v)} images)"
    print(f"{k:7s}", "MISSING" if v is None else v, n)
    if k in EXPECTED_RAW and not SMOKE and v is not None and not str(v).endswith((".parquet", ".csv")):
        if _n_images(v) < 0.9 * EXPECTED_RAW[k]:
            print(f"  WARNING: expected about {EXPECTED_RAW[k]} {k} images. The folder may be split into "
                  f"train/test parts; set the path to the folder that holds ALL class folders.")
if any(SRC[k] is None for k in ["mango", "java", "lychee"]):
    print("\nSet MANGO_ROOT / JAVA_PATH / LYCHEE_ROOT explicitly in the config cell for any MISSING dataset.")
if SRC["apple"] is None and not (OUT / "manifests" / "apple.csv").exists():
    print("\nApple (control source) not found: add the competition data 'plant-pathology-2021-fgvc8' as an input "
          "(accept its rules first). Without it the apple control runs are skipped; everything else still works.")
AUDIT_DS = [d for d in ["mango", "java", "lychee", "apple"] if SRC.get(d) is not None or
            (STAGE == "train" and (OUT / "manifests" / f"{d}.csv").exists())]

def norm_label(s):
    return str(s).strip().replace(" ", "_")

def scan_folders(root, ds):
    rows = []
    for c in sorted(_class_dirs(Path(root)), key=lambda p: p.name):
        for f in sorted(c.rglob("*")):
            if f.is_file() and f.suffix.lower() in EXTS:
                rows.append({"ds": ds, "rel": f.relative_to(root).as_posix(), "label": norm_label(c.name)})
    return pd.DataFrame(rows)

JAVA_CLASSES = ["Bacterial_Spot", "Brown_Blight", "Dry", "Healthy", "Powdery_Mildew", "Sooty_Mold"]
_PARQUET = {}

def _norm_cls(x):
    return "".join(ch for ch in str(x).lower() if ch.isalnum())

def load_java_parquet(path):
    import pyarrow.parquet as pq
    tbl = pq.read_table(path)
    d = tbl.to_pandas()
    d["img_bytes"] = d.image.map(lambda x: x.get("bytes") if isinstance(x, dict) else None)
    d["img_path"] = d.image.map(lambda x: x.get("path") if isinstance(x, dict) else None).fillna("").astype(str)
    if d.img_bytes.isna().any():
        raise RuntimeError(f"{d.img_bytes.isna().sum()} parquet rows have no image bytes")
    lab_col = "label" if "label" in d.columns else [c for c in d.columns if "label" in c.lower()][0]
    canon = {_norm_cls(c): c for c in JAVA_CLASSES}
    names = None
    meta = (tbl.schema.metadata or {}).get(b"huggingface")
    if meta:
        try:
            feats = json.loads(meta)["info"]["features"]
            names = feats.get(lab_col, {}).get("names")
        except Exception:
            names = None
    mapping = {}
    if d[lab_col].dtype == object:
        mapping = {v: canon.get(_norm_cls(v), str(v)) for v in d[lab_col].unique()}
    elif names:
        mapping = {i: canon.get(_norm_cls(n), n) for i, n in enumerate(names)}
    else:
        for c in JAVA_CLASSES:
            ids = d.loc[d.img_path.map(_norm_cls).str.contains(_norm_cls(c), regex=False), lab_col].dropna().unique().tolist()
            if len(ids) == 1:
                mapping[int(ids[0])] = c
    labels = [mapping.get(x if d[lab_col].dtype == object else int(x)) for x in d[lab_col]]
    if any(l is None for l in labels) or len(set(labels)) != (len(set(labels)) if SMOKE else 6):
        raise RuntimeError(f"Could not map Java Plum labels: {mapping}. Set JAVA_PATH to an image folder instead.")
    print(f"  Java Plum parquet: {len(d)} images, classes {dict(Counter(labels))}")
    _PARQUET[str(path)] = d.img_bytes.tolist()
    return pd.DataFrame({"ds": "java", "rel": [f"row:{i}" for i in range(len(d))], "label": labels})

def load_apple_csv(path):
    d = pd.read_csv(path)
    d = d[d.labels.isin(APPLE_CLASSES)]
    d = pd.concat([g.sample(min(len(g), APPLE_PER_CLASS), random_state=SPLIT_SEED)
                   for _, g in d.groupby("labels")]).sort_values("image")
    print(f"  Apple (Plant Pathology 2021): {len(d)} images sampled, classes {d.labels.value_counts().to_dict()}")
    return pd.DataFrame({"ds": "apple", "rel": ["train_images/" + x for x in d.image], "label": d.labels.values})

def raw_df(ds):
    p = SRC[ds]
    if ds == "apple":
        return load_apple_csv(p)
    if ds == "java" and str(p).endswith(".parquet"):
        return load_java_parquet(p)
    return scan_folders(p, ds)

def open_raw(ds, rel):
    p = SRC[ds]
    if rel.startswith("row:"):
        if str(p) not in _PARQUET:
            load_java_parquet(p)
        return Image.open(io.BytesIO(_PARQUET[str(p)][int(rel[4:])]))
    if str(p).endswith(".csv"):
        return Image.open(Path(p).parent / rel)
    return Image.open(Path(p) / rel)

APPLE_NOTE = ("Plant Pathology 2021 images (cache/apple, private_apple/) may be used for non-commercial academic research "
              "only and must NOT be redistributed (competition rules, section 7). Keep this notebook output private; "
              "publish only manifests/apple.csv (image file names), tables and figures.")

def cache_path(ds, uid):
    return OUT / "cache" / ds / f"{uid}.jpg"

def ensure_cached(ds, rel, uid):
    cp = cache_path(ds, uid)
    if not cp.exists():
        cp.parent.mkdir(parents=True, exist_ok=True)
        _decode(ds, rel).resize((CACHE, CACHE), Image.BICUBIC).save(cp, quality=95)
    return cp

EVAL_TF = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(),
                              transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
CROP_TF = transforms.Compose([transforms.CenterCrop(int(CACHE * 0.6)), transforms.Resize((IMG, IMG)), transforms.ToTensor(),
                              transforms.Normalize((.485, .456, .406), (.229, .224, .225))])

class PathDS(Dataset):
    def __init__(self, paths, tf): self.p, self.tf = list(paths), tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert("RGB"))

_EMB_MODEL = {}
def embedder(kind="resnet50"):
    if kind not in _EMB_MODEL:
        if kind == "resnet50":
            m = models.resnet50(weights=None if SMOKE else models.ResNet50_Weights.IMAGENET1K_V2)
            m.fc = nn.Identity()
        elif kind == "dinov2":
            try:
                m = torch.hub.load("facebookresearch/dinov2", DINO_MODEL)
            except Exception as e:
                import timm
                print("  torch.hub DINOv2 failed, trying timm:", str(e)[:80])
                m = timm.create_model({"dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
                                       "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m"}[DINO_MODEL],
                                      pretrained=True, num_classes=0, img_size=IMG)
        _EMB_MODEL[kind] = m.eval().to(DEVICE)
    return _EMB_MODEL[kind]

@torch.no_grad()
def embed(paths, kind="resnet50", crop=False, bs=64):
    m = embedder(kind)
    dl = DataLoader(PathDS(paths, CROP_TF if crop else EVAL_TF), batch_size=bs, num_workers=NUM_WORKERS)
    out = []
    for x in dl:
        with torch.autocast("cuda", enabled=USE_AMP):
            out.append(m(x.to(DEVICE)).float().cpu())
    e = torch.cat(out).numpy()
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)

_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)
def popcount64(x):
    x = np.ascontiguousarray(x, dtype=np.uint64)
    return _POP[x.view(np.uint8)].reshape(x.shape + (8,)).sum(-1)

def dihedral(im):
    out = []
    for flip in (False, True):
        b = ImageOps.mirror(im) if flip else im
        for k in range(4):
            out.append(b.rotate(90 * k, expand=True))
    return out

def phash8(path):
    import imagehash
    im = Image.open(path).convert("RGB")
    return np.array([int(str(imagehash.phash(v)), 16) for v in dihedral(im)], dtype=np.uint64)

class UF:
    def __init__(self, n): self.p = list(range(n))
    def f(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def u(self, a, b):
        a, b = self.f(a), self.f(b)
        if a != b: self.p[b] = a

def _decode(ds, rel):
    im = open_raw(ds, rel)
    if getattr(im, "format", None) == "JPEG":
        im.draft("RGB", (1024, 1024))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if min(im.size) < 32:
        raise ValueError("smaller than 32 px")
    return im

def _hash_and_cache(ds, rel):
    im = _decode(ds, rel)
    small = im.resize((CACHE, CACHE), Image.BICUBIC)
    uid = hashlib.sha256(small.tobytes()).hexdigest()
    cp = cache_path(ds, uid)
    if not cp.exists():
        cp.parent.mkdir(parents=True, exist_ok=True); small.save(cp, quality=95)
    return uid

_SSCD = {}
def load_sscd():
    if "m" not in _SSCD:
        try:
            if SMOKE and not os.path.exists(SSCD_URL):
                raise RuntimeError("smoke test: no SSCD")
            p = SSCD_URL
            if p.startswith("http"):
                p = DL_DIR / "sscd_disc_mixup.torchscript.pt"; p.parent.mkdir(parents=True, exist_ok=True)
                if not p.exists():
                    torch.hub.download_url_to_file(SSCD_URL, str(p))
            _SSCD["m"] = torch.jit.load(str(p), map_location=DEVICE).eval()
            print("  copy detector: SSCD (sscd_disc_mixup)")
        except Exception as e:
            print(f"  SSCD unavailable ({str(e)[:120]}); using the ResNet50 fallback. Turn Internet ON to use SSCD.")
            _SSCD["m"] = None
    return _SSCD["m"]

SSCD_TF = transforms.Compose([transforms.Resize((288, 288)), transforms.ToTensor(),
                              transforms.Normalize((.485, .456, .406), (.229, .224, .225))])

@torch.no_grad()
def copy_descriptors(paths, bs=32):
    global COS_GRID, SURE
    m = load_sscd()
    if m is None and SMOKE:
        def th(im):
            v = np.asarray(im.resize((16, 16)), np.float32).ravel(); v = v - v.mean()
            return v / (np.linalg.norm(v) + 1e-8)
        X = np.stack([np.mean([th(v) for v in dihedral(Image.open(p).convert("RGB"))], 0) for p in paths])
        X = X - X.mean(0); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        COS_GRID, SURE = RN_GRID, RN_SURE
        R = np.repeat(X[:, None], 8, 1).astype(np.float32); LAST_RAW["D"] = R.astype(np.float16)
        return R, "thumbnail (smoke test)"
    net = m if m is not None else embedder("resnet50")
    dl = DataLoader(PathDS(paths, SSCD_TF if m is not None else EVAL_TF), batch_size=bs, num_workers=NUM_WORKERS)
    out = []
    for x in dl:
        x = x.to(DEVICE); views = []
        with torch.autocast("cuda", enabled=USE_AMP):
            for flip in (False, True):
                xf = x.flip(-1) if flip else x
                for k in range(4):
                    f = net(torch.rot90(xf, k, dims=(-2, -1))).float()
                    views.append(f / f.norm(dim=1, keepdim=True))
        out.append(torch.stack(views, 1).cpu())
    D = torch.cat(out).numpy()
    LAST_RAW["D"] = D.astype(np.float16)
    if m is not None:
        D = D - D[:, 0].mean(0)
        D /= np.linalg.norm(D, axis=2, keepdims=True) + 1e-8
        COS_GRID, SURE = SSCD_GRID, SSCD_SURE
        return D.astype(np.float32), "SSCD"
    A = D.mean(1); A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-8
    COS_GRID, SURE = RN_GRID, RN_SURE
    return np.repeat(A[:, None], 8, 1).astype(np.float32), "ResNet50 (fallback)"

LAST_RAW, COPY_METHOD = {}, {}

def centre(D, mu):
    D = D - mu
    return D / (np.linalg.norm(D, axis=2, keepdims=True) + 1e-8)

def pair_sim(Da, Db):
    return np.max(np.einsum("id,jvd->ijv", Da[:, 0], Db), axis=2)

def knn_pairs(D, k=KNN):
    pairs = {}; floor = COS_GRID[0]
    for s0 in range(0, len(D), 256):
        S = pair_sim(D[s0:s0 + 256], D)
        for r in range(S.shape[0]):
            S[r, s0 + r] = -1
        idx = np.argpartition(-S, min(k, S.shape[1] - 1), axis=1)[:, :k]
        for r in range(S.shape[0]):
            for j in idx[r]:
                c = float(S[r, j])
                if c >= floor:
                    a, b = sorted((s0 + r, int(j)))
                    pairs[(a, b)] = max(c, pairs.get((a, b), -1))
    return pairs

def phash_dist(H, a, b):
    return popcount64(H[a, 0] ^ H[b]).min(-1) if np.ndim(a) == 0 else popcount64(H[a][:, :1] ^ H[b]).min(-1)

def components(n, edges):
    par = list(range(n))
    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in edges:
        ra, rb = f(a), f(b)
        if ra != rb: par[rb] = ra
    return np.array([f(i) for i in range(n)])

def calibrate(P, labels):
    labels = np.asarray(labels); csize = pd.Series(labels).value_counts()
    rows = []
    for thr in COS_GRID:
        q = P[P.cos >= thr]
        g = components(len(labels), q[q.same][["i", "j"]].itertuples(index=False))
        comp = pd.DataFrame({"g": g, "l": labels}).groupby(["l", "g"]).size()
        worst = max(comp.loc[l].max() / max(csize[l], 10 / MAX_COMP_FRAC) for l in csize.index)
        rows.append({"thr": thr, "same_label_pairs": int(q.same.sum()), "cross_label_pairs": int((~q.same).sum()),
                     "largest_group": int(comp.max()), "largest_group_share_of_class": round(float(worst), 3)})
    C = pd.DataFrame(rows)
    C["ok"] = (C.cross_label_pairs <= XLABEL_MAX * C.same_label_pairs.clip(lower=1)) & (C.largest_group_share_of_class <= MAX_COMP_FRAC)
    return (float(C[C.ok].thr.iloc[0]) if C.ok.any() else COS_GRID[-1]), C

def audit_dataset(ds):
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    raw = raw_df(ds)
    def work(rel):
        try:
            return _hash_and_cache(ds, rel), None
        except Exception as e:
            return None, str(e)[:200]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(work, raw.rel))
    raw["uid"] = [u for u, _ in res]
    bad = raw[raw.uid.isna()].assign(reason=[e for u, e in res if u is None])
    d = raw[raw.uid.notna()].copy()
    print(f"  {ds}: decoded and cached {len(d)} images in {time.time() - t0:.0f}s")
    nlab = d.groupby("uid").label.nunique()
    exact_conflict = d[d.uid.isin(nlab[nlab > 1].index)]
    exact = d[d.duplicated("uid", keep="first") & ~d.uid.isin(exact_conflict.uid)]
    d = d[~d.uid.isin(exact_conflict.uid)].drop_duplicates("uid", keep="first").reset_index(drop=True)
    paths = [cache_path(ds, u) for u in d.uid]
    with ThreadPoolExecutor(8) as ex:
        H = np.stack(list(ex.map(phash8, paths)))
    D, method = copy_descriptors(paths); COPY_METHOD["m"] = method
    np.save(OUT / "emb" / f"{ds}_copy.npy", D.astype(np.float16)); np.save(OUT / "emb" / f"{ds}_copy_raw.npy", LAST_RAW["D"]); np.save(OUT / "emb" / f"{ds}_phash.npy", H)
    np.save(OUT / "emb" / f"{ds}_resnet50.npy", embed(paths))
    pairs = knn_pairs(D)
    P = pd.DataFrame([(a, b, c) for (a, b), c in pairs.items()], columns=["i", "j", "cos"])
    if len(P):
        P["phash"] = phash_dist(H, P.i.values, P.j.values)
        P["same"] = d.label.values[P.i.values] == d.label.values[P.j.values]
    else:
        P = pd.DataFrame(columns=["i", "j", "cos", "phash", "same"])
    thr, calib = calibrate(P, d.label.values) if len(P) else (COS_GRID[-1], pd.DataFrame())
    calib.to_csv(OUT / "audit" / f"{ds}_threshold_calibration.csv", index=False)
    P["dup"] = P.same & (P.cos >= thr)
    P["conflict"] = ~P.same & (P.cos >= SURE)
    conflict_idx = set(P[P.conflict].i) | set(P[P.conflict].j)
    g = components(len(d), P[P.dup][["i", "j"]].itertuples(index=False))
    d["group"] = [f"{ds}_{x}" for x in g]
    d["drop_reason"] = ""
    d.loc[list(conflict_idx), "drop_reason"] = "label conflict (same picture, two labels)"
    P.assign(label_i=d.label.values[P.i.values.astype(int)] if len(P) else [],
             label_j=d.label.values[P.j.values.astype(int)] if len(P) else []).to_csv(OUT / "audit" / f"{ds}_near_pairs.csv", index=False)
    bad.to_csv(OUT / "audit" / f"{ds}_unreadable.csv", index=False)
    exact.to_csv(OUT / "audit" / f"{ds}_exact_duplicates.csv", index=False)
    pd.concat([exact_conflict.assign(drop_reason="exact copy under two labels"), d[d.drop_reason != ""]]) \
        .to_csv(OUT / "audit" / f"{ds}_label_conflicts.csv", index=False)
    d.to_csv(OUT / "audit" / f"{ds}_clean_pre_xds.csv", index=False)
    keep = d[d.drop_reason == ""]
    gs = keep.groupby("group").size()
    summ = {"dataset": ds, "copy_detector": method, "raw": len(raw), "unreadable": len(bad), "exact_duplicates": len(exact),
            "exact_label_conflicts": len(exact_conflict), "near_label_conflicts": len(conflict_idx),
            "cosine_threshold_used": thr, "duplicate_pairs": int(P.dup.sum()),
            "cross_label_pairs_above_thr": int(((P.cos >= thr) & ~P.same).sum()),
            "similar_pairs_below_thr": int((P.same & (P.cos < thr)).sum()), "after_cleaning": len(keep), "groups": int(len(gs)),
            "images_in_multi_image_groups": int(gs[gs > 1].sum()), "largest_group": int(gs.max()) if len(gs) else 0,
            "seconds": round(time.time() - t0)}
    print(f"  {ds}: threshold calibration\n{calib.to_string(index=False)}")
    print(" ", summ)
    return d, summ

def _grid(ds, d, rows, title, fname, k=24, per_row=3):
    import matplotlib.pyplot as plt, textwrap
    rows = rows.head(k)
    if not len(rows): return
    nr = math.ceil(len(rows) / per_row)
    fig, ax = plt.subplots(nr, 2 * per_row, figsize=(2 * 2 * per_row, 2.3 * nr + 0.6))
    ax = np.atleast_2d(ax)
    for a in ax.ravel(): a.axis("off")
    for r, row in enumerate(rows.itertuples()):
        rr, cc = divmod(r, per_row)
        for c, idx in enumerate([int(row.i), int(row.j)]):
            a = ax[rr, 2 * cc + c]
            a.imshow(Image.open(cache_path(ds, d.uid[idx]))); a.set_title(str(d.label[idx])[:20], fontsize=7)
        ax[rr, 2 * cc].text(0, -0.12, f"cos {row.cos:.3f}  pHash {int(row.phash)}", fontsize=7, transform=ax[rr, 2 * cc].transAxes)
    fig.suptitle("\n".join(textwrap.wrap(title, 110)), fontsize=9); plt.tight_layout(rect=[0, 0, 1, 0.96])
    gdir = OUT / ("private_apple" if ds == "apple" else "audit"); gdir.mkdir(parents=True, exist_ok=True)
    plt.savefig(gdir / fname, dpi=90)
    if not SMOKE and IN_NOTEBOOK: plt.show()
    else: plt.close('all')
    plt.close()

def show_audit(ds, d):
    P = pd.read_csv(OUT / "audit" / f"{ds}_near_pairs.csv")
    if not len(P): return
    _grid(ds, d, P[P.dup].sample(min(24, int(P.dup.sum())), random_state=0) if P.dup.any() else P.head(0),
          f"{ds}: random pairs treated as COPIES of one leaf (should look like the same leaf)", f"{ds}_1_duplicates.png")
    _grid(ds, d, P[P.dup].sort_values("cos").head(24),
          f"{ds}: WEAKEST pairs treated as copies (the borderline cases)", f"{ds}_2_borderline.png")
    _grid(ds, d, P[P.same & ~P.dup].sort_values("cos", ascending=False),
          f"{ds}: most similar SAME-label pairs NOT grouped (true copies here could leak across splits)", f"{ds}_4_not_grouped.png")
    _grid(ds, d, P[~P.same].sort_values("cos", ascending=False),
          f"{ds}: most similar pairs with DIFFERENT labels (kept apart; true copies here = label errors)", f"{ds}_3_cross_label.png")

def per_class_table(ds, raw_counts, d):
    keep = d[d.drop_reason == ""]
    t = pd.DataFrame({"raw": raw_counts, "after_cleaning": keep.label.value_counts(),
                      "leaf_groups": keep.groupby("label").group.nunique()}).fillna(0).astype(int)
    t.loc["TOTAL"] = t.sum()
    t.to_csv(OUT / "audit" / f"{ds}_per_class.csv")
    print(f"\n{ds} per class\n{t}")

def cross_dataset_check(clean):
    rows = []
    names = list(clean)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            A, B = names[a], names[b]
            Da = np.load(OUT / "emb" / f"{A}_copy_raw.npy").astype(np.float32)
            Db = np.load(OUT / "emb" / f"{B}_copy_raw.npy").astype(np.float32)
            if COPY_METHOD.get("m") == "SSCD":
                mu = np.concatenate([Da[:, 0], Db[:, 0]]).mean(0)
                Da, Db = centre(Da, mu), centre(Db, mu)
            for s0 in range(0, len(Da), 256):
                S = pair_sim(Da[s0:s0 + 256], Db)
                for i, j in zip(*np.nonzero(S >= SURE)):
                    rows.append({"ds_a": A, "uid_a": clean[A].uid[s0 + i], "ds_b": B, "uid_b": clean[B].uid[j],
                                 "phash": -1, "cos": float(S[i, j])})
    x = pd.DataFrame(rows, columns=["ds_a", "uid_a", "ds_b", "uid_b", "phash", "cos"])
    x.to_csv(OUT / "audit" / "cross_dataset_matches.csv", index=False)
    print("cross-dataset copies:", len(x), "(expected: 0 or a handful)")
    return x

def make_splits(d, ds):
    from sklearn.model_selection import StratifiedGroupKFold
    d = d[d.drop_reason == ""].reset_index(drop=True).copy()
    sg7 = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SPLIT_SEED).split(d, d.label, d.group))
    d["split"] = "train"
    d.loc[sg7[0][1], "split"] = "test"
    d.loc[sg7[1][1], "split"] = "val"
    d["cv_fold"] = -1
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SPLIT_SEED + 1)
                                .split(d, d.label, d.group)):
        d.loc[te, "cv_fold"] = k
    rng = np.random.default_rng(SPLIT_SEED + 2)
    g = d.group.unique(); rank = dict(zip(g, rng.permutation(len(g))))
    d["group_rank"] = d.group.map(rank)
    d[["ds", "uid", "rel", "label", "group", "split", "cv_fold", "group_rank"]].to_csv(OUT / "manifests" / f"{ds}.csv", index=False)
    print(ds, "\n", pd.crosstab(d.label, d.split))
    return d

def run_audit():
    clean, summ, rawc = {}, [], {}
    for ds in AUDIT_DS:
        rawc[ds] = raw_df(ds).label.value_counts()
        d, s = audit_dataset(ds); clean[ds] = d; summ.append(s)
        show_audit(ds, d)
    x = cross_dataset_check(clean)
    keep_rank = {"mango": 0, "apple": 1, "java": 2, "lychee": 3}
    for _, r in x.iterrows():
        tgt, uid = (r.ds_b, r.uid_b) if keep_rank[r.ds_a] < keep_rank[r.ds_b] else (r.ds_a, r.uid_a)
        clean[tgt].loc[(clean[tgt].uid == uid) & (clean[tgt].drop_reason == ""), "drop_reason"] = "cross-dataset copy"
    for s in summ:
        s["cross_dataset_dropped"] = int((clean[s["dataset"]].drop_reason == "cross-dataset copy").sum())
        s["after_cleaning"] = int((clean[s["dataset"]].drop_reason == "").sum())
    S = pd.DataFrame(summ); S.to_csv(OUT / "tables" / "audit_summary.csv", index=False)
    print("\nAUDIT SUMMARY\n", S.set_index("dataset").T.to_string())
    for ds in clean:
        per_class_table(ds, rawc[ds], clean[ds])
        m = make_splits(clean[ds], ds)
        P = pd.read_csv(OUT / "audit" / f"{ds}_near_pairs.csv")
        if len(P):
            sp = dict(zip(m.uid, m.split)); u = clean[ds].uid.values
            a = pd.Series(u[P.i.values]).map(sp).values; b = pd.Series(u[P.j.values]).map(sp).values
            q = P.assign(sa=a, sb=b)
            q = q[q.same & (q.cos >= COS_GRID[0]) & q.sa.notna() & q.sb.notna()]
            cross = q[((q.sa == "test") & (q.sb == "train")) | ((q.sa == "train") & (q.sb == "test"))]
            print(f"  {ds}: same-label pairs with similarity >= {COS_GRID[0]} that sit in train AND test: {len(cross)}"
                  f" (strongest cosine {cross.cos.max() if len(cross) else float('nan'):.3f}; all at or below the threshold by design)")

def load_manifest(ds):
    p = OUT / "manifests" / f"{ds}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run CHUNK='audit' first (or copy manifests/ from the machine that did).")
    d = pd.read_csv(p)
    for r in d.itertuples():
        ensure_cached(ds, r.rel, r.uid)
    d["path"] = [str(cache_path(ds, u)) for u in d.uid]
    return d

if STAGE == "audit" or (STAGE == "all" and not (OUT / "manifests" / "lychee.csv").exists()):
    run_audit()
    print("\nAUDIT DONE. Check the numbers and the pictures in audit/*.png, then Save Version (Quick Save) so this output "
          "can be attached to the training notebook.")
elif not (OUT / "manifests" / "lychee.csv").exists():
    raise FileNotFoundError("No manifests found. Attach the OUTPUT of the audit notebook (set_v2_audit) as an input "
                            "(Add Input -> Your Work / Notebook Output), then run again.")

def frac_subset(train, frac):
    if frac >= 1: return train
    keep = []
    for _, c in train.groupby("label"):
        target = frac * len(c)
        sizes = c.groupby("group").size()
        order = c.drop_duplicates("group").sort_values("group_rank").group
        cum = 0
        for g in order:
            if cum >= target and cum > 0: break
            keep.append(g); cum += sizes[g]
    return train[train.group.isin(keep)]

def get_split(d, split, fold=None):
    from sklearn.model_selection import StratifiedGroupKFold
    if split == "main":
        return d[d.split == "train"], d[d.split == "val"], d[d.split == "test"]
    te = d[d.cv_fold == fold]; rest = d[d.cv_fold != fold].reset_index(drop=True)
    tr_i, va_i = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SPLIT_SEED + 3 + fold)
                      .split(rest, rest.label, rest.group))
    return rest.iloc[tr_i], rest.iloc[va_i], te

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG, scale=(0.6, 1.0), ratio=(0.8, 1.25)), transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15), transforms.ColorJitter(.15, .15, .10, .02), transforms.ToTensor(),
    transforms.Normalize((.485, .456, .406), (.229, .224, .225))])

class LeafDS(Dataset):
    def __init__(self, d, classes, train):
        self.p = d.path.tolist(); self.y = [classes.index(l) for l in d.label]; self.tf = TRAIN_TF if train else EVAL_TF
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert("RGB")), self.y[i]

def build(name, n, imagenet=True):
    W = None if SMOKE else "DEFAULT"
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=W if imagenet else None); m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, n))
    elif name == "resnet50":
        m = models.resnet50(weights=W if imagenet else None); m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, n))
    elif name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=W if imagenet else None); m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(960, n))
    elif name == "vit_b_16":
        m = models.vit_b_16(weights=W if imagenet else None); m.heads = nn.Sequential(nn.Dropout(0.2), nn.Linear(768, n))
    elif name == "maxvit_t":
        m = models.maxvit_t(weights=W if imagenet else None)
        ln = m.classifier[2]
        m.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), ln, nn.Dropout(0.2), nn.Linear(512, n))
    else:
        raise ValueError(name)
    return m

HEAD = {"efficientnet_b0": "classifier", "resnet50": "fc", "mobilenet_v3_large": "classifier", "vit_b_16": "heads",
        "maxvit_t": "classifier.4"}

def load_backbone(m, name, state):
    h = HEAD[name] + "."
    bb = {k: v for k, v in state.items() if not k.startswith(h)}
    missing, unexpected = m.load_state_dict(bb, strict=False)
    assert all(k.startswith(h) for k in missing) and not unexpected, (missing[:5], unexpected[:5])
    return len(bb)

CAM_LAYER = {"efficientnet_b0": lambda m: m.features[-1], "resnet50": lambda m: m.layer4,
             "mobilenet_v3_large": lambda m: m.features[-1], "vit_b_16": lambda m: m.encoder.layers[-1].ln_1}

from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score, matthews_corrcoef,
                             precision_score, recall_score, confusion_matrix, cohen_kappa_score)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def _amp():
    return torch.autocast("cuda", enabled=USE_AMP) if DEVICE.type == "cuda" else torch.autocast("cpu", enabled=False)

@torch.no_grad()
def predict(m, d, classes, bs=64):
    m.eval(); P = []
    for x, _ in DataLoader(LeafDS(d, classes, False), batch_size=bs, num_workers=NUM_WORKERS):
        with _amp():
            P.append(m(x.to(DEVICE)).float().softmax(1).cpu())
    return torch.cat(P).numpy()

def fit(spec, tr, va, classes, init_state=None):
    name, mode = spec["model"], spec["mode"]
    set_seed(spec["seed"])
    m = build(name, len(classes), imagenet=(spec["init"] == "imagenet"))
    if init_state is not None:
        load_backbone(m, name, init_state)
    m.to(DEVICE)
    head = m.get_submodule(HEAD[name])
    head_ids = {id(p) for p in head.parameters()}
    if mode == "probe":
        for p in m.parameters(): p.requires_grad = id(p) in head_ids
    groups = [{"params": list(head.parameters()), "lr": LR_HEAD}]
    if mode != "probe":
        groups.append({"params": [p for p in m.parameters() if id(p) not in head_ids], "lr": LR_BACKBONE})
    opt = torch.optim.AdamW(groups, weight_decay=WD)
    micro = MICRO[name]; accum = max(1, EFF_BATCH // micro)
    g = torch.Generator(); g.manual_seed(spec["seed"])
    dl = DataLoader(LeafDS(tr, classes, True), batch_size=micro, shuffle=True, num_workers=NUM_WORKERS, generator=g,
                    pin_memory=DEVICE.type == "cuda", persistent_workers=NUM_WORKERS > 0)
    steps_ep = math.ceil(len(dl) / accum); total = steps_ep * EPOCHS; warm = steps_ep * WARMUP_EPOCHS
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    cnt = Counter(tr.label); w = torch.tensor([len(tr) / (len(classes) * cnt[c]) for c in classes], dtype=torch.float)
    lossf = nn.CrossEntropyLoss(weight=w.to(DEVICE))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP) if hasattr(torch, "amp") else torch.cuda.amp.GradScaler(enabled=USE_AMP)
    best, best_state, best_ep, wait, hist, t0 = -1, None, 0, 0, [], time.time()
    yv = np.array([classes.index(l) for l in va.label])
    for ep in range(1, EPOCHS + 1):
        m.train()
        if mode == "probe":
            for mod in m.modules():
                if not any(mod is h for h in head.modules()): mod.eval()
        tl, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(dl):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with _amp():
                loss = lossf(m(x), y) / accum
            scaler.scale(loss).backward()
            if (i + 1) % accum == 0 or i + 1 == len(dl):
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            tl += loss.item() * accum * len(y); n += len(y)
        pv = predict(m, va, classes)
        f1 = f1_score(yv, pv.argmax(1), average="macro", zero_division=0)
        hist.append({"epoch": ep, "train_loss": tl / n, "val_macro_f1": f1, "lr_head": opt.param_groups[0]["lr"]})
        if f1 > best:
            best, best_ep, wait = f1, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE: break
    m.load_state_dict(best_state)
    pd.DataFrame(hist).to_csv(OUT / "logs" / f"{spec['run_id']}.csv", index=False)
    return m, time.time() - t0, best_ep, best

def metrics(y, P):
    p = P.argmax(1)
    return {"accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
            "macro_precision": precision_score(y, p, average="macro", zero_division=0),
            "macro_recall": recall_score(y, p, average="macro", zero_division=0),
            "macro_f1": f1_score(y, p, average="macro", zero_division=0),
            "weighted_f1": f1_score(y, p, average="weighted", zero_division=0),
            "mcc": matthews_corrcoef(y, p), "kappa": cohen_kappa_score(y, p)}

def run_id(s):
    f = f"_fold{s['fold']}" if s["split"] == "cv" else ""
    return f"{s['ds']}_{s['model']}_{s['init']}_{s['mode']}_f{int(s['frac']*100):03d}_s{s['seed']}{f}"

def all_specs():
    S = []
    for m in MODELS:
        for sd in SEEDS:
            S.append(dict(kind="source", ds="mango", model=m, init="imagenet", mode="ft", frac=1.0, seed=sd, split="main", fold=None))
    for t in TARGETS:
        for m in MODELS:
            for sd in SEEDS:
                for fr in FRACS:
                    for ini in ["imagenet", "mango"]:
                        S.append(dict(kind="curve", ds=t, model=m, init=ini, mode="ft", frac=fr, seed=sd, split="main", fold=None))
                for ini in ["imagenet", "mango"]:
                    S.append(dict(kind="probe", ds=t, model=m, init=ini, mode="probe", frac=1.0, seed=sd, split="main", fold=None))
            for k in range(CV_FOLDS):
                for ini in ["imagenet", "mango"]:
                    S.append(dict(kind="cv", ds=t, model=m, init=ini, mode="ft", frac=1.0, seed=CV_SEED, split="cv", fold=k))
    for m in MODELS:
        for sd in SEEDS:
            S.append(dict(kind="csource", ds="apple", model=m, init="imagenet", mode="ft", frac=1.0, seed=sd, split="main", fold=None))
        for t in TARGETS:
            for sd in SEEDS:
                for fr in CONTROL_FRACS:
                    S.append(dict(kind="ccurve", ds=t, model=m, init="apple", mode="ft", frac=fr, seed=sd, split="main", fold=None))
    for m in HYBRID_MODELS:
        for sd in SEEDS:
            S.append(dict(kind="hsource", ds="mango", model=m, init="imagenet", mode="ft", frac=1.0, seed=sd, split="main", fold=None))
        for t in TARGETS:
            for sd in SEEDS:
                for fr in HYBRID_FRACS:
                    for ini in ["imagenet", "mango"]:
                        S.append(dict(kind="hcurve", ds=t, model=m, init=ini, mode="ft", frac=fr, seed=sd, split="main", fold=None))
    for s in S: s["run_id"] = run_id(s)
    return S

CHUNK_DS = {"night1": ["mango", "java"], "night2": ["mango", "lychee"], "all": ["mango", "java", "lychee", "apple"],
            "auto": ["mango", "java", "lychee", "apple"]}

def src_ckpt(model, seed, src="mango"):
    return OUT / "ckpt" / f"{src}_{model}_s{seed}.pt"

def run_one(s, manifests, classes):
    t = s["ds"]
    tr, va, te = get_split(manifests[t], s["split"], s["fold"])
    tr = frac_subset(tr, s["frac"])
    init_state = None
    if s["init"] in SOURCES:
        ck = src_ckpt(s["model"], s["seed"], s["init"])
        if not ck.exists():
            print("  waiting for source model", ck.name, "- skipped for now"); return None
        init_state = torch.load(ck, map_location="cpu")
    m, secs, best_ep, best_val = fit(s, tr, va, classes[t], init_state)
    P = predict(m, te, classes[t]); y = np.array([classes[t].index(l) for l in te.label])
    t1 = time.time(); _ = predict(m, te.iloc[:64], classes[t]); ms = 1000 * (time.time() - t1) / min(64, len(te))
    res = {**{k: s[k] for k in ["run_id", "kind", "ds", "model", "init", "mode", "frac", "seed", "split", "fold"]},
           "n_train": len(tr), "n_val": len(va), "n_test": len(te), "best_epoch": best_ep, "best_val_f1": best_val,
           "train_seconds": secs, "infer_ms_per_img": ms, **metrics(y, P),
           "host": platform.node(), "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
           "micro_batch": MICRO[s["model"]], "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    pr = pd.DataFrame(P, columns=[f"p_{c}" for c in classes[t]])
    pr.insert(0, "uid", te.uid.values); pr.insert(1, "true", te.label.values); pr.insert(2, "pred", [classes[t][i] for i in P.argmax(1)])
    pr.to_csv(OUT / "preds" / f"{s['run_id']}.csv", index=False)
    pd.DataFrame(confusion_matrix(y, P.argmax(1), labels=range(len(classes[t]))), index=classes[t], columns=classes[t]) \
        .to_csv(OUT / "logs" / f"{s['run_id']}_confusion.csv")
    if s["kind"] in ("source", "hsource", "csource"):
        torch.save(m.state_dict(), src_ckpt(s["model"], s["seed"], s["ds"]))
    elif s["kind"] == "curve" and s["mode"] == "ft" and s["split"] == "main" and s["seed"] == CAM_SEED and s["frac"] in CAM_FRACS:
        torch.save({k: v.half() for k, v in m.state_dict().items()}, OUT / "ckpt" / f"{s['run_id']}.pt")
    (OUT / "runs" / f"{s['run_id']}.json").write_text(json.dumps(res, default=float, indent=1))
    pd.DataFrame([res]).to_csv(OUT / "results.csv", mode="a", header=not (OUT / "results.csv").exists(), index=False)
    del m; torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
    return res

def run_experiments(chunk):
    want = CHUNK_DS.get(chunk)
    if not want: return
    want = [d for d in want if (OUT / "manifests" / f"{d}.csv").exists()]
    manifests = {ds: load_manifest(ds) for ds in want}
    classes = {ds: sorted(manifests[ds].label.unique()) for ds in want}
    have_apple = "apple" in want
    specs = [s for s in all_specs() if s["ds"] in want and s["model"] in RUN_MODELS and (have_apple or s["init"] != "apple")]
    order = {"source": 0, "curve": 1, "probe": 2, "cv": 3, "csource": 4, "ccurve": 5, "hsource": 6, "hcurve": 7}
    specs.sort(key=lambda s: (order[s["kind"]], ALL_MODELS.index(s["model"]), s["seed"], s["ds"], s["frac"], s["init"]))
    todo = [s for s in specs if not (OUT / "runs" / f"{s['run_id']}.json").exists()]
    print(f"{chunk}: {len(specs)} runs in scope, {len(specs) - len(todo)} already done, {len(todo)} to go")
    t0 = time.time()
    for i, s in enumerate(todo, 1):
        if (time.time() - T_START) / 3600 > TIME_BUDGET_H:
            print(f"Time budget of {TIME_BUDGET_H} h reached: {len(todo) - i + 1} runs left for the next commit."); break
        print(f"[{i}/{len(todo)}] {s['run_id']}  (elapsed {(time.time() - t0) / 3600:.2f} h)", flush=True)
        try:
            r = run_one(s, manifests, classes)
            if r: print(f"    macro-F1 {r['macro_f1']:.4f}  epochs {r['best_epoch']}  {r['train_seconds']:.0f}s")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("    OUT OF MEMORY: lower MICRO for this model in the config cell and re-run; skipped for now")

def frechet(a, b, k=64):
    from scipy import linalg
    Z = np.vstack([a, b]); Z = Z - Z.mean(0)
    V = np.linalg.svd(Z, full_matrices=False)[2][:min(k, len(Z) - 2)]
    a, b = a @ V.T, b @ V.T
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs = linalg.sqrtm(s1 @ s2)
    cs = cs[0] if isinstance(cs, tuple) else cs
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * np.real(cs)))

def mmd_rbf(a, b):
    from scipy.spatial.distance import cdist
    Z = np.vstack([a, b]); g = 1.0 / (2 * np.median(cdist(Z, Z, "sqeuclidean")[np.triu_indices(len(Z), 1)]) + 1e-12)
    K = np.exp(-g * cdist(Z, Z, "sqeuclidean")); n = len(a)
    kxx, kyy, kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (len(b) * (len(b) - 1)) - 2 * kxy.mean())

def similarity_table(reps=5, cap=400):
    man = {ds: load_manifest(ds) for ds in AUDIT_DS}
    kinds = ["resnet50"]
    try:
        embedder("dinov2"); kinds.append("dinov2")
    except Exception as e:
        print("DINOv2 unavailable (needs internet once):", str(e)[:120])
    rows = []
    for kind in kinds:
        for crop in [False, True]:
            for subset in ["healthy", "all"]:
                E = {}
                for ds, d in man.items():
                    dd = d[d.label.str.lower().str.contains("healthy")] if subset == "healthy" else d
                    E[ds] = embed(dd.path.tolist(), kind=kind, crop=crop)
                for a, b in [(x, y) for x, y in [("mango", "java"), ("mango", "lychee"), ("apple", "java"), ("apple", "lychee"),
                                                  ("mango", "apple"), ("java", "lychee")] if x in E and y in E]:
                    n = min(len(E[a]), len(E[b]), cap)
                    fd, mm = [], []
                    for r in range(reps):
                        rng = np.random.default_rng(r)
                        A = E[a][rng.choice(len(E[a]), n, replace=False)]; B = E[b][rng.choice(len(E[b]), n, replace=False)]
                        fd.append(frechet(A, B)); mm.append(mmd_rbf(A, B))
                    rows.append({"embedding": kind, "centre_crop": crop, "images": subset, "pair": f"{a}-{b}", "n_each": n,
                                 "frechet_mean": np.mean(fd), "frechet_sd": np.std(fd), "mmd_mean": np.mean(mm), "mmd_sd": np.std(mm)})
    t = pd.DataFrame(rows); t.to_csv(OUT / "tables" / "similarity.csv", index=False)
    for kind in t.embedding.unique():
        q = t[(t.embedding == kind) & (t.images == "all") & (~t.centre_crop)].set_index("pair").frechet_mean
        for tg in TARGETS:
            if f"mango-{tg}" in q and f"apple-{tg}" in q:
                print(f"  [{kind}] distance to {tg}: mango {q[f'mango-{tg}']:.4g} vs apple {q[f'apple-{tg}']:.4g} "
                      f"-> {'OK, apple is further' if q[f'apple-{tg}'] > 1.2 * q[f'mango-{tg}'] else 'CHECK: apple is not clearly further'}")
    return t

if STAGE != "audit" and CHUNK in ("audit", "all", "auto") and not (OUT / "tables" / "similarity.csv").exists():
    print(similarity_table())

def leaf_mask(path):
    hsv = np.asarray(Image.open(path).convert("RGB").resize((IMG, IMG)).convert("HSV")).astype(int)
    s, v = hsv[..., 1], hsv[..., 2]
    return (s > 40) & (v > 40) & ~((v > 215) & (s < 35))

class MaskDS(Dataset):
    def __init__(self, paths, mode): self.p, self.mode = list(paths), mode
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        im = np.asarray(Image.open(self.p[i]).convert("RGB").resize((IMG, IMG))).copy()
        if self.mode == "background":
            im[leaf_mask(self.p[i])] = (124, 116, 104)
        else:
            b = int(0.16 * IMG); im[b:IMG - b, b:IMG - b] = (124, 116, 104)
        return EVAL_TF.transforms[-1](transforms.functional.to_tensor(Image.fromarray(im)))

@torch.no_grad()
def feats(paths, kind="resnet50", mask=None, bs=64):
    m = embedder(kind)
    ds = MaskDS(paths, mask) if mask else PathDS(paths, EVAL_TF)
    out = []
    for x in DataLoader(ds, batch_size=bs, num_workers=NUM_WORKERS):
        with torch.autocast("cuda", enabled=USE_AMP):
            out.append(m(x.to(DEVICE)).float().cpu())
    return torch.cat(out).numpy()

def logreg_fit_eval(Xtr, ytr, Xva, yva, Xte, yte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr); Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = None
    for C in [0.01, 0.1, 1.0, 10.0]:
        clf = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)
        f = f1_score(yva, clf.predict(Xva), average="macro", zero_division=0)
        if best is None or f > best[0]: best = (f, C, clf)
    P = best[2].predict_proba(Xte)
    return {"C": best[1], "val_macro_f1": best[0], **metrics(yte, P)}

def frozen_probes():
    rows = []
    kinds = [("resnet50", None, "ImageNet ResNet50, whole image"), ("resnet50", "background", "background only (leaf masked)"),
             ("resnet50", "border", "border band only (centre masked)")]
    try:
        embedder("dinov2"); kinds.insert(1, ("dinov2", None, f"DINOv2 {DINO_MODEL}, whole image"))
    except Exception as e:
        print("DINOv2 unavailable (Internet must be ON):", str(e)[:120])
    for t in TARGETS:
        d = load_manifest(t); classes = sorted(d.label.unique())
        tr, va, te = get_split(d, "main")
        for kind, mask, name in kinds:
            F = feats(d.path.tolist(), kind, mask); pos = dict(zip(d.uid, range(len(d))))
            X = lambda q: F[[pos[u] for u in q.uid]]
            y = lambda q: np.array([classes.index(l) for l in q.label])
            fracs = FRACS if mask is None else [1.0]
            for fr in fracs:
                sub = frac_subset(tr, fr)
                r = logreg_fit_eval(X(sub), y(sub), X(va), y(va), X(te), y(te))
                rows.append({"ds": t, "features": name, "frac": fr, "n_train": len(sub), "chance_macro_f1": 1 / len(classes), **r})
                print(f"  {t:7s} {name:38s} {int(fr*100):3d}%  macro-F1 {r['macro_f1']:.3f}")
    P = pd.DataFrame(rows); P.to_csv(OUT / "tables" / "frozen_probes.csv", index=False)
    return P

if STAGE != "audit" and CHUNK in ("audit", "all", "auto") and not (OUT / "tables" / "frozen_probes.csv").exists():
    frozen_probes()

if STAGE != "audit" and CHUNK in ("night1", "night2", "all", "auto"):
    run_experiments(CHUNK)

def load_runs():
    R = [json.loads(p.read_text()) for p in (OUT / "runs").glob("*.json")]
    return pd.DataFrame(R)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj

def mcnemar_p(a_ok, b_ok):
    from scipy.stats import binomtest
    b = int((a_ok & ~b_ok).sum()); c = int((~a_ok & b_ok).sum())
    return (b, c, binomtest(b, b + c).pvalue if b + c else 1.0)

def paired_boot(t, model, frac, R, B=1000, kind="curve"):
    rows = R[(R.ds == t) & (R.model == model) & (R.frac == frac) & (R.kind == kind)]
    seeds = sorted(set(rows[rows.init == "mango"].seed) & set(rows[rows.init == "imagenet"].seed))
    if not seeds: return (np.nan, np.nan, np.nan)
    pr = {(i, s): pd.read_csv(OUT / "preds" / f"{rows[(rows.init == i) & (rows.seed == s)].run_id.iloc[0]}.csv")
          for i in ["mango", "imagenet"] for s in seeds}
    y = pr[("mango", seeds[0])].true.values; n = len(y); rng = np.random.default_rng(0); out = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        out.append(np.mean([f1_score(y[idx], pr[("mango", s)].pred.values[idx], average="macro", zero_division=0) -
                            f1_score(y[idx], pr[("imagenet", s)].pred.values[idx], average="macro", zero_division=0) for s in seeds]))
    return (float(np.mean(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))

def analysis():
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon
    R = load_runs()
    if R.empty: print("no runs yet"); return
    R.to_csv(OUT / "tables" / "all_runs.csv", index=False)
    print(R.groupby(["kind", "ds"]).size())
    src = R[R.kind == "source"].groupby("model").macro_f1.agg(["mean", "std", "count"])
    src.to_csv(OUT / "tables" / "source_mango.csv"); print("\nMango source\n", src.round(4))
    C = R[R.kind == "curve"]
    if len(C):
        curve = C.groupby(["ds", "model", "frac", "init"]).macro_f1.agg(["mean", "std", "count"]).round(4)
        curve.to_csv(OUT / "tables" / "curve_mean_sd.csv")
        piv = C.pivot_table(index=["ds", "model", "frac", "seed"], columns="init", values="macro_f1").dropna()
        piv["delta"] = piv["mango"] - piv["imagenet"]
        rows = []
        for (t, fr), g in piv.groupby(level=["ds", "frac"]):
            p = wilcoxon(g.delta).pvalue if len(g) >= 6 and g.delta.abs().sum() > 0 else np.nan
            rows.append({"ds": t, "frac": fr, "n_pairs": len(g), "mean_delta": g.delta.mean(), "sd_delta": g.delta.std(),
                         "mango_better": int((g.delta > 0).sum()), "wilcoxon_p": p})
        W = pd.DataFrame(rows); W["holm_p"] = holm(W.wilcoxon_p.fillna(1)); W.to_csv(OUT / "tables" / "curve_wilcoxon.csv", index=False)
        print("\nMango minus ImageNet, per target and data fraction\n", W.round(4))
        mc = []
        for (t, mdl, fr, sd), g in C.groupby(["ds", "model", "frac", "seed"]):
            if set(g.init) >= {"mango", "imagenet"}:
                a = pd.read_csv(OUT / "preds" / f"{g[g.init == 'imagenet'].run_id.iloc[0]}.csv")
                b = pd.read_csv(OUT / "preds" / f"{g[g.init == 'mango'].run_id.iloc[0]}.csv")
                bb, cc, p = mcnemar_p((a.true == a.pred).values, (b.true == b.pred).values)
                mc.append({"ds": t, "model": mdl, "frac": fr, "seed": sd, "imagenet_only_correct": bb, "mango_only_correct": cc, "p": p})
        pd.DataFrame(mc).to_csv(OUT / "tables" / "curve_mcnemar.csv", index=False)
        bs = [{"ds": t, "model": mdl, "frac": fr, **dict(zip(["delta", "ci_low", "ci_high"], paired_boot(t, mdl, fr, R)))}
              for t in C.ds.unique() for mdl in C.model.unique() for fr in sorted(C.frac.unique())]
        pd.DataFrame(bs).to_csv(OUT / "tables" / "curve_bootstrap_ci.csv", index=False)
        for t in C.ds.unique():
            ms = sorted(C[C.ds == t].model.unique(), key=MODELS.index)
            fig, ax = plt.subplots(1, len(ms), figsize=(3.2 * len(ms), 3), sharey=True)
            for a, mdl in zip(np.atleast_1d(ax), ms):
                for ini, st in [("imagenet", "--o"), ("mango", "-s")]:
                    q = C[(C.ds == t) & (C.model == mdl) & (C.init == ini)].groupby("frac").macro_f1.agg(["mean", "std"])
                    a.errorbar(q.index * 100, q["mean"], yerr=q["std"], fmt=st, capsize=3, label=f"{ini} init")
                a.set_title(mdl, fontsize=9); a.set_xlabel("% of target training data"); a.set_xscale("log")
                a.set_xticks([10, 25, 50, 100]); a.set_xticklabels(["10", "25", "50", "100"])
            np.atleast_1d(ax)[0].set_ylabel("Test macro-F1"); np.atleast_1d(ax)[0].legend(fontsize=7)
            fig.suptitle({"java": "Java Plum", "lychee": "Lychee"}[t]); plt.tight_layout()
            plt.savefig(OUT / "figures" / f"curve_{t}.png", dpi=300); plt.savefig(OUT / "figures" / f"curve_{t}.pdf"); plt.close()
    for kind in ["probe", "cv"]:
        K = R[R.kind == kind]
        if not len(K): continue
        tab = K.groupby(["ds", "model", "init"]).macro_f1.agg(["mean", "std", "count"]).round(4)
        tab.to_csv(OUT / "tables" / f"{kind}_mean_sd.csv"); print(f"\n{kind}\n", tab)
        key = "seed" if kind == "probe" else "fold"
        piv = K.pivot_table(index=["ds", "model", key], columns="init", values="macro_f1").dropna()
        if len(piv):
            piv["delta"] = piv.mango - piv.imagenet
            for t, g in piv.groupby(level="ds"):
                p = wilcoxon(g.delta).pvalue if len(g) >= 6 and g.delta.abs().sum() > 0 else np.nan
                print(f"  {kind} {t}: mean delta {g.delta.mean():+.4f}, Mango better in {(g.delta > 0).sum()}/{len(g)}, Wilcoxon p={p:.4f}")
    hybrid_analysis(R)
    control_analysis(R)
    calibration_table(R)
    leakage_check(R)

def hybrid_analysis(R):
    H = R[R.kind == "hcurve"] if len(R) else R
    HS = R[R.kind == "hsource"] if len(R) else R
    if len(HS):
        print("\nHybrid Mango source\n", HS.groupby("model").macro_f1.agg(["mean", "std", "count"]).round(4))
    if not len(H):
        print("\nHybrid (MaxViT-T): no target runs yet, skipped"); return
    rows = []
    for (t, mdl, fr), g in H.groupby(["ds", "model", "frac"]):
        im, mg = g[g.init == "imagenet"], g[g.init == "mango"]
        pv = g.pivot_table(index="seed", columns="init", values="macro_f1").dropna()
        d = (pv["mango"] - pv["imagenet"]) if {"mango", "imagenet"} <= set(pv.columns) else pd.Series(dtype=float)
        bd, lo, hi = paired_boot(t, mdl, fr, R, kind="hcurve") if len(d) else (np.nan, np.nan, np.nan)
        rows.append({"ds": t, "model": mdl, "frac": fr, "imagenet_mean": im.macro_f1.mean(), "imagenet_sd": im.macro_f1.std(),
                     "mango_mean": mg.macro_f1.mean(), "mango_sd": mg.macro_f1.std(), "n_seeds": len(d),
                     "mean_delta": d.mean() if len(d) else np.nan, "mango_better": int((d > 0).sum()),
                     "boot_delta": bd, "ci_low": lo, "ci_high": hi})
    T = pd.DataFrame(rows); T.to_csv(OUT / "tables" / "hybrid_results.csv", index=False)
    print("\nHybrid (MaxViT-T), Mango minus ImageNet\n", T.round(4))

def ece(P, y, bins=15):
    conf, pred = P.max(1), P.argmax(1); e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)

def calibration_table(R):
    rows = []
    for r in R[R.kind.isin(["curve", "ccurve", "probe"])].itertuples():
        f = OUT / "preds" / f"{r.run_id}.csv"
        if not f.exists(): continue
        pr = pd.read_csv(f); pc = [c for c in pr.columns if c.startswith("p_")]
        y = np.array([pc.index("p_" + t) for t in pr.true])
        rows.append({"kind": r.kind, "ds": r.ds, "model": r.model, "init": r.init, "frac": r.frac, "seed": r.seed,
                     "ece": ece(pr[pc].values, y)})
    if rows:
        E = pd.DataFrame(rows); E.to_csv(OUT / "tables" / "calibration_ece_runs.csv", index=False)
        T = E.groupby(["kind", "ds", "model", "frac", "init"]).ece.agg(["mean", "std"]).round(4)
        T.to_csv(OUT / "tables" / "calibration_ece.csv"); print("\nExpected calibration error (lower = better)\n", T)

def control_analysis(R):
    from scipy.stats import wilcoxon
    K = R[(R.kind.isin(["curve", "ccurve"])) & (R["mode"] == "ft") & (R.frac.isin(CONTROL_FRACS))]
    if not (K.init == "apple").any(): return
    piv = K.pivot_table(index=["ds", "model", "frac", "seed"], columns="init", values="macro_f1").dropna()
    if not len(piv): return
    rows = []
    for (t, fr), g in piv.groupby(level=["ds", "frac"]):
        r = {"ds": t, "frac": fr, "n_pairs": len(g)}
        for a, b in [("mango", "apple"), ("apple", "imagenet"), ("mango", "imagenet")]:
            dlt = g[a] - g[b]
            r[f"{a}_minus_{b}"] = dlt.mean()
            r[f"p_{a}_vs_{b}"] = wilcoxon(dlt).pvalue if len(g) >= 6 and dlt.abs().sum() > 0 else np.nan
        rows.append(r)
    W = pd.DataFrame(rows)
    for c in [c for c in W.columns if c.startswith("p_")]:
        W[c.replace("p_", "holm_")] = holm(W[c].fillna(1))
    W.to_csv(OUT / "tables" / "control_apple.csv", index=False)
    m = piv.groupby(level=["ds", "model", "frac"]).agg(["mean", "std"]).round(4)
    m.to_csv(OUT / "tables" / "control_apple_mean_sd.csv")
    print("\nControl source: mango (look-alike) vs apple (dissimilar) vs ImageNet\n", W.round(4))

def leakage_check(R):
    rows = []
    for t in TARGETS:
        p = OUT / "manifests" / f"{t}.csv"
        if not p.exists(): continue
        d = load_manifest(t)
        E = np.load(OUT / "emb" / f"{t}_resnet50.npy"); pre = pd.read_csv(OUT / "audit" / f"{t}_clean_pre_xds.csv")
        pos = dict(zip(pre.uid, range(len(pre))))
        tr, te = d[d.split == "train"], d[d.split == "test"]
        nn_sim = (E[[pos[u] for u in te.uid]] @ E[[pos[u] for u in tr.uid]].T).max(1)
        sim = dict(zip(te.uid, nn_sim))
        for _, r in R[(R.ds == t) & (R.kind == "curve") & (R.frac == 1.0) & (R.init == "imagenet")].iterrows():
            pr = pd.read_csv(OUT / "preds" / f"{r.run_id}.csv"); s = pr.uid.map(sim)
            for name, msk in [("nn_cos>=0.90", s >= 0.90), ("nn_cos<0.90", s < 0.90)]:
                if msk.sum():
                    rows.append({"ds": t, "model": r.model, "seed": r.seed, "bin": name, "n": int(msk.sum()),
                                 "accuracy": float((pr.true == pr.pred)[msk].mean())})
    if rows:
        L = pd.DataFrame(rows).groupby(["ds", "bin"]).agg(n=("n", "mean"), accuracy=("accuracy", "mean")).round(4)
        L.to_csv(OUT / "tables" / "leakage_nn_check.csv"); print("\nLeakage check (large gap = leakage remains)\n", L)

class GradCAM:
    def __init__(self, m, layer, vit=False):
        self.m, self.vit, self.a, self.g = m, vit, None, None
        self.h = layer.register_forward_hook(self._fwd)
    def _fwd(self, mod, inp, out):
        self.a = out; out.register_hook(lambda g: setattr(self, "g", g))
    def __call__(self, x, cls=None):
        self.m.zero_grad(); z = self.m(x); c = z.argmax(1) if cls is None else cls
        z.gather(1, c.view(-1, 1)).sum().backward()
        A, G = self.a.detach(), self.g.detach()
        if self.vit:
            A, G = A[:, 1:], G[:, 1:]; s = int(math.sqrt(A.shape[1]))
            A = A.transpose(1, 2).reshape(A.shape[0], -1, s, s); G = G.transpose(1, 2).reshape(G.shape[0], -1, s, s)
        cam = torch.relu((G.mean((2, 3), keepdim=True) * A).sum(1))
        cam = nn.functional.interpolate(cam[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / (cam.flatten(1).max(1)[0].view(-1, 1, 1) + 1e-8)
        return cam.cpu().numpy(), z.argmax(1).cpu().numpy()
    def close(self): self.h.remove()

def gradcam_report(cam_models=("efficientnet_b0", "resnet50", "vit_b_16"), per_class=6):
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon
    rows = []
    for t in TARGETS:
        if not (OUT / "manifests" / f"{t}.csv").exists(): continue
        d = load_manifest(t); classes = sorted(d.label.unique())
        pick = pd.concat([g.sample(min(per_class, len(g)), random_state=0) for _, g in d[d.split == "test"].groupby("label")])
        X = torch.stack([EVAL_TF(Image.open(p).convert("RGB")) for p in pick.path])
        masks = np.stack([leaf_mask(p) for p in pick.path])
        cams = {}
        for mdl in cam_models:
            for fr in CAM_FRACS:
                for ini in ["imagenet", "mango"]:
                    rid = run_id(dict(ds=t, model=mdl, init=ini, mode="ft", frac=fr, seed=CAM_SEED, split="main", fold=None))
                    ck = OUT / "ckpt" / f"{rid}.pt"
                    if not ck.exists(): continue
                    m = build(mdl, len(classes), imagenet=False); m.load_state_dict({k: v.float() for k, v in torch.load(ck, map_location="cpu").items()})
                    m.to(DEVICE).eval(); gc = GradCAM(m, CAM_LAYER[mdl](m), vit=mdl == "vit_b_16")
                    out, preds = [], []
                    for i in range(0, len(X), 16):
                        c, p = gc(X[i:i + 16].to(DEVICE)); out.append(c); preds.append(p)
                    gc.close(); cam = np.concatenate(out); cams[(mdl, fr, ini)] = cam
                    on_leaf = (cam * masks).sum((1, 2)) / (cam.sum((1, 2)) + 1e-8)
                    for k, u in enumerate(pick.uid):
                        rows.append({"ds": t, "model": mdl, "frac": fr, "init": ini, "uid": u, "label": pick.label.iloc[k],
                                     "pred": classes[np.concatenate(preds)[k]], "on_leaf_ratio": float(on_leaf[k])})
                    del m; torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
        for mdl in cam_models:
            if (mdl, 1.0, "mango") not in cams or (mdl, 1.0, "imagenet") not in cams: continue
            first = pick.groupby("label").head(1).index; idx = [pick.index.get_loc(i) for i in first]
            cols = [("image", None)] + [(f"{ini} {int(fr*100)}%", (mdl, fr, ini)) for fr in CAM_FRACS for ini in ["imagenet", "mango"]
                                        if (mdl, fr, ini) in cams]
            fig, ax = plt.subplots(len(idx), len(cols), figsize=(1.8 * len(cols), 1.8 * len(idx)))
            ax = np.atleast_2d(ax)
            for r, k in enumerate(idx):
                img = np.asarray(Image.open(pick.path.iloc[k]).convert("RGB").resize((IMG, IMG)))
                for c, (title, key) in enumerate(cols):
                    ax[r, c].imshow(img)
                    if key: ax[r, c].imshow(cams[key][k], cmap="jet", alpha=0.45)
                    ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                    if r == 0: ax[r, c].set_title(title, fontsize=8)
                ax[r, 0].set_ylabel(pick.label.iloc[k], fontsize=7)
            plt.tight_layout(); plt.savefig(OUT / "figures" / f"gradcam_{t}_{mdl}.png", dpi=300); plt.savefig(OUT / "figures" / f"gradcam_{t}_{mdl}.pdf"); plt.close()
    if not rows: print("no Grad-CAM checkpoints yet"); return
    G = pd.DataFrame(rows); G.to_csv(OUT / "tables" / "gradcam_on_leaf_per_image.csv", index=False)
    S = []
    for (t, mdl, fr), g in G.groupby(["ds", "model", "frac"]):
        p = g.pivot_table(index="uid", columns="init", values="on_leaf_ratio").dropna()
        if {"imagenet", "mango"} <= set(p.columns) and len(p) >= 6:
            S.append({"ds": t, "model": mdl, "frac": fr, "imagenet_on_leaf": p.imagenet.mean(), "mango_on_leaf": p.mango.mean(),
                      "wilcoxon_p": wilcoxon(p.mango - p.imagenet).pvalue if (p.mango - p.imagenet).abs().sum() > 0 else np.nan})
    S = pd.DataFrame(S); S.to_csv(OUT / "tables" / "gradcam_on_leaf_summary.csv", index=False); print("\nGrad-CAM on-leaf share\n", S.round(4))

NAMES = {"apple": "Apple", "imagenet": "ImageNet", "efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet50", "mobilenet_v3_large": "MobileNetV3-L",
         "vit_b_16": "ViT-B/16", "maxvit_t": "MaxViT-T", "java": "Java Plum", "lychee": "Lychee", "mango": "Mango"}

def latex_table(df, caption, label, path, col_fmt=None):
    cols = list(df.columns); fmt = col_fmt or ("l" * (len(cols)))
    esc = lambda x: str(x).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
    lines = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{fmt}}}", "\\toprule", " & ".join(esc(c) for c in cols) + " \\\\", "\\midrule"]
    lines += [" & ".join(esc(v) for v in r) + " \\\\" for r in df.itertuples(index=False)]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    Path(path).write_text("\n".join(lines))

def pm(m, s): return f"{m:.3f}" if pd.isna(s) else f"{m:.3f} $\\pm$ {s:.3f}"

def paper_tables():
    T = OUT / "tables"; L = OUT / "tables" / "latex"; L.mkdir(exist_ok=True)
    if (T / "audit_summary.csv").exists():
        a = pd.read_csv(T / "audit_summary.csv")
        a = a.assign(Dataset=a.dataset.map(NAMES), conflicts=a.exact_label_conflicts + a.near_label_conflicts)
        a = a[["Dataset", "raw", "unreadable", "exact_duplicates", "conflicts", "cross_dataset_dropped", "after_cleaning",
               "groups", "cosine_threshold_used"]]
        a.columns = ["Dataset", "Raw", "Unreadable", "Exact dup.", "Label conflicts", "Cross-dataset", "Retained", "Leaf groups", "Cos. thr."]
        latex_table(a, "Dataset audit: images removed at each cleaning step and near-duplicate groups used for splitting.",
                    "tab:audit", L / "audit.tex", "l" + "r" * 8)
    R = load_runs()
    C = R[R.kind == "curve"] if len(R) else R
    if len(C) and (T / "curve_bootstrap_ci.csv").exists():
        ci = pd.read_csv(T / "curve_bootstrap_ci.csv")
        rows = []
        for (t, mdl, fr), g in C.groupby(["ds", "model", "frac"]):
            im, mg = g[g.init == "imagenet"].macro_f1, g[g.init == "mango"].macro_f1
            c = ci[(ci.ds == t) & (ci.model == mdl) & (ci.frac == fr)]
            d = c.iloc[0] if len(c) else None
            rows.append({"Target": NAMES[t], "Backbone": NAMES[mdl], "Data": f"{int(fr*100)}%",
                         "ImageNet init": pm(im.mean(), im.std()), "Mango init": pm(mg.mean(), mg.std()),
                         "$\\Delta$ [95% CI]": "" if d is None or pd.isna(d.delta) else f"{d.delta:+.3f} [{d.ci_low:+.3f}, {d.ci_high:+.3f}]"})
        tab = pd.DataFrame(rows).sort_values(["Target", "Backbone", "Data"], key=lambda x: x.map(
            lambda v: int(v[:-1]) if isinstance(v, str) and v.endswith("%") else v))
        tab.to_csv(T / "paper_main_results.csv", index=False)
        latex_table(tab, "Test macro-F1 (mean $\\pm$ SD over 3 seeds) with ImageNet vs Mango initialisation at each fraction of "
                    "target training data. $\\Delta$ = Mango $-$ ImageNet with paired bootstrap 95\\% CI.",
                    "tab:main", L / "main_results.tex", "lllccc")
    for kind, cap in [("cv", "Grouped 5-fold cross-validation, 100\\% target data (macro-F1, mean $\\pm$ SD over folds)."),
                      ("probe", "Linear probe: frozen backbone, new linear head (macro-F1, mean $\\pm$ SD over seeds).")]:
        K = R[R.kind == kind] if len(R) else R
        if len(K):
            rows = [{"Target": NAMES[t], "Backbone": NAMES[m], "ImageNet init": pm(g[g.init == "imagenet"].macro_f1.mean(), g[g.init == "imagenet"].macro_f1.std()),
                     "Mango init": pm(g[g.init == "mango"].macro_f1.mean(), g[g.init == "mango"].macro_f1.std())}
                    for (t, m), g in K.groupby(["ds", "model"])]
            latex_table(pd.DataFrame(rows), cap, f"tab:{kind}", L / f"{kind}.tex", "llcc")
    if (T / "hybrid_results.csv").exists():
        h = pd.read_csv(T / "hybrid_results.csv")
        h = pd.DataFrame({"Target": h.ds.map(NAMES), "Backbone": h.model.map(NAMES), "Data": [f"{int(f*100)}%" for f in h.frac],
                          "ImageNet init": [pm(a, b) for a, b in zip(h.imagenet_mean, h.imagenet_sd)],
                          "Mango init": [pm(a, b) for a, b in zip(h.mango_mean, h.mango_sd)],
                          "$\\Delta$ [95% CI]": ["" if pd.isna(d) else f"{d:+.3f} [{l:+.3f}, {u:+.3f}]"
                                                for d, l, u in zip(h.boot_delta, h.ci_low, h.ci_high)]})
        latex_table(h, "CNN--ViT hybrid (MaxViT-T): test macro-F1 (mean $\\pm$ SD over 3 seeds), ImageNet vs Mango initialisation.",
                    "tab:hybrid", L / "hybrid.tex", "lllccc")
    if (T / "similarity.csv").exists():
        sm = pd.read_csv(T / "similarity.csv")
        sm = sm.assign(Pair=sm.pair.map(lambda x: " vs ".join(NAMES[p] for p in x.split("-"))),
                       FD=[pm(a, b) for a, b in zip(sm.frechet_mean, sm.frechet_sd)], MMD=[pm(a, b) for a, b in zip(sm.mmd_mean, sm.mmd_sd)])
        sm = sm[["embedding", "centre_crop", "images", "Pair", "FD", "MMD"]]
        sm.columns = ["Embedding", "Centre crop", "Images", "Pair", "Fr\\'echet dist.", "MMD"]
        latex_table(sm, "Visual distance between leaf datasets (lower = more similar), mean $\\pm$ SD over 5 equal-size subsamples.",
                    "tab:similarity", L / "similarity.tex", "lllccc")
    if (T / "control_apple.csv").exists():
        c = pd.read_csv(T / "control_apple_mean_sd.csv", header=[0, 1], index_col=[0, 1, 2])
        rows = []
        for (t, mdl, fr), r in c.iterrows():
            rows.append({"Target": NAMES[t], "Backbone": NAMES[mdl], "Data": f"{int(float(fr)*100)}%",
                         **{f"{NAMES[i]} init": pm(r[(i, 'mean')], r[(i, 'std')]) for i in ["imagenet", "mango", "apple"]}})
        latex_table(pd.DataFrame(rows), "Look-alike source (Mango) vs dissimilar control source (Apple) vs ImageNet: test macro-F1 "
                    "(mean $\\pm$ SD over 3 seeds).", "tab:control", L / "control.tex", "lllccc")
    if (T / "frozen_probes.csv").exists():
        f = pd.read_csv(T / "frozen_probes.csv")
        f = pd.DataFrame({"Target": f.ds.map(NAMES), "Features": f.features, "Data": [f"{int(x*100)}%" for x in f.frac],
                          "Macro-F1": f.macro_f1.round(3), "Chance": f.chance_macro_f1.round(3)})
        latex_table(f, "Frozen-feature logistic-regression probes: DINOv2 baseline and background-shortcut tests "
                    "(a high score with the leaf masked out would indicate a background shortcut).",
                    "tab:frozen", L / "frozen_probes.tex", "lllcc")
    if (T / "calibration_ece.csv").exists():
        e = pd.read_csv(T / "calibration_ece.csv"); e = e[(e.kind == "curve") & (e.frac.isin([0.1, 1.0]))]
        if len(e):
            w = e.pivot_table(index=["ds", "model", "frac"], columns="init", values="mean").reset_index()
            w = pd.DataFrame({"Target": w.ds.map(NAMES), "Backbone": w.model.map(NAMES), "Data": [f"{int(x*100)}%" for x in w.frac],
                              "ImageNet init": w.get("imagenet").round(3), "Mango init": w.get("mango").round(3)})
            latex_table(w, "Expected calibration error (15 bins, lower is better), mean over 3 seeds.", "tab:ece",
                        L / "calibration.tex", "lllcc")
    print("LaTeX tables written to", L)

def write_private_note():
    if (OUT / "cache" / "apple").exists():
        (OUT / "README_APPLE_DATA_PRIVATE.txt").write_text(APPLE_NOTE + "\n")
        print("NOTE:", APPLE_NOTE)

def write_config():
    import sklearn, scipy
    cfg = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, list, dict, bool))
           and k not in ("NAMES",)}
    cfg.update({"datasets": {k: str(v) for k, v in SRC.items()}, "python": sys.version.split()[0], "torch": torch.__version__,
                "torchvision": torchvision.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__,
                "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform(),
                "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu", "written": time.strftime("%Y-%m-%d %H:%M:%S")})
    (OUT / "run_configuration.json").write_text(json.dumps(cfg, indent=1, default=str))

write_config()
write_private_note()
if STAGE != "audit" and CHUNK in ("report", "all", "auto"):
    analysis()
    gradcam_report()
    paper_tables()

def progress():
    done = {p.stem for p in (OUT / "runs").glob("*.json")}
    S = pd.DataFrame(all_specs()); S["done"] = S.run_id.isin(done)
    print(S.groupby(["ds", "kind", "model"]).done.agg(["sum", "count"]).rename(columns={"sum": "done", "count": "total"}))
    print(f"\nTotal: {S.done.sum()} / {len(S)} runs finished")
    if S.done.all(): print("ALL RUNS FINISHED. No further commits needed.")
    else: print("Runs remain: attach this version's output as input and commit again.")
if STAGE != "audit":
    progress()
