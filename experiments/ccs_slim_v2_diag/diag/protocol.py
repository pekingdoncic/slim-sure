"""Paths, immutable identities and the two explicitly allowed development manifests."""
import csv
import hashlib
import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
V2 = "v2_medium_01"
V1 = "medium_adapt_20261128T144231Z"
DOMAINS = {"md": "megadepth", "tp": "texturepoor"}
MANIFESTS = {"md": "megadepth_dev_pairs", "tp": "texturepoor_val_pairs"}
TP_SCENES = ("1012", "1026", "1029")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def write(path, obj):
    atomic(path, lambda f: json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False))


def csvfile(path, rows, fields=()):
    keys = list(dict.fromkeys([*fields, *(k for row in rows for k in row)]))
    def dump(f):
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k,v in row.items()})
    atomic(path, dump)


def root_path(override=None):
    start = override or os.environ.get("DIAG_REPO_ROOT") or HERE
    return Path(subprocess.check_output(["git", "-C", str(start), "rev-parse", "--show-toplevel"], text=True).strip())


def pair_key(r):
    return str(r["scene"]), str(r["pair_id"])


def cohort(rows, domain, mode):
    if mode not in ("full", "smoke") or domain not in DOMAINS:
        raise ValueError("only registered development cohorts are accepted")
    counts = Counter(str(r["scene"]) for r in rows)
    keys = [pair_key(r) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate development pair")
    if domain == "tp" and set(counts) != set(TP_SCENES):
        raise ValueError("Texture-Poor development scenes must be 1012, 1026 and 1029")
    if mode == "full":
        if len(counts) != (8 if domain == "md" else 3) or set(counts.values()) != {32 if domain == "md" else 100}:
            raise ValueError(f"invalid full cohort: {counts}")
        return list(rows)
    scenes = list(dict.fromkeys(s for s,_ in keys))[:2] if domain == "md" else TP_SCENES
    limit = 1 if domain == "md" else 2
    selected, seen = [], Counter()
    for r in rows:
        scene = str(r["scene"])
        if scene in scenes and seen[scene] < limit:
            selected.append(r)
            seen[scene] += 1
    if len(selected) != (2 if domain == "md" else 6):
        raise ValueError("incomplete smoke cohort")
    return selected


def load_cohorts(root, mode):
    directory = root / "experiments/lowtex_pro5000_hr_aug/manifests"
    recorded = read(directory/"hashes.json")
    cohorts, hashes = {}, {}
    for domain,name in MANIFESTS.items():
        f = directory/(name+".json")
        hashes[domain] = sha(f)
        if hashes[domain] != recorded[name]["sha256"]:
            raise ValueError(f"development manifest hash mismatch: {name}")
        cohorts[domain] = cohort(read(f), domain, mode)
    return cohorts, hashes


def sources(root):
    files = [*HERE.glob("*.py"), *HERE.glob("diag/*.py"), *HERE.glob("scripts/*.sh"), HERE/"configs/protocol.json"]
    for name in ("src", "utils", "configs", "experiments/ccs_slim_v2/models", "experiments/ccs_slim_v2/evaluation",
                 "experiments/lowtex_pro5000_hr_aug/models", "experiments/lowtex_pro5000_hr_aug/data",
                 "experiments/lowtex_pro5000_hr_aug/evaluation", "experiments/lowtex_pro5000_hr_aug/utils"):
        files.extend((root/name).rglob("*.py"))
    return {str(p.relative_to(root)):sha(p) for p in sorted(set(files))}


def historical(report):
    with (report/"final_comparison.csv").open() as fp:
        return {row["model"]:row for row in csv.DictReader(fp)}


def verified(path, identity, keys=()):
    try:
        r = read(path)
        return r.get("identity")==identity and all(k in r for k in keys) and r.get("digest")==digest(r["payload"])
    except (OSError, KeyError, TypeError, ValueError):
        return False


def receipt(path, identity, payload):
    write(path, dict(identity=identity, digest=digest(payload), payload=payload))
