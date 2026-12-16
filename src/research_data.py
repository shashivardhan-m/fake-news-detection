"""Research corpus acquisition/validation; no silent demo fallback."""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

from preprocessing import strip_publisher_artifacts

ISOT_URL = "https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/03/News-_dataset.zip"
AV_BASE = "https://raw.githubusercontent.com/MichSchli/AVeriTeC/main/data/"
ISOT_COUNTS = {"True.csv": 21417, "Fake.csv": 23481}
LABELS = {"Supported": 0, "Refuted": 1}
SCHEMA = ["id", "text", "label", "date", "publisher", "event_id", "duplicate_group"]
REVIEW_FIELDS = ["id", "text", "label", "date", "publisher", "event_id",
                 "original_url", "fact_check_url", "evidence_url", "reviewer", "license_status"]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(text):
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def normalize(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", str(text)).casefold()))


def url_ok(value):
    try:
        u = urlparse(str(value))
        return u.scheme in {"https", "http"} and bool(u.hostname) and not u.username and not u.password
    except ValueError:
        return False


def parse_date(value, dayfirst=False):
    s = str(value).strip()
    # Date-only input must contain a day, month and four-digit year.
    formats = ("%Y-%m-%d", "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y", "%d %B %Y",
               "%d-%m-%Y", "%d/%m/%Y") if dayfirst else (
               "%Y-%m-%d", "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y", "%d %B %Y",
               "%m/%d/%Y", "%m-%d-%Y")
    from datetime import datetime
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return ""


def download(url, path, max_bytes=350_000_000):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    try:
        with urlopen(Request(url, headers={"User-Agent": "research-dataset-preparation/1.0"}), timeout=45) as response, tmp.open("wb") as out:
            if urlparse(response.geturl()).scheme != "https":
                raise ValueError("Dataset download redirected to an insecure protocol")
            size = 0
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > max_bytes:
                    raise ValueError("Dataset download exceeds size limit")
                out.write(block)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_isot(path):
    path = Path(path)
    frames, hashes, raw_counts = [], {}, {}
    if path.is_dir():
        for name in ISOT_COUNTS:
            file = path / name
            hashes[name] = digest(file)
            frames.append((name, pd.read_csv(file, dtype=str, keep_default_na=False)))
    else:
        hashes[path.name] = digest(path)
        with ZipFile(path) as archive:
            for name in ISOT_COUNTS:
                matches = [i for i in archive.infolist() if Path(i.filename).name == name and not i.is_dir()]
                if len(matches) != 1 or matches[0].file_size > 400_000_000:
                    raise ValueError(f"Missing, ambiguous or oversized archive member: {name}")
                with archive.open(matches[0]) as stream:
                    frames.append((name, pd.read_csv(stream, dtype=str, keep_default_na=False)))
    rows = []
    for name, frame in frames:
        raw_counts[name] = len(frame)
        if len(frame) != ISOT_COUNTS[name]:
            raise ValueError(f"{name}: expected {ISOT_COUNTS[name]} full corpus rows, got {len(frame)}")
        if not {"text", "date", "title", "subject"} <= set(frame.columns):
            raise ValueError(f"Unexpected ISOT schema: {name}")
        for row in frame.itertuples():
            if normalize(strip_publisher_artifacts(row.text)):
                rows.append({"id": identity(row.text), "text": row.text, "label": int(name == "Fake.csv"),
                             "date": parse_date(row.date), "publisher": "", "event_id": ""})
    return pd.DataFrame(rows), {"source": ISOT_URL, "raw_counts": raw_counts, "file_sha256": hashes}


def deduplicate(frame):
    """Quarantine all contradictory exact/near-duplicate groups.

    Banded 64-bit SimHash over hashed word trigrams; candidates verified with
    exact shingle Jaccard >= .85. Bounded buckets prevent quadratic blowups.
    This is heuristic: candidate misses are possible and skipped buckets reported.
    """
    df = frame.copy()
    df["duplicate_group"] = df.text.map(strip_publisher_artifacts).map(identity)
    bad = set(df.groupby("duplicate_group").label.nunique().loc[lambda x: x > 1].index)
    before = len(df)
    contradictory = int(df.duplicate_group.isin(bad).sum())
    df = df[~df.duplicate_group.isin(bad)].sort_values(["duplicate_group", "date", "id"]).drop_duplicates("duplicate_group").reset_index(drop=True)
    exact_removed = before - contradictory - len(df)
    parent = list(range(len(df)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a,b)] = min(a,b)

    # Hash only fixed, non-learned features; no fitting on held-out data.
    import numpy as np
    from sklearn.feature_extraction.text import HashingVectorizer
    vectorizer = HashingVectorizer(analyzer="word", ngram_range=(3,3), n_features=2**18,
                                   alternate_sign=False, binary=True, norm=None)
    buckets = defaultdict(list)
    rng = np.random.default_rng(2718)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(2**18, 64))
    for start in range(0, len(df), 256):
        block = vectorizer.transform(df.text.iloc[start:start+256].map(strip_publisher_artifacts))
        sig = (block @ signs) > 0
        for j, bits in enumerate(sig):
            for band in range(4):
                value = int.from_bytes(np.packbits(bits[band*16:(band+1)*16]).tobytes(), "big")
                buckets[(band, value)].append(start+j)
    candidates, skipped = set(), 0
    for members in buckets.values():
        if len(members) > 100:
            skipped += 1
            continue
        for a, i in enumerate(members):
            for j in members[a+1:]:
                candidates.add((i, j))
                if len(candidates) > 2_000_000:
                    raise ValueError("Near-duplicate candidate budget exceeded; audit blocked")
    def shingles(s):
        words = normalize(s).split()
        return set(zip(words, words[1:], words[2:])) or {tuple(words)}
    from functools import lru_cache
    @lru_cache(maxsize=512)
    def grams(i):
        return shingles(strip_publisher_artifacts(df.text.iloc[i]))
    edges = 0
    for i, j in sorted(candidates):
        a, b = grams(i), grams(j)
        if len(a & b) / len(a | b) >= .85:
            union(i, j)
            edges += 1
    groups = df.duplicate_group.tolist()
    df["duplicate_group"] = [groups[root(i)] for i in range(len(df))]
    bad = set(df.groupby("duplicate_group").label.nunique().loc[lambda x: x > 1].index)
    near_bad = int(df.duplicate_group.isin(bad).sum())
    df = df[~df.duplicate_group.isin(bad)]
    # Keep one representative per connected component so no near-duplicate crosses a split.
    df = df.sort_values(["duplicate_group", "date", "id"]).drop_duplicates("duplicate_group")
    return df.reset_index(drop=True), {
        "input_rows": before, "exact_duplicates_removed": exact_removed, "exact_contradictory_rows": contradictory,
        "near_candidates": len(candidates), "near_edges": edges, "oversized_buckets_skipped": skipped,
        "near_contradictory_rows": near_bad, "near_duplicates_removed": before-contradictory-exact_removed-near_bad-len(df),
        "retained": len(df), "class_counts": {str(k): int(v) for k,v in df.label.value_counts().items()},
        "missing_dates": int((df.date == "").sum()), "heuristic_not_exhaustive": True,
    }


def load_averitec(paths, size=500, seed=42):
    if size < 500 or size > 1000 or size % 2:
        raise ValueError("Claim benchmark size must be even and between 500 and 1000")
    rows, hashes = [], {}
    for path in map(Path, paths):
        hashes[str(path.name)] = digest(path)
        data = json.loads(path.read_text())
        if not isinstance(data, list):
            raise ValueError("Expected AVeriTeC list")
        for item in data:
            if item.get("label") not in LABELS or not normalize(item.get("claim") or ""):
                continue
            links = sorted({a["source_url"] for q in (item.get("questions") or [])
                            for a in (q.get("answers") or []) if url_ok(a.get("source_url"))})
            date = parse_date(item.get("claim_date"), dayfirst=True)
            if not links or not date or not url_ok(item.get("fact_checking_article")):
                continue
            claim = item["claim"]
            rows.append({"id": identity(claim), "text": claim, "label": LABELS[item["label"]],
                         "date": date, "publisher": item.get("reporting_source") or "",
                         "event_id": "", "duplicate_group": identity(claim),
                         "original_url": item.get("original_claim_url") or "",
                         "fact_check_url": item["fact_checking_article"], "evidence_urls": json.dumps(links),
                         "source_verdict": item["label"]})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No eligible AVeriTeC claims")
    contradictions = df.groupby("id").label.nunique()
    df = df[~df.id.isin(contradictions[contradictions > 1].index)].sort_values(["id", "fact_check_url"]).drop_duplicates("id")
    if any((df.label == label).sum() < size//2 for label in (0,1)):
        raise ValueError("Not enough provenance-complete claims per class")
    frozen = pd.concat([df[df.label == label].sample(n=size//2, random_state=seed) for label in (0,1)]).sort_values("id")
    return frozen, {"source": "https://fever.ai/dataset/averitec.html", "file_sha256": hashes,
                    "task": "claim-only transfer diagnostic, not article-level verification",
                    "seed": seed, "eligible_rows": len(df), "size": size,
                    "review_status": "dataset annotations, not independently reverified"}


def load_reviewed_articles(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not set(REVIEW_FIELDS) <= set(df.columns):
        raise ValueError(f"Required article fields: {REVIEW_FIELDS}")
    if df[REVIEW_FIELDS].apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("Required article provenance fields must not be empty")
    if not df.label.isin(["0","1"]).all() or not df.license_status.isin(["permitted", "research-use"]).all():
        raise ValueError("Invalid label or license_status")
    if not all(df[c].map(url_ok).all() for c in ["original_url", "fact_check_url", "evidence_url"]):
        raise ValueError("Invalid article provenance URL")
    if df.id.duplicated().any() or df.original_url.duplicated().any() or not df.text.map(normalize).str.len().gt(0).all():
        raise ValueError("Duplicate article ID/source or empty text")
    df["date"] = df.date.map(parse_date)
    if (df.date == "").any():
        raise ValueError("Invalid reviewed article date")
    df["label"] = df.label.astype(int)
    df, audit = deduplicate(df)
    if not 500 <= len(df) <= 1000 or df.label.value_counts().min() < 100 or df.label.nunique() != 2:
        raise ValueError("Reviewed benchmark requires 500–1000 unique articles and >=100 per class")
    return df, {"file_sha256": digest(path), "size": len(df),
                "review_status": "user-attested review; schema checked, external truth not independently verified",
                "deduplication": audit}


def write_dataset(frame, filename, manifest):
    frame.to_csv(filename, index=False)
    manifest["prepared_sha256"] = digest(filename)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--isot", type=Path, help="Official ZIP or directory containing True.csv/Fake.csv")
    p.add_argument("--download-isot", action="store_true")
    p.add_argument("--averitec", type=Path, nargs="+")
    p.add_argument("--download-averitec", action="store_true")
    p.add_argument("--reviewed-articles", type=Path)
    p.add_argument("--isot-metadata", type=Path, help="Reviewed ID-to-publisher/event metadata CSV")
    p.add_argument("--claim-size", type=int, default=500)
    p.add_argument("--out", type=Path, default=Path("data/research"))
    p.add_argument("--acknowledge-terms", action="store_true", help="Confirm authorization for local research use")
    args = p.parse_args()
    if not args.acknowledge_terms:
        p.error("Read dataset terms and acknowledge authorized use; raw data must not be committed")
    if not any([args.isot, args.download_isot, args.averitec, args.download_averitec, args.reviewed_articles]):
        p.error("Choose at least one real dataset")
    if args.isot and args.download_isot or args.averitec and args.download_averitec:
        p.error("Choose local source or download, not both")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if args.download_isot:
        args.isot = download(ISOT_URL, args.out / "isot.zip")
    if args.isot:
        data, info = load_isot(args.isot)
        data, info["deduplication"] = deduplicate(data)
        if args.isot_metadata:
            meta = pd.read_csv(args.isot_metadata, dtype=str, keep_default_na=False)
            required = {"id","publisher","event_id","reviewer","source_url"}
            if not required <= set(meta) or meta.id.duplicated().any() or not meta.source_url.map(url_ok).all() or meta.reviewer.str.strip().eq("").any():
                raise ValueError("Invalid reviewed metadata schema, reviewer or source URL")
            if not set(meta.id) <= set(data.id):
                raise ValueError("Metadata IDs must match deduplicated article IDs")
            data = data.drop(columns=["publisher","event_id"]).merge(meta[["id","publisher","event_id"]], on="id", how="left").fillna("")
            info["metadata"] = {"sha256":digest(args.isot_metadata),"reviews":"user-attested"}
        write_dataset(data, args.out / "isot.csv", info)
        manifest["isot"] = info
    if args.download_averitec:
        args.averitec = [download(AV_BASE + split + ".json", args.out / (split + ".json"), 100_000_000)
                         for split in ("train", "dev")]
    if args.averitec:
        data, info = load_averitec(args.averitec, args.claim_size)
        write_dataset(data, args.out / "claims.csv", info)
        manifest["claims"] = info
    if args.reviewed_articles:
        data, info = load_reviewed_articles(args.reviewed_articles)
        write_dataset(data, args.out / "articles.csv", info)
        manifest["articles"] = info
    # Prior entries remain hash-checked when loaded.
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
