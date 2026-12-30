"""Download immutable HF snapshots and cache deterministic training splits."""
import hashlib
import json
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile

from tqdm import tqdm

from common import EXTENSIONS, partition, read_image, select


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write beside the destination so replacement is atomic and readers see complete JSON.
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp)
    Path(tmp.name).replace(path)


def retry(operation, retries):
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    from huggingface_hub.errors import HfHubHTTPError

    for attempt in range(retries + 1):
        try:
            return operation()
        except (httpx.TransportError, HfHubHTTPError, RuntimeError) as exc:
            # Fail fast on most client errors, but retry timeouts and rate limits with backoff.
            response = getattr(exc, "response", None)
            if response is not None and response.status_code < 500 and response.status_code not in (408, 429):
                raise
            if attempt == retries:
                raise
            logging.warning("Retry %d after %s", attempt + 1, type(exc).__name__)
            time.sleep(2 ** min(attempt, 5))


def inventory(repo, cache, offline, retries):
    from huggingface_hub import HfApi

    path = cache / "indexes" / (fingerprint(repo) + ".json")
    if offline:
        if not path.exists():
            raise FileNotFoundError(f"Offline: run online once to index {repo}")
        return json.loads(path.read_text())
    info = retry(lambda: HfApi().dataset_info(repo), retries)
    # Pin the file list and downloads to the same commit even if the repository changes.
    index = dict(sha=info.sha, files=sorted(f.rfilename for f in info.siblings))
    save(path, index)
    return index


def fetch(repo, revision, filename, offline, retries):
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    args = dict(repo_id=repo, filename=filename, revision=revision, repo_type="dataset")
    local = try_to_load_from_cache(**args)
    if isinstance(local, str) and Path(local).is_file():
        return local
    if offline:
        raise FileNotFoundError(f"Offline: missing {repo}/{filename} at {revision}")
    return retry(lambda: hf_hub_download(**args), retries)


def download(pool, repo, index, names, offline, retries):
    tasks = {pool.submit(fetch, repo, index["sha"], name, offline, retries): name
             for name in names}
    result = {}
    for task in tqdm(as_completed(tasks), total=len(tasks), desc=repo, unit="file"):
        result[tasks[task]] = task.result()
    return result


def load_source(spec, index, files, offline, retries):
    repo = spec["id"]
    if spec.get("format") == "image_folder":
        prefix = spec["directory"].rstrip("/") + "/"
        return [f for f in index["files"]
                if f.startswith(prefix) and Path(f).suffix.lower() in EXTENSIONS]

    from datasets import Features, load_dataset
    split = spec.get("split", "train")
    names = [f for f in index["files"]
             if f.startswith(f"data/{split}") and f.endswith(".parquet")]
    if not names:
        raise ValueError(f"No Parquet for {repo} split {split}")
    paths = download(files, repo, index, names, offline, retries)
    kwargs = {}
    if repo == "Bingsu/Gameplay_Images":
        # These Parquet shards lack HF image and class metadata.
        info = fetch(repo, index["sha"], "dataset_infos.json", offline, retries)
        schema = json.loads(Path(info).read_text())["Bingsu--Gameplay_Images"]["features"]
        kwargs["features"] = Features.from_dict(schema)
    # Restore shard order after parallel downloads so cached row indices stay valid.
    return load_dataset("parquet", data_files={split: [paths[n] for n in names]},
                        split=split, **kwargs)


def image_hash(source, i):
    # Compare dimensions and decoded RGB pixels so file metadata cannot hide duplicates.
    image = read_image(source, i)
    return f"{image.size}:{hashlib.sha256(image.tobytes()).hexdigest()}"


def prepare(config):
    opts = config.get("download", {})
    prep = config.get("preprocessing", {})
    workers = opts.get("dataset_workers", 3)
    file_workers = opts.get("file_workers", 16)
    threads = prep.get("num_workers", 4)
    retries = opts.get("max_retries", 3)
    if any(type(n) is not int or n < 1 for n in (workers, file_workers, threads)):
        raise ValueError("Download and preprocessing workers must be positive integers")
    if type(retries) is not int or retries < 0:
        raise ValueError("max_retries must be a non-negative integer")
    offline = opts.get("offline", False)
    enabled = prep.get("cache_enabled", True)
    # HF libraries read these variables at first import.
    if opts.get("cache_dir"):
        os.environ["HF_HOME"] = str(Path(opts["cache_dir"]).expanduser().resolve())
    os.environ["HF_HUB_OFFLINE"] = str(int(offline))
    os.environ["HF_XET_HIGH_PERFORMANCE"] = str(int(opts.get("high_performance", True)))
    from huggingface_hub.constants import HF_HOME
    cache = Path(HF_HOME) / "minecraft-screenshot-classifier"
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    t = config["training"]
    rng = random.Random(t["seed"])
    entries, specs = [], {}
    for label, group in enumerate(("negative", "positive")):
        for spec in config["datasets"][group]:
            # Share one source across entries that select different subsets of the same data.
            key = fingerprint([spec["id"], spec.get("split", "train"),
                               spec.get("format", "parquet"), spec.get("directory")])
            specs[key] = spec
            entries.append((label, group, key, spec))

    repos = sorted({s["id"] for s in specs.values()})
    # Dataset workers wait for file downloads, so give downloads their own worker pool.
    with ThreadPoolExecutor(workers) as datasets, ThreadPoolExecutor(file_workers) as files:
        pending = {repo: datasets.submit(inventory, repo, cache, offline, retries)
                   for repo in repos}
        indexes = {repo: job.result() for repo, job in pending.items()}
        revisions = {repo: index["sha"] for repo, index in indexes.items()}
        # Include the split format version and all sampling inputs to invalidate stale manifests.
        signature = fingerprint([1, config["datasets"], revisions, t["seed"], t["validation_ratio"]])
        manifest = cache / "manifests" / (signature + ".json")
        hit = enabled and manifest.exists()
        pending = {key: datasets.submit(load_source, spec, indexes[spec["id"]],
                                        files, offline, retries) for key, spec in specs.items()}
        if hit:
            saved = json.loads(manifest.read_text())
        selections = []
        sources = {}
        for pos, (_, _, key, spec) in enumerate(entries):
            # Wait only for this entry so image downloads overlap Parquet loading.
            source = sources[key] = pending[key].result()
            selected = saved["selections"][pos] if hit else select(source, spec, rng)
            selections.append(selected)
            if isinstance(source, list):
                repo = spec["id"]
                # Fetch only selected images. Absolute paths already point to cached files.
                names = [source[i] for i in selected if not Path(source[i]).is_absolute()]
                paths = download(files, repo, indexes[repo], names, offline, retries)
                for i in selected:
                    source[i] = paths.get(source[i], source[i])
    if hit:
        logging.info("Using cached split %s", manifest)
        return sources, list(map(tuple, saved["train"])), list(map(tuple, saved["validation"])), saved["stats"]

    train, val, stats, seen = [], [], [], {}
    with ThreadPoolExecutor(threads) as pool:
        for (label, group, key, spec), selected in zip(entries, selections):
            repo = spec["id"]
            source = sources[key]
            path = cache / "hashes" / (fingerprint([key, revisions[repo]]) + ".json")
            hashes = json.loads(path.read_text()) if enabled and path.exists() else {}
            missing = [i for i in selected if str(i) not in hashes]
            if missing:
                jobs = {pool.submit(image_hash, source, i): i for i in missing}
                for job in tqdm(as_completed(jobs), total=len(jobs), desc=f"Hash {repo}", unit="img"):
                    hashes[str(jobs[job])] = job.result()
                if enabled:
                    save(path, hashes)
            # Check against all earlier sources before splitting so identical images cannot
            # appear in both sets. A conflicting label needs manual review.
            unique = []
            for i in selected:
                digest = hashes[str(i)]
                if digest in seen:
                    if seen[digest] != label:
                        raise ValueError(f"Conflicting labels: {repo} row {i}")
                    continue
                seen[digest] = label
                unique.append(i)
            a, b = partition(source, unique, t["validation_ratio"], rng)
            train.extend((key, i, label) for i in a)
            val.extend((key, i, label) for i in b)
            stats.append(dict(id=repo, revision=revisions[repo], group=group, selected=len(selected),
                              train=len(a), validation=len(b), duplicates=len(selected)-len(unique)))
            logging.info("%s", stats[-1])
    for rows in (train, val):
        if {row[2] for row in rows} != {0, 1}:
            raise ValueError("Both splits need both classes. Increase samples.")
    if enabled:
        save(manifest, dict(train=train, validation=val, stats=stats, selections=selections))
    return sources, train, val, stats
