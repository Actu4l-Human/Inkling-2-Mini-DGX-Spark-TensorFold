#!/usr/bin/env python3
"""Resolve a Hub revision, verify its runtime files, and keep immutable-by-convention snapshots.

No Python package dependency. Requires curl (already used by the upstream recipe).
Only files in the fixed TensorFold runtime manifest are downloaded. stdout is reserved
for the four values consumed by config.sh; status goes to stderr.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import quote

from checkpoint_cache import advise_fd, evict

HUB = "https://huggingface.co"
TARGET = "model-00001-of-00001.safetensors"
MTP = "mtp.safetensors"
MANIFEST = ".unbound-manifest.json"


def report(msg):
    print("[unbound-sync] " + msg, file=sys.stderr)


def hexid(value, n):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{" + str(n) + "}", value)


def check_repo(repo):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or any(
        p in (".", "..") for p in repo.split("/")
    ):
        raise ValueError("invalid Hugging Face repo ID")


def curl(url, out=None):
    args = ["curl", "--fail", "--silent", "--show-error", "--location",
            "--retry", "4", "--retry-delay", "2", "--connect-timeout", "20"]
    if os.environ.get("HF_TOKEN"):
        args += ["-H", "Authorization: Bearer " + os.environ["HF_TOKEN"]]
    if out is None:
        args += ["--max-time", "120"]
    else:
        args += ["--continue-at", "-", "--output", str(out)]
    # curl does not forward Authorization to cross-origin redirects by default.
    # Do not include the command line (which might contain a token) in errors.
    r = subprocess.run(args + [url], stdout=subprocess.PIPE, check=False)
    if r.returncode:
        raise RuntimeError("curl failed (exit %d) for %s" % (r.returncode, url))
    return r.stdout


def file_spec(entry):
    lfs = entry.get("lfs")
    if lfs:
        digest = lfs.get("sha256") or lfs.get("oid")
        if isinstance(digest, str):
            digest = digest.removeprefix("sha256:")
        size = lfs.get("size", entry.get("size"))
        algorithm = "sha256"
        if not hexid(digest, 64):
            raise ValueError("missing LFS SHA-256 for " + entry["rfilename"])
    else:
        size = entry.get("size")
        digest = entry.get("blobId") or entry.get("blob_id")
        algorithm = "git-sha1"
        if not hexid(digest, 40):
            raise ValueError("missing Git blob ID for " + entry["rfilename"])
    if type(size) is not int or size <= 0:
        raise ValueError("missing/invalid size for " + entry["rfilename"])
    return {"size": size, "digest": digest, "algorithm": algorithm}


def resolve(repo, ref, names):
    url = HUB + "/api/models/" + quote(repo, safe="/") + "/revision/" + quote(ref, safe="") + "?blobs=true"
    info = json.loads(curl(url))
    revision = info.get("sha")
    if not hexid(revision, 40):
        raise ValueError("Hub returned no valid commit SHA")
    entries = {f["rfilename"]: f for f in info.get("siblings", [])}
    missing = [n for n in names if n not in entries]
    if missing:
        raise ValueError("unsupported checkpoint layout; missing " + ", ".join(missing))
    specs = {n: file_spec(entries[n]) for n in names}
    for n in (TARGET, MTP):
        if specs[n]["algorithm"] != "sha256":
            raise ValueError("weight file is missing a published SHA-256: " + n)
    return {"repo": repo, "revision": revision, "files": specs}


def atomic_json(path, data):
    # Same directory so publication is an atomic rename.
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def stamp(path):
    try:
        if path.is_symlink() or not path.is_file():
            return None
        st = path.stat()
        return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev]
    except OSError:
        return None


def matches(path, spec, saved=None):
    before = stamp(path)
    if before is None or before[0] != spec["size"]:
        return False
    if saved == before:
        return True
    if spec["algorithm"] == "sha256":
        h = hashlib.sha256()
    else:
        h = hashlib.sha1()
        h.update(("blob %d\0" % before[0]).encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
        if spec["size"] >= 64 * 1024 * 1024:
            advise_fd(f.fileno())
    return h.hexdigest() == spec["digest"] and before == stamp(path)


def current_pointer(root, repo, ref):
    # Store separate pointers for different refs/repositories, not a shared "latest" marker.
    key = hashlib.sha256((repo + "\0" + ref).encode()).hexdigest()[:24]
    return root / (".current-" + key + ".json")


def snapshot_dir(root, revision):
    if not hexid(revision, 40):
        raise ValueError("invalid snapshot revision")
    return root / "snapshots" / revision


def cached_manifest(root, repo, ref, names):
    pointer = read_json(current_pointer(root, repo, ref))
    revision = ref if hexid(ref, 40) else (pointer or {}).get("revision")
    if not revision:
        raise ValueError("no cached snapshot for this ref; run with MODEL_FETCH=1 first")
    dest = snapshot_dir(root, revision)
    data = read_json(dest / MANIFEST)
    if not isinstance(data, dict) or data.get("repo") != repo or data.get("revision") != revision:
        raise ValueError("cached snapshot manifest missing or invalid")
    specs = data.get("files", {})
    if set(specs) != set(names):
        raise ValueError("cached checkpoint file manifest does not match this engine")
    for n, spec in specs.items():
        alg = spec.get("algorithm")
        if alg not in ("sha256", "git-sha1") or not hexid(spec.get("digest"), 64 if alg == "sha256" else 40):
            raise ValueError("invalid cached hash for " + n)
        if n in (TARGET, MTP) and alg != "sha256":
            raise ValueError("invalid cached weight hash for " + n)
        if not matches(dest / n, spec, data.get("verified", {}).get(n)):
            raise ValueError("cached file missing or corrupt: " + n + "; sync online to repair")
    return dest, data


def validate_layout(dest):
    cfg = json.loads((dest / "config.json").read_text())
    q = cfg.get("quantization_config") or {}
    text = cfg.get("text_config") or {}
    loop = text.get("loop_config") or {}
    if (cfg.get("model_type") != "inkling2_loop" or str(q.get("quant_method", "")).lower() != "modelopt"
            or text.get("num_hidden_layers") != 24 or loop.get("core_start") != 6
            or loop.get("core_end") != 18 or loop.get("num_passes") != 3 or not cfg.get("mtp_config")):
        raise ValueError("latest checkpoint architecture is incompatible with the current Inkling TensorFold recipe")
    index = json.loads((dest / "model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != {TARGET}:
        raise ValueError("latest checkpoint shard layout is incompatible with this recipe")


def sync(root, repo, ref, import_dir, names, mode):
    check_repo(repo)
    root = root.expanduser().resolve()
    import_dir = import_dir.expanduser().resolve()
    if mode == "cached":
        dest, data = cached_manifest(root, repo, ref, names)
        validate_layout(dest)
        return dest, data
    if mode == "plan":
        data = resolve(repo, ref, names)
        return snapshot_dir(root, data["revision"]), data
    if mode != "sync":
        raise ValueError("invalid sync mode")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".sync.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = resolve(repo, ref, names)
        revision = data["revision"]
        dest = snapshot_dir(root, revision)
        dest.mkdir(parents=True, exist_ok=True)
        existing = read_json(dest / MANIFEST) or {}
        old = read_json(current_pointer(root, repo, ref)) or {}
        prior = None
        if hexid(old.get("revision"), 40):
            prior = snapshot_dir(root, old["revision"])
        previous = read_json(prior / MANIFEST) if prior is not None else None
        verified = {}
        report("resolved %s@%s (%s)" % (repo, revision, ref))
        # Download config/index first, so incompatible releases fail before downloading weights.
        order = ["config.json", "model.safetensors.index.json"] + [
            n for n in names if n not in ("config.json", "model.safetensors.index.json", TARGET, MTP)
        ] + [MTP, TARGET]
        for n in order:
            spec = data["files"][n]
            path = dest / n
            saved = existing.get("verified", {}).get(n) if existing.get("files", {}).get(n) == spec else None
            if not matches(path, spec, saved):
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_name(path.name + ".part")
                # Reuse the old snapshot or legacy download only after checking its content.
                candidates = [root / n, import_dir / n]
                if prior is not None and prior != dest:
                    candidates.insert(0, prior / n)
                for candidate in candidates:
                    old_stamp = None
                    if prior is not None and candidate == prior / n and previous and previous.get("files", {}).get(n) == spec:
                        old_stamp = previous.get("verified", {}).get(n)
                    if matches(candidate, spec, old_stamp):
                        report("reusing " + n + " from " + str(candidate.parent))
                        # Reflink when supported; otherwise copy, never modify older snapshots in place.
                        partial.unlink(missing_ok=True)
                        subprocess.run(["cp", "--reflink=auto", "--", str(candidate), str(partial)], check=True)
                        if n in (TARGET, MTP):
                            evict(candidate)
                        break
                if not matches(partial, spec):
                    if partial.exists() and partial.stat().st_size >= spec["size"]:
                        partial.unlink()
                    report("downloading " + n)
                    url = HUB + "/" + quote(repo, safe="/") + "/resolve/" + revision + "/" + quote(n, safe="/")
                    curl(url, partial)
                if not matches(partial, spec):
                    partial.unlink(missing_ok=True)
                    raise ValueError("download failed published hash/size verification: " + n)
                if n in (TARGET, MTP):
                    evict(partial, flush=True)
                os.replace(partial, path)
            verified[n] = stamp(path)
            if n == "model.safetensors.index.json":
                validate_layout(dest)
        data["verified"] = verified
        atomic_json(dest / MANIFEST, data)
        atomic_json(current_pointer(root, repo, ref), {"repo": repo, "ref": ref, "revision": revision})
        report("checkpoint verified: " + str(dest))
        return dest, data


def main():
    mode, root, repo, ref, import_dir, *names = sys.argv[1:]
    try:
        if any(Path(n).is_absolute() or ".." in Path(n).parts for n in names):
            raise ValueError("invalid runtime manifest")
        dest, data = sync(Path(root), repo, ref, Path(import_dir), names, mode)
        print(dest)
        print(data["revision"])
        print(data["files"][TARGET]["digest"])
        print(data["files"][MTP]["digest"])
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as e:
        report(str(e))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
