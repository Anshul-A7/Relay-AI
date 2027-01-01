"""Find exact aggregate_sha256 formula from baseline_inventory.json and re-verify all 8 artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(r"C:\Relay")
INV_PATH = ROOT / "audit/baseline/2027-01-01/baseline_inventory.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    inv = json.loads(INV_PATH.read_text(encoding="utf-8"))
    rec_p = inv["protected_artifacts"]["models/perception"]
    d_p = ROOT / rec_p["path"]
    files_p = sorted((f for f in d_p.rglob("*") if f.is_file()), key=lambda x: str(x.relative_to(d_p)).replace("\\", "/"))
    exp = rec_p["aggregate_sha256"]
    candidates = {
        "rel_posix:sz:sha_nl": lambda r, sz, h, full: f"{r}:{sz}:{h}\n",
        "rel_posix:sha_nl": lambda r, sz, h, full: f"{r}:{h}\n",
        "rel_posix:sha": lambda r, sz, h, full: f"{r}:{h}",
        "rel_posix:sz:sha": lambda r, sz, h, full: f"{r}:{sz}:{h}",
        "rel_bs:sha_nl": lambda r, sz, h, full: f"{r.replace('/', chr(92))}:{h}\n",
        "rel_bs:sz:sha_nl": lambda r, sz, h, full: f"{r.replace('/', chr(92))}:{sz}:{h}\n",
        "sha_nl": lambda r, sz, h, full: f"{h}\n",
        "sha": lambda r, sz, h, full: h,
        "sha_space_rel_nl": lambda r, sz, h, full: f"{h}  {r}\n",
        "rel_posix_space_sha_nl": lambda r, sz, h, full: f"{r} {h}\n",
        "rel_posix_pipe_sz_pipe_sha_nl": lambda r, sz, h, full: f"{r}|{sz}|{h}\n",
        "full_rel:sz:sha_nl": lambda r, sz, h, full: f"{full}:{sz}:{h}\n",
        "full_rel:sha_nl": lambda r, sz, h, full: f"{full}:{h}\n",
        "full_rel_bs:sha_nl": lambda r, sz, h, full: f"{full.replace('/', chr(92))}:{h}\n",
    }
    matched_name = None
    for name, fn in candidates.items():
        hh = hashlib.sha256()
        for f in files_p:
            rel = f.relative_to(d_p).as_posix()
            full = f.relative_to(ROOT).as_posix()
            hh.update(fn(rel, f.stat().st_size, sha256_file(f), full).encode("utf-8"))
        if hh.hexdigest() == exp:
            matched_name = name
            break
    print("MATCHED AGGREGATE FORMAT:", matched_name)
    if matched_name is None:
        # Try JSON dumps or per-file double-hash patterns
        for name, s in [
            ("json_rel_sha", json.dumps({f.relative_to(d_p).as_posix(): sha256_file(f) for f in files_p}, sort_keys=True)),
            ("raw_bytes_concat", None),
        ]:
            if s is not None:
                if hashlib.sha256(s.encode("utf-8")).hexdigest() == exp:
                    matched_name = name
                    break
        print("FALLBACK MATCH:", matched_name)
    if matched_name and matched_name in candidates:
        fn = candidates[matched_name]
        all_ok = True
        results = {}
        for name, rec in inv["protected_artifacts"].items():
            p = ROOT / rec["path"]
            if "file_count" in rec:
                files = sorted((f for f in p.rglob("*") if f.is_file()), key=lambda x: str(x.relative_to(p)).replace("\\", "/"))
                hh = hashlib.sha256()
                total = 0
                for f in files:
                    sz = f.stat().st_size
                    total += sz
                    hh.update(fn(f.relative_to(p).as_posix(), sz, sha256_file(f), f.relative_to(ROOT).as_posix()).encode("utf-8"))
                agg = hh.hexdigest()
                ok = len(files) == rec["file_count"] and total == rec["total_bytes"] and agg == rec["aggregate_sha256"]
                results[name] = {
                    "ok": ok,
                    "file_count": f"{len(files)}/{rec['file_count']}",
                    "total_bytes": f"{total}/{rec['total_bytes']}",
                    "expected_aggregate_sha256": rec["aggregate_sha256"],
                    "actual_aggregate_sha256": agg,
                }
            else:
                sz = p.stat().st_size
                dig = sha256_file(p)
                ok = sz == rec["bytes"] and dig == rec["sha256"]
                results[name] = {"ok": ok, "bytes": f"{sz}/{rec['bytes']}", "sha256": dig}
            all_ok &= ok
            print(f"{name:32s} => {'UNCHANGED' if ok else 'CHANGED!'}")
        print("ALL PROTECTED ARTIFACTS UNCHANGED:", all_ok)
        (ROOT / "audit/baseline/2027-01-01/final_verification.json").write_text(
            json.dumps({"format": matched_name, "all_unchanged": all_ok, "artifacts": results}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
