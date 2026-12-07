"""6.2: structural counts from the raw RDF/XML (stdlib parser), independent of the OWL API.

  python scripts/p6/rdfxml_counts.py --ontology doid|doid-merged|mondo|toy [--out <json>]

Checks size and sha256 against src/ontology/sources.py first (not for the toy), then writes
results/p6/survey/<key>/rdfxml_counts.json. Definitions in src/ontology/rdfxml_counts.py.
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.ontology import rdfxml_counts, sources  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ontology", required=True, choices=["doid", "doid-merged", "mondo", "toy"])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.ontology == "toy":
        path, expected = REPO / "tests" / "fixtures" / "p6" / "toy.owl", None
    else:
        expected = sources.ONTOLOGIES[args.ontology]
        path = expected.path(REPO)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected is not None and (path.stat().st_size != expected.size or digest != expected.sha256):
        raise SystemExit(f"input check failed for {path}: {digest}")
    t0 = time.monotonic()
    counts = rdfxml_counts.count(path)
    rec = {"task": "6.2", "input": str(path.relative_to(REPO)), "input_sha256": digest,
           "parser": f"xml.etree.ElementTree.iterparse, Python {sys.version.split()[0]}",
           "code_git_hash": os.environ.get("LOCO_CODE_GIT_HASH", ""),
           "dirty": os.environ.get("LOCO_CODE_DIRTY", "0").strip() not in ("", "0"),
           "wall_s": round(time.monotonic() - t0, 1),
           "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 3),
           "counts": counts}
    out = args.out or REPO / "results" / "p6" / "survey" / args.ontology / "rdfxml_counts.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"ontology": args.ontology, "wall_s": rec["wall_s"], **{k: v for k, v in counts.items() if k != "imports"}}))


if __name__ == "__main__":
    main()
