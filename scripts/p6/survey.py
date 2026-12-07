"""6.2 axiom survey of one ontology (DOID, Mondo, or the toy fixture), run inside loco-p6onto.

  docker exec -u 1000:1000 -w /workspace loco-p6onto python scripts/p6/survey.py --ontology doid

Steps (approved approach, 2026-11-16):
  1. size and sha256 of the input against verification 1.5 (src/ontology/sources.py); stop on mismatch
  2. SPARQL counts on the released file with Jena (robot query, src/ontology/queries/*.rq),
     triple level, independent of the OWL API
  3. robot measure --metrics all: OWL API parsed-axiom metrics of the released file
  4. robot reason --reasoner ELK --remove-redundant-subclass-axioms true: coherence and the
     inferred direct hierarchy (written to the gitignored work directory)
  5. robot measure --reasoner ELK --metrics all-reasoner
  6. HermiT on DOID (both files) and the toy only: the same reason step, ancestor sets compared with ELK's
  7. analysis (src/ontology/survey.py): classes, multiple parents, depth, relations, disjointness
     axioms with their entailed-disjoint pairs, participating classes and their depths
Outputs in results/p6/survey/<key>/: survey.json, disjoint_axioms.tsv, relations_{own,all}.tsv,
measure_*.json, robot_log.txt, queries/*.tsv.gz (each query output gzipped when the gzip is at most
5 MB; otherwise only its sha256 is recorded).
"""
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.ontology import robot, sources, survey  # noqa: E402

QUERIES = REPO / "src" / "ontology" / "queries"
RELEASED_QUERIES = ["header", "classes", "subclass_named", "subclass_shape", "subclass_construct", "subclass_some",
                    "equivalent", "equivalent_some", "disjoint_pairwise", "disjoint_all", "disjoint_union",
                    "object_properties"]
REASONED_QUERIES = ["subclass_named", "equivalent"]
UPSTREAM_COMMIT = "e3fe10231a7a80308a4924050fb9c5eb6608f4fe"
GZIP_LIMIT = 5 * 1024 * 1024

TOY = sources.OntologySource(key="toy", filename="toy.owl", size=0, sha256="", ontology_iri="http://example.org/toy.owl",
                             version_iri="http://example.org/toy/releases/2026-11-17/toy.owl",
                             own_prefix="http://example.org/toy/TOY_")


def rel(path):
    """Path relative to the repository when it is inside it (results), else as given (tests)."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state():
    """Code version. Inside loco-p6onto the worktree's .git file points outside the mount, so
    scripts/p6/run_survey.sh passes the host's values as LOCO_CODE_GIT_HASH and LOCO_CODE_DIRTY."""
    if os.environ.get("LOCO_CODE_GIT_HASH"):
        return {"code_git_hash": os.environ["LOCO_CODE_GIT_HASH"],
                "dirty": os.environ.get("LOCO_CODE_DIRTY", "0").strip() not in ("", "0"), "code_git_source": "host"}

    def git(*a):
        try:
            return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    return {"code_git_hash": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "code_git_source": "container"}


IMPORT_RE = re.compile(rb'<owl:imports\s+rdf:resource="([^"]+)"')


def scan_imports(path, limit=2_000_000):
    """owl:imports IRIs in the RDF/XML header (first 2 MB), before ROBOT loads the file."""
    with open(path, "rb") as fh:
        head = fh.read(limit)
    return sorted({m.group(1).decode() for m in IMPORT_RE.finditer(head)})


def write_stub_catalog(imports, work):
    """An OASIS catalog mapping each import IRI to an empty local ontology with that IRI, so ROBOT
    loads the file as downloaded without its import closure and without network."""
    stubs = []
    lines = ['<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
             '<catalog prefer="public" xmlns="urn:oasis:names:tc:entity:xmlns:xml:catalog">']
    for i, iri in enumerate(imports):
        stub = work / f"import_stub_{i}.owl"
        stub.write_text('<?xml version="1.0"?>\n<rdf:RDF xmlns:owl="http://www.w3.org/2002/07/owl#" '
                        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
                        f'    <owl:Ontology rdf:about="{iri}"/>\n</rdf:RDF>\n')
        lines.append(f'    <uri name="{iri}" uri="{stub.name}"/>')
        stubs.append({"import": iri, "stub": rel(stub), "sha256": sha256_file(stub)})
    lines.append("</catalog>")
    catalog = work / "catalog-v001.xml"
    catalog.write_text("\n".join(lines) + "\n")
    return catalog, stubs


def with_catalog(args, catalog):
    """Insert --catalog after the ROBOT command name (a common option of every command)."""
    return [args[0], "--catalog", str(catalog), *args[1:]] if catalog else list(args)


def run_queries(input_path, names, work, tag, log, catalog=None):
    args = ["query", "--input", str(input_path)]
    outs = {}
    for name in names:
        out = work / f"{tag}_{name}.tsv"
        args += ["--query", str(QUERIES / f"{name}.rq"), str(out)]
        outs[name] = out
    rec = robot.run(with_catalog(args, catalog), log_path=log)
    return rec, {name: robot.read_tsv(p) for name, p in outs.items()}, outs


def gzip_copy(src, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / (src.name + ".gz")
    with open(src, "rb") as fin, open(dst, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        shutil.copyfileobj(fin, gz)
    if dst.stat().st_size > GZIP_LIMIT:
        dst.unlink()
        return None
    return rel(dst)


def closure(parents):
    """Ancestor set of every class (for comparing two reasoners' hierarchies)."""
    children = survey.children_map(parents)
    every = set(parents) | set(children)
    out = {}
    for c in every:
        seen, stack = set(), list(parents.get(c, ()))
        while stack:
            p = stack.pop()
            if p not in seen:
                seen.add(p)
                stack.extend(parents.get(p, ()))
        out[c] = seen - {c}
    return out


def write_tsv(path, rows, fields):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def analyse_scope(scope_name, scope, classes, asserted, inferred, inferred_children, axioms, released, own_prefix):
    depth = survey.depth_from_top(inferred, scope)
    longest = survey.longest_path_up(inferred, scope)
    cov, participating, per_axiom = survey.pair_coverage(axioms, inferred_children, scope)
    op_dist = survey.operand_distance(axioms, inferred_children, participating)
    rel = survey.relation_table(released["subclass_some"], released["equivalent_some"], released["object_properties"], scope)
    eq_named = sum(1 for r in released["equivalent"] if r["c"] in scope and r["e"] and not r["e"].startswith("_:"))
    eq_anon = sum(1 for r in released["equivalent"] if r["c"] in scope and r["e"] and r["e"].startswith("_:"))
    logical_def = len({r["c"] for r in released["equivalent_some"] if r["c"] in scope})
    return {
        "scope": scope_name,
        "classes": len(scope),
        "asserted_named_subclass_edges": sum(len(asserted.get(c, ())) for c in scope),
        "asserted_multiple_parents": survey.multiple_parents(asserted, scope),
        "inferred_named_subclass_edges": sum(len(inferred.get(c, ())) for c in scope),
        "inferred_multiple_parents": survey.multiple_parents(inferred, scope),
        "inferred_depth_histogram": survey.histogram([depth[c] for c in scope if c in depth]),
        "inferred_depth_unreached": sum(1 for c in scope if c not in depth),
        "longest_path_up_at_least": {str(d): sum(1 for c in scope if longest[c] >= d) for d in (1, 2, 3, 4)},
        "equivalent_named_named_triples": eq_named,
        "equivalent_named_anonymous_triples": eq_anon,
        "classes_with_logical_definition_some": logical_def,
        "relations": rel,
        "disjointness": cov,
        "disjoint_participants_depth_histogram": survey.histogram([depth[c] for c in participating if c in depth]),
        "disjoint_participants_operand_distance_histogram": survey.histogram([op_dist[c] for c in participating if c in op_dist], cap=5),
        "disjoint_participants_longest_path_up_at_least": {str(d): sum(1 for c in participating if longest.get(c, 0) >= d) for d in (1, 2, 3)},
        "_per_axiom": per_axiom,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ontology", required=True, choices=["doid", "doid-merged", "mondo", "toy"])
    ap.add_argument("--out-dir", type=Path, help="default results/p6/survey/<key>")
    ap.add_argument("--work-dir", type=Path, help="default data/work/p6/<key> (gitignored)")
    ap.add_argument("--hermit", choices=["auto", "yes", "no"], default="auto", help="auto: DOID and toy only")
    ap.add_argument("--imports", choices=["stub", "resolve"], default="stub",
                    help="stub: map every owl:imports to an empty local ontology (file as downloaded, no import "
                         "closure, no network); resolve: let ROBOT fetch them (fails offline)")
    args = ap.parse_args(argv)

    if args.ontology == "toy":
        src, input_path = TOY, REPO / "tests" / "fixtures" / "p6" / "toy.owl"
    else:
        src = sources.ONTOLOGIES[args.ontology]
        input_path = src.path(REPO)
    out = args.out_dir or REPO / "results" / "p6" / "survey" / src.key
    work = args.work_dir or REPO / "data" / "work" / "p6" / src.key
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    log = out / "robot_log.txt"
    log.write_text("")
    use_hermit = args.hermit == "yes" or (args.hermit == "auto" and src.key in ("doid", "doid-merged", "toy"))

    t_start = time.monotonic()
    rec = {"run_id": f"6.2_survey_{src.key}", "phase": "6", "task": "6.2",
           "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           **git_state(), "upstream_commit": UPSTREAM_COMMIT, "machine": platform.node(),
           "container": os.environ.get("HOSTNAME", ""), "env_lock": "env/lock-spark.txt plus 6.1 toolchain",
           "input": rel(input_path), "own_prefix": src.own_prefix,
           "robot_version": robot.version(), "java_args": os.environ.get("ROBOT_JAVA_ARGS", ""),
           "robot_jar_sha256": sha256_file(robot.jar_path()), "robot_calls": []}

    def call(record):
        rec["robot_calls"].append({k: v for k, v in record.items() if k not in ("stdout", "stderr", "stderr_tail")})
        return record

    # 1. Input check.
    size, digest = input_path.stat().st_size, sha256_file(input_path)
    rec["input_size"], rec["input_sha256"] = size, digest
    if src.key != "toy" and (size != src.size or digest != src.sha256):
        raise SystemExit(f"input check failed: size {size} sha256 {digest}, expected {src.size} {src.sha256}")
    rec["input_check"] = "pass" if src.key != "toy" else "fixture, not pinned"
    imports = scan_imports(input_path)
    catalog = None
    rec["imports_handling"] = {"mode": args.imports, "imports_in_header": imports, "stubs": []}
    if imports and args.imports == "stub":
        catalog, rec["imports_handling"]["stubs"] = write_stub_catalog(imports, work)
        rec["imports_handling"]["catalog"] = rel(catalog)
        rec["variant"] = f"{src.filename} as downloaded, without its import closure (imports mapped to empty stubs)"
    else:
        rec["variant"] = f"{src.filename} as downloaded" + (" with imports resolved by ROBOT" if imports else "")
    R = lambda a: with_catalog(a, catalog)  # noqa: E731

    # 2. SPARQL on the released file.
    r, released, released_files = run_queries(input_path, RELEASED_QUERIES, work, "released", log, catalog)
    call(r)
    header = released["header"]
    rec["header"] = {"ontology_iri": sorted({h["ont"] for h in header if h["ont"]}),
                     "version_iri": sorted({h["version"] for h in header if h["version"]}),
                     "imports": sorted({h["import"] for h in header if h["import"]})}

    # 3. OWL API metrics.
    call(robot.run(R(["measure", "--input", str(input_path), "--metrics", "all", "--format", "json",
                    "--output", str(out / "measure_asserted.json")]), log_path=log))
    m_asserted = json.loads((out / "measure_asserted.json").read_text())["metrics"]

    # 4. ELK.
    elk_owl = work / "reasoned_elk.owl"
    r = call(robot.run(R(["reason", "--reasoner", "ELK", "--remove-redundant-subclass-axioms", "true",
                          "--input", str(input_path), "--output", str(elk_owl)]), log_path=log, check=False))
    rec["elk"] = {"exit": r["exit"], "unsatisfiable": robot.unsatisfiable_from_log(r["stdout"] + r["stderr"])}
    if r["exit"] != 0:
        rec["status"] = "stopped: ELK reason failed"
        (out / "survey.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        raise SystemExit(f"robot reason ELK exit {r['exit']}; see {log}")
    r, reasoned, reasoned_files = run_queries(elk_owl, REASONED_QUERIES, work, "elk", log, catalog)
    call(r)

    # 5. Reasoner metrics.
    r = call(robot.run(R(["measure", "--reasoner", "ELK", "--input", str(input_path), "--metrics", "all-reasoner",
                          "--format", "json", "--output", str(out / "measure_reasoner_elk.json")]), log_path=log, check=False))
    rec["measure_reasoner_elk_exit"] = r["exit"]

    # 6. HermiT cross-check of the hierarchy.
    if use_hermit:
        h_owl = work / "reasoned_hermit.owl"
        r = call(robot.run(R(["reason", "--reasoner", "HermiT", "--remove-redundant-subclass-axioms", "true",
                              "--input", str(input_path), "--output", str(h_owl)]), log_path=log, check=False))
        rec["hermit"] = {"exit": r["exit"], "unsatisfiable": robot.unsatisfiable_from_log(r["stdout"] + r["stderr"])}
        if r["exit"] == 0:
            r, hres, _ = run_queries(h_owl, REASONED_QUERIES, work, "hermit", log, catalog)
            call(r)
            a = closure(survey.add_equivalences(survey.parents_map(reasoned["subclass_named"]), reasoned["equivalent"]))
            b = closure(survey.add_equivalences(survey.parents_map(hres["subclass_named"]), hres["equivalent"]))
            keys = set(a) | set(b)
            pairs_a = sum(len(v) for v in a.values())
            pairs_b = sum(len(v) for v in b.values())
            diff = sorted(k for k in keys if a.get(k, set()) != b.get(k, set()))
            rec["hermit"].update({"ancestor_pairs_elk": pairs_a, "ancestor_pairs_hermit": pairs_b,
                                  "classes_with_different_ancestors": len(diff), "first_differences": diff[:20]})

    # 7. Analysis.
    classes = survey.class_table(released["classes"])
    scopes = survey.scopes(classes, src.own_prefix)
    asserted = survey.parents_map(released["subclass_named"])
    inferred = survey.add_equivalences(survey.parents_map(reasoned["subclass_named"]), reasoned["equivalent"])
    inferred_children = survey.children_map(inferred)
    axioms = survey.disjoint_axioms(released["disjoint_pairwise"], released["disjoint_all"], released["disjoint_union"])

    shape = {(r["s_named"], r["o_named"]): r["n"] for r in released["subclass_shape"]}
    eq = released["equivalent"]
    rec["agreement"] = {
        "owlapi_class_count": m_asserted.get("class_count"),
        "jena_named_owl_class": len(classes),
        "owlapi_SubClassOf": m_asserted.get("axiom_type_count", {}).get("SubClassOf", 0),
        "jena_subClassOf_triples": sum(shape.values()),
        "jena_subClassOf_named_named": shape.get((True, True), 0),
        "jena_subClassOf_named_anonymous": shape.get((True, False), 0),
        "jena_subClassOf_anonymous_subject": shape.get((False, True), 0) + shape.get((False, False), 0),
        "owlapi_EquivalentClasses": m_asserted.get("axiom_type_count", {}).get("EquivalentClasses", 0),
        "jena_equivalentClass_triples": len(eq),
        "jena_equivalentClass_named_named": sum(1 for r in eq if not r["c"].startswith("_:") and not r["e"].startswith("_:")),
        "jena_equivalentClass_named_anonymous": sum(1 for r in eq if not r["c"].startswith("_:") and r["e"].startswith("_:")),
        "owlapi_DisjointClasses": m_asserted.get("axiom_type_count", {}).get("DisjointClasses", 0),
        "jena_disjointWith_triples": len(released["disjoint_pairwise"]),
        "jena_AllDisjointClasses_nodes": len({r["ax"] for r in released["disjoint_all"]}),
        "owlapi_DisjointUnion": m_asserted.get("axiom_type_count", {}).get("DisjointUnion", 0),
        "jena_disjointUnionOf": len({r["c"] for r in released["disjoint_union"]}),
        "owlapi_obj_property_count": m_asserted.get("obj_property_count"),
        "jena_owl_ObjectProperty": len({r["p"] for r in released["object_properties"]}),
        "owlapi_multiple_inheritance_count": m_asserted.get("multiple_inheritance_count"),
        "owlapi_gci_count": m_asserted.get("gci_count"),
    }
    rec["owlapi"] = {k: m_asserted.get(k) for k in ("axiom_type_count", "class_expression_count", "expressivity",
                                                     "owl2_el", "owl2_dl", "ontology_iri", "ontology_version_iri",
                                                     "valid_imports", "axiom_count", "logical_axiom_count")}
    rec["subclass_superclass_constructs"] = {r["construct"]: r["n"] for r in released["subclass_construct"]}
    rec["class_counts"] = survey.class_counts(classes, src.own_prefix)

    results = {}
    for name in ("own", "all"):
        results[name] = analyse_scope(name, scopes[name], classes, asserted, inferred, inferred_children, axioms, released, src.own_prefix)
    # Per-axiom table (both scopes side by side) and relation tables.
    label = lambda c: "; ".join(sorted(classes.get(c, {}).get("labels", ())))  # noqa: E731
    rows = []
    for ax_own, ax_all, ax in zip(results["own"]["_per_axiom"], results["all"]["_per_axiom"], axioms):
        rows.append({"axiom": ax["id"], "kind": ax["kind"], "operands": ax["operands"],
                     "operand_labels": [label(o) for o in ax["operands"]],
                     "operand_namespaces": [survey.namespace(o) for o in ax["operands"]],
                     "operand_deprecated": [classes.get(o, {}).get("deprecated", None) for o in ax["operands"]],
                     "anonymous_operands": ax_own["anonymous_operands"],
                     "descendants_own": ax_own["operand_descendants_in_scope"],
                     "descendants_all": ax_all["operand_descendants_in_scope"],
                     "pairs_own_with_repeats": ax_own["pairs_in_scope_with_repeats"],
                     "pairs_all_with_repeats": ax_all["pairs_in_scope_with_repeats"]})
    rows.sort(key=lambda r: (-r["pairs_own_with_repeats"], -r["pairs_all_with_repeats"], r["axiom"]))
    write_tsv(out / "disjoint_axioms.tsv", rows, list(rows[0]) if rows else ["axiom"])
    for name in ("own", "all"):
        res = results[name]
        write_tsv(out / f"relations_{name}.tsv", res["relations"],
                  ["property", "label", "subclass_some", "equivalent_some", "subject_classes", "filler_namespaces"])
        res.pop("_per_axiom")
        res["relations_top"] = res.pop("relations")[:15]
    rec["scopes"] = results

    # Query outputs as evidence.
    rec["query_outputs"] = {}
    for tag, files in (("released", released_files), ("elk", reasoned_files)):
        for name, path in files.items():
            rec["query_outputs"][f"{tag}_{name}"] = {"sha256": sha256_file(path), "rows": sum(1 for _ in open(path)) - 1,
                                                     "gz": gzip_copy(path, out / "queries")}
    rec["wall_s"] = round(time.monotonic() - t_start, 1)
    rec["peak_rss_gb_max_robot_call"] = max(c["peak_rss_gb"] for c in rec["robot_calls"])
    rec["status"] = "complete"
    (out / "survey.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=sorted) + "\n")
    print(json.dumps({"survey": src.key, "wall_s": rec["wall_s"], "out": rel(out)}))


if __name__ == "__main__":
    main()
