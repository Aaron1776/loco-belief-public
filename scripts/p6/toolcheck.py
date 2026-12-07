"""6.1 tooling check inside loco-p6onto: versions and the toy fixture through ROBOT, ELK and HermiT.

  docker exec -u 1000:1000 -w /workspace loco-p6onto python scripts/p6/toolcheck.py

Checks (each recorded with its expected and measured value; exit 1 if any fails):
  versions     java -version, ROBOT --version, robot.jar sha256 against src/ontology/sources.py
  measure      OWL API axiom counts of tests/fixtures/p6/toy.owl (11 classes, 9 SubClassOf,
               1 EquivalentClasses, 2 DisjointClasses: one owl:disjointWith, one AllDisjointClasses)
  reason       ELK and HermiT each infer TOY_0010 SubClassOf TOY_0004 and TOY_0009 (from the
               equivalence), exit 0 on the coherent toy
  probes       toy plus toy_probes.owl through robot explain --mode unsatisfiability
               --unsatisfiable list: PRB_1 and PRB_2 (entailed disjoint) listed, PRB_3 not; ELK and HermiT
  incoherent   toy plus toy_incoherent.owl: robot reason exits non-zero and names TOY_0006
Output: results/p6/toolcheck/toolcheck.json and robot_log.txt
"""
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.ontology import robot, sources  # noqa: E402

FIX = REPO / "tests" / "fixtures" / "p6"
T = "http://example.org/toy/TOY_"
P = "http://example.org/probe/PRB_"


def subclass_edges(owl_path, work, log):
    out = Path(work) / (Path(owl_path).stem + "_subclass.tsv")
    robot.run(["query", "--input", str(owl_path), "--query", str(REPO / "src/ontology/queries/subclass_named.rq"), str(out)],
              log_path=log)
    return {(r["c"], r["p"]) for r in robot.read_tsv(out)}


def run_checks(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "robot_log.txt"
    log.write_text("")
    checks = []

    def check(name, expected, measured):
        checks.append({"check": name, "expected": expected, "measured": measured, "pass": expected == measured})

    java = subprocess.run(["java", "-version"], capture_output=True, text=True)
    jar_sha = hashlib.sha256(Path(robot.jar_path()).read_bytes()).hexdigest()
    versions = {"java_version": (java.stderr or java.stdout).strip().splitlines(), "robot_version": robot.version(),
                "robot_jar": robot.jar_path(), "robot_jar_sha256": jar_sha,
                "robot_java_args": os.environ.get("ROBOT_JAVA_ARGS", ""), "robot_bundled_from_pom": sources.ROBOT_BUNDLED}
    check("robot.jar sha256", sources.ROBOT_SHA256, jar_sha)
    check("ROBOT version", "ROBOT version " + sources.ROBOT_VERSION.lstrip("v"), versions["robot_version"])

    with tempfile.TemporaryDirectory() as work:
        m_path = Path(work) / "measure.json"
        robot.run(["measure", "--input", str(FIX / "toy.owl"), "--metrics", "all", "--format", "json", "--output", str(m_path)],
                  log_path=log)
        m = json.loads(m_path.read_text())["metrics"]
        atc = m["axiom_type_count"]
        check("measure class_count", 11, m["class_count"])
        check("measure SubClassOf", 9, atc.get("SubClassOf"))
        check("measure EquivalentClasses", 1, atc.get("EquivalentClasses"))
        check("measure DisjointClasses", 2, atc.get("DisjointClasses"))
        check("measure obj_property_count", 1, m["obj_property_count"])

        for reasoner in ("ELK", "HermiT"):
            owl = Path(work) / f"toy_{reasoner}.owl"
            rec = robot.run(["reason", "--reasoner", reasoner, "--remove-redundant-subclass-axioms", "true",
                             "--input", str(FIX / "toy.owl"), "--output", str(owl)], log_path=log, check=False)
            check(f"{reasoner} reason exit (coherent toy)", 0, rec["exit"])
            edges = subclass_edges(owl, work, log) if rec["exit"] == 0 else set()
            check(f"{reasoner} infers TOY_0010 SubClassOf TOY_0004, TOY_0009",
                  [[T + "0010", T + "0004"], [T + "0010", T + "0009"]],
                  sorted([list(e) for e in edges if e[0] == T + "0010"]))

            listing = Path(work) / f"unsat_{reasoner}.txt"
            rec = robot.run(["merge", "--input", str(FIX / "toy.owl"), "--input", str(FIX / "toy_probes.owl"),
                             "explain", "--reasoner", reasoner, "--mode", "unsatisfiability", "--unsatisfiable", "list",
                             "--explanation", str(listing)], log_path=log, check=False)
            check(f"{reasoner} explain list exit", 0, rec["exit"])
            listed = listing.read_text().split() if listing.exists() else []
            check(f"{reasoner} unsatisfiable probes", [P + "1", P + "2"], sorted(listed))

            rec = robot.run(["merge", "--input", str(FIX / "toy.owl"), "--input", str(FIX / "toy_incoherent.owl"),
                             "reason", "--reasoner", reasoner, "--output", str(Path(work) / "x.owl")], log_path=log, check=False)
            check(f"{reasoner} reason on incoherent toy exits non-zero", True, rec["exit"] != 0)
            check(f"{reasoner} names the unsatisfiable class", [T + "0006"],
                  robot.unsatisfiable_from_log(rec["stdout"] + rec["stderr"]))

    result = {"task": "6.1", "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "versions": versions, "checks": checks, "passed": sum(c["pass"] for c in checks), "total": len(checks)}
    (out_dir / "toolcheck.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


if __name__ == "__main__":
    res = run_checks(REPO / "results" / "p6" / "toolcheck")
    for c in res["checks"]:
        print(("PASS " if c["pass"] else "FAIL ") + c["check"] + f": expected {c['expected']}, measured {c['measured']}")
    print(f"{res['passed']} of {res['total']} checks pass")
    sys.exit(0 if res["passed"] == res["total"] else 1)
