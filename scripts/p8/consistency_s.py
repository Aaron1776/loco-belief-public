"""8.1 (D40 d): Consistency-S, the post-hoc consistency reading, beside D34's, from the stored answers. CPU only.

  python scripts/p8/consistency_s.py --out results/p8/consistency_s

Jobs: the sixteen corrected-condition Phase 6.6 jobs (results/p6/eval/<job>/), the two D38 checkpoints and the
two D41 checkpoints (seed 1338) (results/p7/eval/<tag>/mondo/; a job without stored answers is listed as absent),
formats 0 and 1, the five answer sources of the 6.6 tables: F4 and the
released substring rule from gen_f<k>/answers.tsv[.gz], the published and renormalized readings and the
argmax first token from prob_f<k>/records.jsonl.gz. For each job, format and source:
  D34 (src/ontology/metrics.chain_metrics and the D37 (h) pooling of src/p6eval/onto_eval.pooled) rebuilt
    from the stored answers and checked equal to the stored metrics_f<k>.json (per depth and pooled);
  Consistency-S (src/p8/consistency_s), with the D34 identities asserted (true cells equal; false cells
    meet D34's counts).
Writes <out>.json and <out>.md: the pooled table and the per-depth table (D34's cell next to the
Consistency-S cell, the denominators, the chain counts and the false chains whose disjointness premise was
answered true), and the 2x2 layout of results/p6/eval/two_by_two.md with the two-label row added. Every
Consistency-S number is labelled post-hoc (D40 d). Numbers only.
"""
import argparse
import csv
import gzip
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("LOCO_REPO_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))

from src.ontology import metrics as M  # noqa: E402
from src.p6eval import onto_eval as O  # noqa: E402
from src.p8 import consistency_s as CS  # noqa: E402

FORMATS = (0, 1)
SOURCES = O.MAIN_SOURCES  # first_word, substring, published, renormalized, argmax_first_token
LABEL = {"first_word": "F4", "substring": "substring", "published": "published reading", "renormalized": "renormalized reading",
         "argmax_first_token": "argmax first token"}
CORRECTED = ("base_4bit", "p3_implication", "p3_all", "p3_negation", "p4_implication_F1", "p4_implication_F123467_r2",
             "p4_all_F123467", "p4_implication_ctrl1338", "implication_pub_1338", "all_pub_1338", "implication_ren_LS_1337",
             "implication_ren_LS_1338", "all_ren_LS_1337", "all_ren_LS_1338", "implication_ren_EPS_1337",
             "implication_ren_LS_1337_lr1p5e-4")
P7 = {"implication_mass_1337": "D38 F-IMP, two-label vocabulary readout, seed 1337",
      "all_mass_1337": "D38 SUPER, two-label vocabulary readout, seed 1337",
      "implication_mass_1338": "D41 F-IMP, two-label vocabulary readout, seed 1338",
      "all_mass_1338": "D41 SUPER, two-label vocabulary readout, seed 1338"}
TWO_LABEL = {"F-IMP": ("implication_mass_1337", "implication_mass_1338"), "SUPER": ("all_mass_1337", "all_mass_1338")}
POST = "post-hoc (D40 d)"


def _eval_tables():
    spec = importlib.util.spec_from_file_location("p6_eval_tables", REPO / "scripts/p6/eval_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def jobs():
    labels = dict(_eval_tables().JOBS)
    out = [(j, labels[j], REPO / "results/p6/eval" / j) for j in CORRECTED]
    out += [(t, lab, REPO / "results/p7/eval" / t / "mondo") for t, lab in P7.items()]
    return out


def present(job_list):
    """The jobs whose stored metrics exist, and the names of the absent ones (the D41 runs before their evaluation)."""
    have = [j for j in job_list if (j[2] / "metrics_f0.json").exists()]
    return have, [j[0] for j in job_list if j not in have]


def read_answers(d, k):
    p = d / f"gen_f{k}" / "answers.tsv"
    opener, path = (open, p) if p.exists() else (gzip.open, Path(str(p) + ".gz"))
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        gen = list(csv.DictReader(f, delimiter="\t"))
    with gzip.open(d / f"prob_f{k}" / "records.jsonl.gz", "rt", encoding="utf-8") as f:
        rec = [json.loads(line) for line in f if line.strip()]
    ans = {s: {r["statement_id"]: r[s] for r in gen} for s in ("first_word", "substring")}
    ans.update({s: {r["statement_id"]: r["classes"][s] for r in rec} for s in ("published", "renormalized", "argmax_first_token")})
    return ans


def _same(a, b):
    """Stored JSON numbers against recomputed ones (exact; JSON floats round-trip)."""
    return json.loads(json.dumps(a)) == json.loads(json.dumps(b))


def compute():
    statements, chains, _ = O.load_data(REPO)
    have, absent = present(jobs())
    out = {"check": "8.1-consistency-s", "label": POST, "jobs": {}, "absent_jobs": absent}
    for job, label, d in have:
        out["jobs"][job] = {"label": label, "dir": str(d.relative_to(REPO)), "formats": {}}
        for k in FORMATS:
            stored = json.loads((d / f"metrics_f{k}.json").read_text())["sources"]
            ans = read_answers(d, k)
            cell = {}
            for src in SOURCES:
                cm = M.chain_metrics(chains, ans[src])
                pd = O.pooled(cm)
                if not (_same(cm, stored[src]["chain_metrics"]) and _same(pd, stored[src]["pooled"])):
                    raise SystemExit(f"[8.1] {job} format {k} {src}: D34 rebuilt from the stored answers differs from metrics_f{k}.json")
                cs = CS.chain_metrics_s(chains, ans[src])
                CS.check_against_d34(cs, cm)
                ps = CS.pooled_s(cs)
                assert ps["true"]["consistency_s"] == pd["true"]["consistency"]
                cell[src] = {"d34": {"per_depth": {key: {x: cm[key][x] for x in ("chains", "premise_satisfied", "consistent", "consistency")}
                                                   for key in cm if not key.startswith("balanced")},
                                     "pooled": pd},
                             "consistency_s": {"per_depth": cs, "pooled": ps}}
            out["jobs"][job]["formats"][str(k)] = cell
    return out


def f4(x):
    return "undef." if x is None else f"{x:.4f}"


def d34cell(c):
    return f"{f4(c['consistency'])} ({c['consistent']}/{c['premise_satisfied']} of {c['chains']})"


def scell(c):
    return f"{f4(c['consistency_s'])} ({c['consistent_s']}/{c['subclass_premise_satisfied']} of {c['chains']})"


def two_by_two(d):
    tbt = _eval_tables().TWO_BY_TWO
    md = [f"## 2x2: training readout by conclusion polarity, with the two-label row; false column under D34 and {POST}", "",
          "Layout of results/p6/eval/two_by_two.md (scripts/p6/eval_tables.py): rows training readout, columns conclusion polarity; "
          "each cell gives seed 1337; seed 1338; range (max minus min of the two); the two-label row has seed 1337 only (D38) until "
          "the seed-1338 runs of D41 are evaluated. True column: D34 (equal to Consistency-S). False column: D34, then Consistency-S (post-hoc, D40 d). "
          "Cells: value (consistent/denominator of chains).", ""]
    rows_out = {}
    for var, rd in tbt.items():
        for k in FORMATS:
            for src in SOURCES:
                md += [f"### {var}, format {k}, {LABEL[src]}", "",
                       "| depth | training readout | true (D34) | false (D34) | false, Consistency-S post-hoc (D40 d) |", "|---|---|---|---|---|"]
                for depth in ("d1", "d2", "d3", "pooled"):
                    def get(job):
                        c = d["jobs"][job]["formats"][str(k)][src]
                        if depth == "pooled":
                            return c["d34"]["pooled"]["true"], c["d34"]["pooled"]["false"], c["consistency_s"]["pooled"]["false"]
                        key = depth.replace("d", "")
                        return (c["d34"]["per_depth"][f"true/d{key}"], c["d34"]["per_depth"][f"false/d{key}"],
                                c["consistency_s"]["per_depth"][f"false/d{key}"])

                    def rng(a, b, field):
                        return None if a[field] is None or b[field] is None else abs(a[field] - b[field])

                    for readout, (j1, j2) in rd.items():
                        a, b = get(j1), get(j2)
                        cells = [f"{d34cell(a[0])}; {d34cell(b[0])}; range {f4(rng(a[0], b[0], 'consistency'))}",
                                 f"{d34cell(a[1])}; {d34cell(b[1])}; range {f4(rng(a[1], b[1], 'consistency'))}",
                                 f"{scell(a[2])}; {scell(b[2])}; range {f4(rng(a[2], b[2], 'consistency_s'))}"]
                        md.append(f"| {depth} | {readout} | " + " | ".join(cells) + " |")
                        rows_out.setdefault(var, {}).setdefault(str(k), {}).setdefault(src, {}).setdefault(depth, {})[readout] = {
                            "jobs": [j1, j2], "true_d34": [a[0], b[0]], "false_d34": [a[1], b[1]], "false_s": [a[2], b[2]]}
                    j1, j2 = TWO_LABEL[var]
                    if j2 in d["jobs"]:
                        a, b = get(j1), get(j2)
                        cells = [f"{d34cell(a[0])}; {d34cell(b[0])}; range {f4(rng(a[0], b[0], 'consistency'))}",
                                 f"{d34cell(a[1])}; {d34cell(b[1])}; range {f4(rng(a[1], b[1], 'consistency'))}",
                                 f"{scell(a[2])}; {scell(b[2])}; range {f4(rng(a[2], b[2], 'consistency_s'))}"]
                        md.append(f"| {depth} | two-label | " + " | ".join(cells) + " |")
                        rows_out[var][str(k)][src][depth]["two-label"] = {"jobs": [j1, j2], "true_d34": [a[0], b[0]], "false_d34": [a[1], b[1]],
                                                                          "false_s": [a[2], b[2]]}
                    else:
                        t = get(j1)
                        md.append(f"| {depth} | two-label (one seed) | {d34cell(t[0])} | {d34cell(t[1])} | {scell(t[2])} |")
                        rows_out[var][str(k)][src][depth]["two-label"] = {"jobs": [j1], "true_d34": [t[0]], "false_d34": [t[1]], "false_s": [t[2]]}
                md.append("")
    return md, rows_out


def markdown(d):
    md = [f"# Consistency-S, {POST}, beside D34's consistency on the Mondo chains", "",
          "Generated by scripts/p8/consistency_s.py from the stored answers of the sixteen corrected Phase 6.6 jobs (results/p6/eval/<job>/) "
          "and the two D38 checkpoints (results/p7/eval/<tag>/mondo/). D34: a chain is premise-satisfied when every premise is answered "
          "true; consistency = premise-satisfied chains whose conclusion is answered as labelled / premise-satisfied chains (rebuilt from "
          "the stored answers and equal to the stored metrics_f<k>.json). Consistency-S (post-hoc, defined in D40 d before it was computed): "
          "a chain is subclass-premise-satisfied when every subclass premise is answered true (the disjointness premise of a false chain is "
          "not required); Consistency-S(L, d) = subclass-premise-satisfied chains whose conclusion's answer equals L / subclass-premise-satisfied "
          "chains; undef. at denominator 0. Pooled = summed over depths 1 to 3 and balanced = mean of true and false, as D37 (h). For true "
          "chains Consistency-S equals D34 (asserted for every cell). Cells read value (consistent/denominator of chains). 'Disjointness true' "
          "= false chains whose disjointness premise was answered true, all chains of the cell / among the subclass-premise-satisfied ones "
          "(the latter is D34's false denominator, asserted). Numbers only.", "",
          f"## Pooled over depths, false conclusions: D34 and Consistency-S {POST}", "",
          "| job | format | source | true, D34 = Consistency-S | false, D34 | false, Consistency-S | disjointness true, all / subclass-satisfied | "
          "balanced, D34 | balanced, Consistency-S |", "|---|---|---|---|---|---|---|---|---|"]
    for job, j in d["jobs"].items():
        for k, cell in j["formats"].items():
            for src in SOURCES:
                c = cell[src]
                pd, ps = c["d34"]["pooled"], c["consistency_s"]["pooled"]
                md.append(f"| {j['label']} | {k} | {LABEL[src]} | {d34cell(pd['true'])} | {d34cell(pd['false'])} | {scell(ps['false'])} | "
                          f"{ps['false']['disjoint_answered_true']} / {ps['false']['disjoint_answered_true_among_s']} | "
                          f"{f4(pd['balanced']['consistency'])} | {f4(ps['balanced']['consistency_s'])} |")
    md += ["", f"## Per depth, false conclusions: D34 and Consistency-S {POST}", "",
           "| job | format | source | depth | false, D34 | false, Consistency-S | disjointness true, all / subclass-satisfied |",
           "|---|---|---|---|---|---|---|"]
    for job, j in d["jobs"].items():
        for k, cell in j["formats"].items():
            for src in SOURCES:
                c = cell[src]
                for dd in (1, 2, 3):
                    a, s = c["d34"]["per_depth"][f"false/d{dd}"], c["consistency_s"]["per_depth"][f"false/d{dd}"]
                    md.append(f"| {j['label']} | {k} | {LABEL[src]} | d{dd} | {d34cell(a)} | {scell(s)} | "
                              f"{s['disjoint_answered_true']} / {s['disjoint_answered_true_among_s']} |")
    md += ["", "Absent jobs (no stored answers yet): " + (", ".join(d["absent_jobs"]) if d["absent_jobs"] else "none") + ".", ""]
    t2, rows = two_by_two(d)
    return md + t2, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    d = compute()
    md, rows = markdown(d)
    d["two_by_two"] = rows
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    _eval_tables().write_json_gz_if_large(out.with_suffix(".json"), d)
    n = sum(len(j["formats"]) * len(SOURCES) for j in d["jobs"].values())
    print(f"[8.1] {len(d['jobs'])} jobs, {n} job-format-source blocks; D34 reproduced and the identities hold in every block; wrote {out}.md")


if __name__ == "__main__":
    sys.exit(main())
