"""Phase 4 fixes (plan section 8; D19, D26, D27). One module per fix, one driver flag per fix.

Upstream (third_party/loco-llm) is never edited. A fix is installed at run time by object
replacement only: a mixin composed over upstream ConstraintManager and passed to the Trainer, a
module attribute rebound on an imported upstream module, or an instance attribute on the QA
object. Every flag is off by default; with no flag the drivers build the unmodified upstream
objects (build_constraint_manager returns a plain ConstraintManager, install_model_fixes does
nothing) and the "fixes" list of the results JSON is empty.

A fix module may define any of:
  constraint_manager_mixin()  a class whose methods override upstream ConstraintManager's
  install(qa)                 installs the fix on the built QA object, returns a provenance dict
Scoring fixes (F4) are applied by the drivers after each upstream Trainer.score() call.

FIXES maps the fix id to its flag, module and a one-line description. Entries are added by the
commit that adds the fix.
"""
import importlib

ORDER = ("F1", "F2", "F3", "F4", "F6", "F7")  # F5 (antecedent-only grounding) is not a fix (D19)

FIXES = {
    "F1": {"module": "src.fixes.f1_index_wmc", "acts_on": "training loss",
           "summary": "weighted model count with assignment vectors built by variable index (E1; V3, V4)"},
    "F2": {"module": "src.fixes.f2_masked_readout", "acts_on": "training readout",
           "summary": "published readout at the last non-padding token, attention mask passed to the forward pass (C9; V6)"},
    "F3": {"module": "src.fixes.f3_left_pad_generation", "acts_on": "generation",
           "summary": "left padding while upstream infer_fact tokenizes and generates (C9; V6)"},
    "F4": {"module": "src.fixes.f4_exact_scorer", "acts_on": "scoring",
           "summary": "exact label parsing (normalized first word) with an invalid category; substring scores kept as secondary (C4; V8)"},
    "F6": {"module": "src.fixes.f6_unsigned_negation", "acts_on": "training loss",
           "summary": "negation clause of `all` and `negation` on the unsigned fact variables (C29; V3, V4)"},
    "F7": {"module": "src.fixes.f7_gen_pad", "acts_on": "generation",
           "summary": "generation pad id taken from the tokenizer (V10; the S-gen-pad shim under its fix id)"},
}


def dest(fix_id):
    return f"fix_{fix_id.lower()}"


def flag(fix_id):
    return f"--fix-{fix_id.lower()}"


def add_fix_arguments(ap, ids=ORDER):
    """Add one store_true flag per registered fix in ids (default off)."""
    for fid in ids:
        if fid in FIXES:
            ap.add_argument(flag(fid), action="store_true", dest=dest(fid),
                            help=f"fix {fid}, default off: {FIXES[fid]['summary']}")


def fix_ids(args):
    """Ids of the fixes whose flag is set, in ORDER."""
    return [fid for fid in ORDER if getattr(args, dest(fid), False)]


def run_id_suffix(ids):
    """'' with no fix, else '_F' plus the fix digits, for example '_F1' or '_F123467'."""
    return "_F" + "".join(fid[1:] for fid in ids) if ids else ""


def module(fix_id):
    return importlib.import_module(FIXES[fix_id]["module"])


def build_constraint_manager(ids, extra_mixins=()):
    """The constraint manager run.py L43 builds, with the mixins of the given fixes on top.

    With no loss fix in ids and no extra mixin this is exactly upstream's ConstraintManager().
    extra_mixins (default none; Phase 5, src/p5/log_wmc.py) go first in the MRO, before the fix
    mixins; their names are recorded in the class attribute p5_mixins."""
    from utils.constraints import ConstraintManager

    used, mixins = [], list(extra_mixins)
    for fid in ids:
        mod = module(fid)
        if hasattr(mod, "constraint_manager_mixin"):
            used.append(fid)
            mixins.append(mod.constraint_manager_mixin())
    if not mixins:
        return ConstraintManager()
    attrs = {"fix_ids": tuple(used)}
    if extra_mixins:
        attrs["p5_mixins"] = tuple(m.__name__ for m in extra_mixins)
    cls = type("FixedConstraintManager", tuple(mixins) + (ConstraintManager,), attrs)
    return cls()


def install_model_fixes(ids, qa):
    """Call install(qa) of every fix in ids that defines it. Returns {fix id: provenance}."""
    info = {}
    for fid in ids:
        mod = module(fid)
        if hasattr(mod, "install"):
            info[fid] = mod.install(qa)
    return info
