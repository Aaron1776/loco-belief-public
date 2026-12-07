"""Phase 5 driver options (D29 c, D30), all off by default.

With none of them given the training driver is the Phase 4 driver: same parsed values, same run id,
same results path, the same record (tests/test_p5_flags.py). When --readout is given (the Phase 5
launcher passes it on every Phase 5 run, published included) the record's top-level "readout" takes
its value and a "p5" block is added (record_block).

P7 (D38, D39): --label-mass-weight W (default 0) adds W x the label-pair mass term to the renormalized
log-space loss (src/p7). Only with --readout renormalized --log-space-wmc; at 0 nothing changes (no
readout or mixin installed, same run id and record); above 0 the run id gets "_M<W>" and the p5 block
"label_mass_weight". --log-grad-norm (smoke runs with W > 0 only) logs the gradient norms of the two parts.
"""
from src.p5 import log_wmc as LW
from src.p5 import readout as RD


def add_arguments(ap):
    ap.add_argument("--readout", choices=RD.VALUES, default=None,
                    help="Phase 5 readout (default: not given, the published readout of Phase 4; "
                         "renormalized requires --fix-f2)")
    ap.add_argument("--log-space-wmc", action="store_true", dest="log_space_wmc",
                    help="Phase 5: weighted model count as a logsumexp over models from the renormalized "
                         "readout's log-probabilities, no EPS (default off; requires --readout renormalized "
                         "and --fix-f1)")
    ap.add_argument("--label-mass-weight", type=float, default=0.0, dest="label_mass_weight",
                    help="P7 (D38): weight of the label-pair mass term added to the renormalized log-space loss "
                         "(default 0: off; requires --readout renormalized --log-space-wmc)")
    ap.add_argument("--log-grad-norm", action="store_true", dest="log_grad_norm",
                    help="P7 smoke runs only: log the gradient norms of the renormalized part, the mass part and the total "
                         "(requires --smoke-batches and --label-mass-weight > 0)")


def readout_of(args):
    return args.readout or RD.DEFAULT


def check(args, fixes):
    """Refuse the combinations D29 (c) excludes. Raises SystemExit with the reason."""
    if readout_of(args) == "renormalized" and "F2" not in fixes:
        raise SystemExit("[p5] --readout renormalized reads at F2's position and requires --fix-f2")
    if args.log_space_wmc and readout_of(args) != "renormalized":
        raise SystemExit("[p5] --log-space-wmc takes its log-probabilities from the renormalized readout; "
                         "it is never on with the published readout (D29 c)")
    if args.log_space_wmc and "F1" not in fixes:
        raise SystemExit("[p5] --log-space-wmc keeps F1's index-keyed model vectors and requires --fix-f1")
    w = getattr(args, "label_mass_weight", 0.0)
    if w < 0:
        raise SystemExit("[p7] --label-mass-weight must not be negative")
    if w > 0 and not (readout_of(args) == "renormalized" and args.log_space_wmc):
        raise SystemExit("[p7] --label-mass-weight is added to the renormalized log-space loss and requires "
                         "--readout renormalized --log-space-wmc (D38 b)")
    if getattr(args, "log_grad_norm", False) and not (w > 0 and getattr(args, "smoke_batches", None)):
        raise SystemExit("[p7] --log-grad-norm is for smoke runs with --label-mass-weight > 0")


def mass_weight(args):
    return float(getattr(args, "label_mass_weight", 0.0) or 0.0)


def run_id_suffix(args):
    """'' for the published readout; for the renormalized readout '_LS' with the log-space model
    count and '_EPS' with the EPS one (the single-factor check)."""
    if readout_of(args) != "renormalized":
        return ""
    suffix = "_LS" if args.log_space_wmc else "_EPS"
    if mass_weight(args) > 0:
        suffix += f"_M{mass_weight(args):g}"
    return suffix


def extra_mixins(args):
    """Constraint-manager mixins of the Phase 5 options (passed to src/fixes.build_constraint_manager)."""
    if mass_weight(args) > 0:
        from src.p7 import mass_wmc as MW

        return (MW.constraint_manager_mixin(mass_weight(args)), LW.constraint_manager_mixin())
    return (LW.constraint_manager_mixin(),) if args.log_space_wmc else ()


def explicit(args):
    """True when a Phase 5 option was given, so the record gets its "p5" block."""
    return args.readout is not None or args.log_space_wmc


def record_block(args, config):
    block = {
        "readout": readout_of(args),
        "log_space_wmc": bool(args.log_space_wmc),
        "model_count": "log_space" if args.log_space_wmc else "eps",
        "lr": config["lr"],
        "seed": {"torch": args.torch_seed, "python": args.py_seed},
    }
    if mass_weight(args) > 0:
        block["label_mass_weight"] = mass_weight(args)
    return block
