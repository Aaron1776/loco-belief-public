"""Phase 5 readout study (plan section 9; D29, D30).

Two changes, each behind its own default-off driver flag and each in its own module, installed at
run time by object replacement only (as src/fixes, D27 a); upstream third_party/loco-llm is never
edited:
  readout.py   --readout renormalized: log-softmax over the two label logits at the F2 position
  log_wmc.py   --log-space-wmc: weighted model count as a logsumexp over models, no EPS
"""
