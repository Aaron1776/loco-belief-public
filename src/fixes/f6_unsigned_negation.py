"""F6: negation clause on the unsigned fact variables (finding C29; verification V3, V4).

Upstream grounded_constraint (utils/constraints.py L44 to 83) negates the SDD literal of a sign-0
fact (L59 to 60) before it builds every clause, including the negation clause of `negation` and
`all` (L32 to 34): an exclusive-or of the fact literal with the variable of its negated statement.
For a negative-sign fact the compiled constraint therefore asks the fact and its negated statement
to take the same truth value. Paper Eq. SUPER (Section 5.2) puts the exclusive-or on the fact
itself, whatever the sign of its literal in the implication (reference R2 of
src/diagnostics/sdd_e1.py).

The fix builds the same formula as upstream except that the negation clause receives the unsigned
variables. The implication and the inverse implication keep the signed literals, and grounding
fixes the fact variable to its ground label exactly as upstream's double flip does (L67 to 82).
`implication` and `inverse_implication` have no negation clause and go to upstream unchanged; so
does every call with signs (1, 1) in effect, which is all the trainer passes for `negation`
(trainer.py L254).
"""


class UnsignedNegationMixin:
    """Overrides grounded_constraint() of upstream ConstraintManager (placed before it in the MRO)."""

    def grounded_constraint(self, literals, ground_labels, constraint):
        if not self.need_negations(constraint):
            return super().grounded_constraint(literals=literals, ground_labels=ground_labels, constraint=constraint)
        from pysdd.sdd import SddManager, Vtree

        self.n_variables = 4  # upstream L51
        a_symbol, b_symbol = literals
        sdd = SddManager.from_vtree(Vtree(var_count=4, var_order=[1, 2, 3, 4], vtree_type="balanced"))  # L55
        a_var, b_var, not_a, not_b = sdd.vars
        a = -a_var if a_symbol == 0 else a_var  # L59
        b = -b_var if b_symbol == 0 else b_var  # L60
        negation = self.negation_constraint(l1=a_var, l2=b_var, l1_not=not_a, l2_not=not_b)  # unsigned: the fix
        if constraint == "negation":
            formula = negation
        elif constraint == "all":
            formula = self.implication_constraint(a, b) & negation & self.inverse_implication_constraint(a, b)  # L38 to 42
        else:
            raise ValueError(f"F6: unknown constraint type with negations: {constraint}")
        if ground_labels:
            ant, cons = ground_labels
            # upstream L71 to 82: a ground label of 0 or 1 fixes the fact variable to that value
            if ant == 0:
                formula = formula & -a_var
            if ant == 1:
                formula = formula & a_var
            if cons == 0:
                formula = formula & -b_var
            if cons == 1:
                formula = formula & b_var
        return formula


def constraint_manager_mixin():
    return UnsignedNegationMixin
