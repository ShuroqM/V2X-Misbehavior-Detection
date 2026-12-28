"""One label rule for windows and for sequences (Graph Construction brief, steps 9 and 10).

Input: the labels present in a unit, each either "normal" or an attack-class name.

  * no attack class present              -> normal
  * exactly one attack class present     -> that class, even when normal items are also present
  * two or more distinct attack classes  -> excluded (label None, reason "multiple_attack_types")

The same rule is applied to the retained messages of a window and to the window labels of a sequence.
"""
try:
    from .contracts import CLASS_IDS, NORMAL
except ImportError:  # legacy standalone/test import
    from contracts import CLASS_IDS, NORMAL

MULTIPLE_ATTACKS = "multiple_attack_types"


def resolve_label(labels):
    """Return (label, exclusion_reason). Label is None when the unit is excluded."""
    labels = list(labels)
    if not labels:
        raise ValueError("cannot label an empty set of items")
    unknown = sorted({str(x) for x in labels} - set(CLASS_IDS))
    if unknown:
        raise ValueError(f"unknown class label(s): {unknown}")
    attacks = sorted({x for x in labels if x != NORMAL})
    if not attacks:
        return NORMAL, None
    if len(attacks) == 1:
        return attacks[0], None
    return None, MULTIPLE_ATTACKS


def label_id(label):
    """Classification class id for a resolved label."""
    return CLASS_IDS[label]
