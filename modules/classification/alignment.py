"""Strict ID checks. Nothing here reorders or repairs rows: if IDs do not line up,
we stop and the owner of the file fixes it.

The failure kinds match the task sheet: missing, duplicate, extra, reordered, mismatched.
"""


class AlignmentError(ValueError):
    pass


def _first(items, n=5):
    return sorted(items)[:n]


def duplicates(ids):
    seen, dup = set(), set()
    for i in ids:
        (dup if i in seen else seen).add(i)
    return dup


def check_ids(expected, got, what="ids"):
    """`expected` is the canonical list (Moaz's sequence index), `got` is the other file.

    Passes only if both lists are identical, same IDs in the same order.
    """
    expected = [str(i) for i in expected]
    got = [str(i) for i in got]
    d = duplicates(expected)
    if d:
        raise AlignmentError(f"{what}: canonical list has {len(d)} duplicate ids, e.g. {_first(d)}")
    d = duplicates(got)
    if d:
        raise AlignmentError(f"{what}: {len(d)} duplicate ids, e.g. {_first(d)}")
    missing, extra = set(expected) - set(got), set(got) - set(expected)
    if missing:
        raise AlignmentError(f"{what}: {len(missing)} missing ids, e.g. {_first(missing)}")
    if extra:
        raise AlignmentError(f"{what}: {len(extra)} extra ids, e.g. {_first(extra)}")
    for pos, (a, b) in enumerate(zip(expected, got)):
        if a != b:
            raise AlignmentError(
                f"{what}: same ids but different order; first difference at row {pos} "
                f"(expected {a!r}, found {b!r})")


def check_disjoint(named_id_lists, what="ids"):
    """No id may appear in more than one split."""
    owner = {}
    for split, ids in named_id_lists.items():
        for i in set(map(str, ids)):
            if i in owner:
                raise AlignmentError(f"{what}: {i!r} appears in both {owner[i]} and {split}")
            owner[i] = split
