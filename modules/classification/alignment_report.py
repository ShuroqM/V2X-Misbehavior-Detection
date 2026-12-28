"""Sequence-ID alignment verification report (a deliverable in its own right).

    python alignment_report.py run_config.json --splits train validation --out alignment_report.md

Run it on Test only after Mariam's handoff. It reads IDs and checksums; it never trains or predicts.
"""
import argparse

from alignment import AlignmentError, check_ids, check_disjoint
from physical_branch import SequenceIndex, GraphStats, load_embeddings, build_sequences, load_role3
from pipeline import read_json, sha256_file


def verify(cfg, splits):
    rows, ids_by_split, graphs_by_split = [], {}, {}
    for s in splits:
        f = cfg["files"][s]
        checks = []

        def attempt(name, fn):
            try:
                fn(); checks.append((name, "PASS", ""))
            except (AlignmentError, ValueError) as e:
                checks.append((name, "FAIL", str(e)))

        state = {}
        if "sequences" in f:
            attempt("Graph Construction files: unique sequence ids, stats [K,10,34] row-aligned and finite, 10 distinct window ids each",
                    lambda: state.update(idx=load_role3(f["sequences"], f["sequence_stats"], s)[0]))
        else:
            attempt("index: unique sequence ids, one split, 10 distinct graphs each",
                    lambda: state.update(idx=SequenceIndex.from_csv(f["index"], s)))
            attempt("statistics: canonical 34-column header, unique graph ids, finite",
                    lambda: state.update(st=GraphStats.from_csv(f["stats"])))
        attempt("embeddings: [n,128], finite",
                lambda: state.update(emb=load_embeddings(f["embeddings"])))
        if "idx" in state and "st" in state:
            attempt("every graph id in the index has statistics", lambda: build_sequences(state["idx"], state["st"]))
        if "idx" in state and "emb" in state:
            attempt("embedding ids == canonical sequence ids (none missing, extra, duplicate, reordered)",
                    lambda: check_ids(state["idx"].sequence_ids, state["emb"][0], "embedding ids"))
            ids_by_split[s] = state["idx"].sequence_ids
            graphs_by_split[s] = state["idx"].graph_ids.ravel().tolist()
        n = len(state["idx"].sequence_ids) if "idx" in state else None
        rows.append((s, n, {k: sha256_file(p)[:12] for k, p in f.items()}, checks))
    iso = []
    try:
        check_disjoint(ids_by_split, "sequence ids"); check_disjoint(graphs_by_split, "graph ids")
        iso.append(("no sequence or graph id shared between splits", "PASS", ""))
    except AlignmentError as e:
        iso.append(("no sequence or graph id shared between splits", "FAIL", str(e)))
    return rows, iso


def to_md(rows, iso):
    L = ["# Sequence-ID alignment verification", "",
         "Canonical list = Moaz's sequence index. Nothing is reordered or repaired here.", ""]
    ok = True
    for s, n, sums, checks in rows:
        L += [f"## {s} ({n} sequences)", "", "File checksums (sha256, first 12): " +
              ", ".join(f"{k} `{v}`" for k, v in sums.items()), "", "| Check | Result | Detail |", "|---|---|---|"]
        for name, res, d in checks:
            ok &= res == "PASS"; L.append(f"| {name} | {res} | {d} |")
        L.append("")
    L += ["## Across splits", "", "| Check | Result | Detail |", "|---|---|---|"]
    for name, res, d in iso:
        ok &= res == "PASS"; L.append(f"| {name} | {res} | {d} |")
    L += ["", f"**Overall: {'PASS' if ok else 'FAIL'}**"]
    return "\n".join(L), ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    ap.add_argument("--out", default="alignment_report.md")
    a = ap.parse_args()
    text, ok = to_md(*verify(read_json(a.config), a.splits))
    open(a.out, "w").write(text)
    print(text.splitlines()[-1], "->", a.out)
    raise SystemExit(0 if ok else 1)
