"""Stage 2: standardize GAT embeddings (Train only), build 10 x 98 inputs, train the BiLSTM, export 128-D embeddings.

    python train_bilstm.py --graphs graphs/graphs_floored.npz --gat-dir runs/gat_code_2022 \
        --role3-dir V2X_role3/handoff/floored --seed 2022 --out runs/bilstm_code_2022

Training follows MATLAB trainingOptions('adam', MaxEpochs 15, MiniBatchSize 32, InitialLearnRate 1e-3,
ValidationPatience 4, Shuffle every-epoch): validation every 50 iterations, stop after 4 validations without
a new best validation loss, and keep the LAST-iteration network (MATLAB default), not the best one.
Exports Train and Validation embeddings. Test embeddings are NOT exported here: run export_test.py after freezing.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as Fn
from bilstm_authors import SequenceNet
from common import env_record, sha256, write_manifest
from gat_authors import GraphStore
from sequences98 import (apply_embedding_scaler, apply_extra_scaler, assemble, check_alignment, fit_embedding_scaler, fit_extra_scaler,
                         load_consistency_windows, load_role3, verify_stats_against_raw)


def evaluate(net, X, y, bs=1024):
    net.eval(); loss = 0.0; ok = 0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            lo = net(X[i:i + bs]); loss += Fn.cross_entropy(lo, y[i:i + bs], reduction="sum").item(); ok += (lo.argmax(1) == y[i:i + bs]).sum().item()
    return loss / len(X), ok / len(X)


def embed(net, X, bs=1024):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net.encoder(X[i:i + bs]).numpy())
    return np.concatenate(out).astype(np.float32)


def prepare(graphs_path, gat_dir, role3_dir, consistency_dir=None):
    store = GraphStore(graphs_path)
    seq, st, sc34, gi = load_role3(role3_dir)
    g = np.load(Path(gat_dir) / "gat_embeddings.npz", allow_pickle=True)
    check_alignment(g["graph_id"], gi, seq, st)
    assert (store.graph_id == g["graph_id"].astype(str)).all()
    diff = verify_stats_against_raw(store.graph_id, store.stats_raw, sc34, seq, st)
    sc = fit_embedding_scaler(g["embedding"], store.split, store.valid)
    emb = apply_embedding_scaler(g["embedding"], sc)
    extra_std = None
    if consistency_dir is not None:
        raw, cols = load_consistency_windows(Path(consistency_dir) / "window_consistency_29.csv.gz", store.graph_id)
        esc = fit_extra_scaler(raw, store.split, store.valid); esc["columns"] = cols
        sc["extra"] = esc
        extra_std = apply_extra_scaler(raw, esc)
    X, y, sid, sp = assemble(emb, store.graph_id, seq, st, extra_std)
    return X, y, sid, sp, sc, diff


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", required=True); ap.add_argument("--gat-dir", required=True); ap.add_argument("--role3-dir", required=True)
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=4); ap.add_argument("--val-freq", type=int, default=50)
    ap.add_argument("--consistency-dir", default=None, help="Graph Construction handoff dir with window_consistency_29.csv.gz: appends 29 columns to the 98-D window vector")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)

    X, y, sid, sp, sc, diff = prepare(a.graphs, a.gat_dir, a.role3_dir, a.consistency_dir)
    (out / "gat_embedding_scaler.json").write_text(json.dumps(sc))
    print(f"sequences {len(X)}; Graph Construction stats vs raw+scaler max diff {diff:.2e}")
    T = {s: (torch.from_numpy(X[sp == s]), torch.from_numpy(y[sp == s])) for s in ("Train", "Validation", "Test")}
    (Xtr, ytr), (Xva, yva) = T["Train"], T["Validation"]
    print({s: len(v[0]) for s, v in T.items()})

    net = SequenceNet(dropout=a.dropout, in_dim=X.shape[2]); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    it, best, bad, stop, hist = 0, float("inf"), 0, False, []
    for epoch in range(1, a.epochs + 1):
        net.train(); order = rng.permutation(len(Xtr)); t0 = time.time()
        for i in range(0, len(order), a.batch_size):
            b = order[i:i + a.batch_size]
            loss = Fn.cross_entropy(net(Xtr[b]), ytr[b]); opt.zero_grad(); loss.backward(); opt.step(); it += 1
            if it % a.val_freq == 0:
                vl, vacc = evaluate(net, Xva, yva); net.train()
                hist.append(dict(iteration=it, epoch=epoch, train_batch_loss=loss.item(), val_loss=vl, val_acc=vacc))
                if vl < best: best, bad = vl, 0
                else: bad += 1
                if bad >= a.patience: stop = True; break
        print(f"epoch {epoch} it {it} val {hist[-1]['val_loss']:.4f} acc {hist[-1]['val_acc']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if stop: print("early stop (validation patience)"); break
    torch.save(net.state_dict(), out / "bilstm_last.pt")                # last-iteration network, as MATLAB
    res = {}
    for s in ("Train", "Validation"):
        Xs, ys = T[s]; res[s] = dict(zip(("loss", "acc"), evaluate(net, Xs, ys)))
        p = out / f"embeddings_{s.lower()}.npz"
        np.savez_compressed(p, sequence_ids=sid[sp == s], embeddings=embed(net, Xs))
        write_manifest(p, "n_sequences", len(Xs))
    log = dict(config=dict(seed=a.seed, lr=a.lr, epochs_max=a.epochs, batch_size=a.batch_size, dropout=a.dropout, patience=a.patience,
                           val_freq=a.val_freq, optimizer="Adam", architecture=f"LSTM({X.shape[2]}->64, bidirectional) -> cat(h_fwd, h_bwd)=128 -> Dropout -> Linear(128,4)", consistency_dir=a.consistency_dir),
               iterations=it, stopped_early=stop, final_head_metrics=res, history=hist, gat_dir=a.gat_dir,
               gat_log_sha256=sha256(Path(a.gat_dir) / "gat_log.json"), role3_dir=a.role3_dir, environment=env_record("cpu"),
               note="Head metrics are the temporary 4-class head, not the final bagged-trees result. Test embeddings not exported.")
    (out / "bilstm_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
