"""Stage 1: train the GAT with the temporary 4-class head, then export one 64-D embedding per graph.

    python train_gat.py --graphs graphs/graphs_floored.npz --preset code --seed 2022 --out runs/gat_code_2022

Follows the authors' MATLAB loop: one graph per Adam step (batch_size 1), the epoch with the lowest
mean Validation loss is kept, and the temporary head is not used afterwards.
Writes: gat_best.pt, gat_log.json (config, environment, per-epoch losses), gat_embeddings.npz
(graph_id, embedding [G,64], RAW = not yet standardized) and its manifest.
"""
import argparse, copy, json, time
from pathlib import Path
import numpy as np
import torch
from gat_authors import AuthorsGAT, GraphStore
from common import PRESETS, env_record, sha256, write_manifest


def mean_loss(model, store, idx, device, chunk=512):
    model.eval(); tot = 0.0; correct = 0
    with torch.no_grad():
        for i in range(0, len(idx), chunk):
            X, A, m, y = store.batch(idx[i:i + chunk], device)
            z = model.embed(X, A, m)
            tot += model.loss(z, y).item() * len(y)
            correct += (model.logits(z).argmax(1) == y).sum().item()
    return tot / len(idx), correct / len(idx)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--preset", choices=list(PRESETS), default="code")
    ap.add_argument("--lr", type=float); ap.add_argument("--epochs", type=int); ap.add_argument("--batch-size", type=int)
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit-train", type=int, default=0, help="debug: use only the first N Train graphs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = dict(PRESETS[a.preset]); cfg.update({k: v for k, v in dict(lr=a.lr, epochs=a.epochs, batch_size=a.batch_size).items() if v})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    device = torch.device(a.device)

    store = GraphStore(a.graphs)
    assert store.valid.all(), "invalid graphs present; handle exclusions before training"
    tr = np.where(store.split == "Train")[0]; va = np.where(store.split == "Validation")[0]
    if a.limit_train: tr = tr[rng.permutation(len(tr))[:a.limit_train]]
    print(f"graphs: train {len(tr)}, validation {len(va)}, total {len(store)}; config {cfg}")

    model = AuthorsGAT().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    best, best_state, hist = float("inf"), copy.deepcopy(model.state_dict()), []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); t0 = time.time(); order = rng.permutation(tr); tot = 0.0
        for i in range(0, len(order), cfg["batch_size"]):
            X, A, m, y = store.batch(order[i:i + cfg["batch_size"]], device)
            loss = model.loss(model.embed(X, A, m), y)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(y)
        vl, vacc = mean_loss(model, store, va, device)
        hist.append(dict(epoch=epoch, train_loss=tot / len(order), val_loss=vl, val_acc=vacc, seconds=round(time.time() - t0, 1)))
        print(hist[-1], flush=True)
        if vl < best:
            best, best_state = vl, copy.deepcopy(model.state_dict()); hist[-1]["best"] = True
    model.load_state_dict(best_state); torch.save(best_state, out / "gat_best.pt")

    model.eval(); Z = []
    with torch.no_grad():
        for i in range(0, len(store), 1024):
            X, A, m, _ = store.batch(np.arange(i, min(i + 1024, len(store))), device)
            Z.append(model.embed(X, A, m).cpu().numpy())
    Z = np.concatenate(Z).astype(np.float32)
    assert Z.shape == (len(store), 64) and np.isfinite(Z).all()
    emb = out / "gat_embeddings.npz"
    np.savez_compressed(emb, graph_id=store.graph_id, embedding=Z)
    man = write_manifest(emb, "n_graphs", len(store))
    log = dict(config=cfg, preset=a.preset, seed=a.seed, limit_train=a.limit_train, graphs_file=a.graphs,
               graphs_sha256=sha256(a.graphs), history=hist, best_val_loss=best, environment=env_record(device),
               embeddings_manifest=man,
               note="Embeddings are RAW (not standardized). Standardize on Train only in build_inputs.py.")
    (out / "gat_log.json").write_text(json.dumps(log, indent=2))
    print("done; best val loss", round(best, 4))


if __name__ == "__main__":
    main()
