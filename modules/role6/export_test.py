"""Export frozen Test embeddings for Mostafa. Run ONCE, after GAT, BiLSTM and the scalers are frozen.

    python export_test.py --graphs ... --gat-dir ... --role3-dir ... --bilstm-dir runs/bilstm_code_2022 --i-confirm-frozen
"""
import argparse, json
from pathlib import Path
import numpy as np, torch
from bilstm_authors import SequenceNet
from common import write_manifest
from sequences98 import apply_embedding_scaler, assemble, check_alignment, load_role3
from gat_authors import GraphStore

ap = argparse.ArgumentParser()
ap.add_argument("--graphs", required=True); ap.add_argument("--gat-dir", required=True); ap.add_argument("--role3-dir", required=True)
ap.add_argument("--bilstm-dir", required=True); ap.add_argument("--i-confirm-frozen", action="store_true")
a = ap.parse_args()
if not a.i_confirm_frozen:
    raise SystemExit("Refusing: pass --i-confirm-frozen only after GAT, BiLSTM and scalers are final.")
d = Path(a.bilstm_dir)
if (d / "TEST_EXPORTED.lock").exists():
    raise SystemExit("Test embeddings were already exported from this run (TEST_EXPORTED.lock).")
store = GraphStore(a.graphs); seq, st, _, gi = load_role3(a.role3_dir)
g = np.load(Path(a.gat_dir) / "gat_embeddings.npz", allow_pickle=True); check_alignment(g["graph_id"], gi, seq, st)
sc = json.load(open(d / "gat_embedding_scaler.json"))                      # fitted on Train in train_bilstm.py
X, y, sid, sp = assemble(apply_embedding_scaler(g["embedding"], sc), store.graph_id, seq, st)
net = SequenceNet(); net.load_state_dict(torch.load(d / "bilstm_last.pt")); net.eval()
m = sp == "Test"
with torch.no_grad():
    E = torch.cat([net.encoder(torch.from_numpy(X[m][i:i + 1024])) for i in range(0, int(m.sum()), 1024)]).numpy().astype(np.float32)
p = d / "embeddings_test.npz"
np.savez_compressed(p, sequence_ids=sid[m], embeddings=E); print(write_manifest(p, "n_sequences", int(m.sum())))
(d / "TEST_EXPORTED.lock").write_text("exported once\n")
