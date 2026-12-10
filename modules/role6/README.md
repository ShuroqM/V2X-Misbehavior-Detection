# Role 6 - GAT & BiLSTM proof of concept

Run (from this folder):
    pip install -r requirements.txt        # on Intel Macs with torch 2.2.2: pip install "numpy<2"
    python env_report.py
    python -m pytest test_shapes.py -v     # expect 10 passed

Files:
- gat_prototype.py     plain-PyTorch GAT (8 features -> 64-D graph vector), optional PyG encoder
- bilstm_prototype.py  98-D window fusion, BiLSTM (10 windows -> 128-D)
- test_shapes.py       shape / invariance / gradient tests
- env_report.py        prints versions and runs a minimal forward pass
- training_notes.md    paper facts, citations, open questions

Not included: trained weights or results. Shape and pipeline proof only.
Add your own env_report.txt, test_log.txt and requirements.lock.txt from your Mac.
