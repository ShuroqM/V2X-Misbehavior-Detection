# Role Handoff Map

1. **Role 2 (Raafat)** supplies standardized four-class message data and Train-fitted physical scaling outputs. Role 3 consumes the standardized split files and their scaler/manifest.
2. **Role 3 (Moaz)** consumes Role 2 outputs and creates per-window directed graphs, 34 graph statistics, and 10-window sequence indexes/statistics. Role 6 consumes the approved graph/sequence artifacts.
3. **Role 4 (Mostafa)** owns the physical/temporal feature branch, feature contracts, bagged-tree classifier, alignment checks, and evaluation utilities. Its 170-D/298-D contracts must align with Role 6 embeddings on identical sequence IDs.
4. **Role 5 (Abdelrahman)** is a separate replay-attribution research path. It consumes message/identity/time evidence; it does not sit inside the four-class GAT–BiLSTM detection path.
5. **Role 6 (Mariam)** owns GAT/BiLSTM training and embedding exports. The Role 6 package vendors Role 3 dependencies; the canonical Week 2 Role 3 source is separately retained under `modules/role3/`.

## Required integration checks
- Same canonical `scenario`, `split`, `window_id`, and `sequence_id` definitions across handoffs.
- Feature column order and dimensionality validated from the manifests, not inferred from array shape alone.
- Train-only scaler fitting; Validation used for model selection.
- Test embeddings exported only after model freeze; physical-only and fused Test metrics run together in one final evaluation invocation.
- Role 5 attribution metrics reported separately from sequence-level detection metrics.
