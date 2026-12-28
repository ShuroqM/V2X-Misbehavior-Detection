# Source Manifest

Week 1 baseline: `V2X-Misbehavior-Detection.zip` (user-provided local repository snapshot, branch `integration`).

Week 2 submissions incorporated:
- Data Preparation / Raafat: `V2X_Project_updated.zip`
- Graph Construction / Moaz: `V2X_role3_v2_6.zip`
- Classification / Mostafa: `role4_v2x.zip`
- Attribution / Abdelrahman: `V2X_Role5 (2).zip`
- Neural Models / Mariam: `role6_real_data_stage.zip`

The implementation is organized by function under `modules/`: data preparation, graph/sequence construction, neural models, classification, and the separate attribution extension. Shared implementation files are kept in one canonical location wherever practical. Generated datasets, Parquet outputs, binary model checkpoints, and generated embedding arrays are excluded from this source release and are not overwritten or represented as newly regenerated.
