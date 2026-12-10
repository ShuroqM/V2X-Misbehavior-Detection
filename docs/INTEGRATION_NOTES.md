# Integration notes (first pass)

This package contains code and tests only. The original ZIP files remain untouched.

Before using the graph pipeline on real data, validate: (1) label capitalization and attack-type mapping between Role 2 and Role 3; (2) node-key convention; (3) physical feature formulas and units; (4) timestamp/window reference policy; (5) scaler fit only on Train and reuse on Validation/Test.

Do not interpret the imported unit-test pass as proof that the full Role 2 -> Role 3 pipeline works on the complete dataset.
