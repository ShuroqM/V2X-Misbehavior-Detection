# Mostafa -> Mariam: what I need from your embeddings (after reading role6_gat_bilstm_poc)

Your prototype matches the shapes I expect: 128-D output from the final forward and backward
hidden states, 98-D window input, 10 windows. What is not there yet is the export, so this is
what my code reads.

## Export format
NPZ file with two arrays, plus a small manifest:

    sequence_ids   [n] strings, exactly Moaz's canonical sequence_id values, same order as his index
    embeddings     [n, 128] float

    manifest.json: {"file": "...npz", "sha256": "<of the npz>", "n_sequences": n}

I check your IDs against Moaz's index: any missing, extra, duplicate or reordered ID stops me.
I do not reorder your rows, so please keep his order.

Sketch:

    model.eval()                      # important: SequenceEncoder has dropout on the 128-D output
    with torch.no_grad():
        emb = torch.cat([model(xb) for xb in batches]).cpu().numpy()
    np.savez("test_emb.npz", sequence_ids=np.array(ids), embeddings=emb)

Without `eval()` the dropout (0.20) would randomize the embeddings and they would differ between exports.

## Things to settle with you
1. The 34 statistics inside your 98-D vector and the 34 statistics I summarize into 170 values must
   be the same numbers. Whether they get a second scaling is waiting on the Team Leader. Tell me
   which version you use so we do not end up with two.
2. Train and Validation embeddings first, so I can pick tree settings. Test embeddings only after
   you freeze GAT, BiLSTM and the GAT-embedding scaler.
3. Your notes say the descriptors are mean, std, min, max, final value (Eq. 19). That matches my
   proposal to the Team Leader. Thanks for the second reading of the paper.
4. Open from your notes, not mine: dropout placement, BiLSTM learning rate, GAT layers and heads.
   Please record what you finally choose, since none of it is paper-prescribed.
