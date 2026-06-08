# Near-optimality of the coupling readout

Tests whether a cheap learned correction or selective re-screening can beat coupling. `retrain_residual.py`/`retrain_2body.py`/`retrain_offdiag.py` train a zero-initialised residual on coupling with occupation / two-body / off-diagonal-coherence features (all tie coupling). `hybrid_select.py` is the two-stage shortlist-then-screen compromise (~2-8% fewer ops). `dyn_readout.py` is the (inert) training-free dynamic readout. See `comparison.csv` (Table selectoropt).

## MP2-weighted ranking baseline (reviewer revision)
`mp2_baseline.py` ranks double excitations by the MP2 amplitude |h|/|Delta_eps| and by
the MP2 pair-energy contribution |h|^2/|Delta_eps| (orbital energies from a Hartree-Fock
calculation in the same active space), under identical incremental construction and the
same operator pool as the coupling readout. Reproduce:
  python scripts/mp2_baseline.py --mols <comma-list> --max_ops 40 --out mp2.json
Data: mp2_44.json (12 mols, (4,4)), mp2_66.json (30 mols, (6,6)); graph_44.json is the
paired coupling-readout result at (4,4). Result (paper Table tab:mp2): adding the energy
denominator does not improve selection -- (4,4) all selectors identical (mean 1.75 ops);
(6,6) MP2-amplitude matches the bare coupling exactly in mean ops (8.23), MP2-energy is
marginally worse (8.37); all reach chemical accuracy.

## Can a learned / 2-RDM selector beat the coupling readout? (reviewer investigation)
A ladder of increasingly expressive selectors, all trained on the ADAPT trajectories with a
held-out molecule split, plus the information-ceiling probes. None beats the training-free
coupling readout on operator count; the limit is information, not architecture.

Scripts (reproduce in order):
  rdm_probe.py / gen_2rdm.py     -- rank by the EXACT ground-state 2-RDM amplitude |Gamma_ijab|
                                    (information ceiling). (6,6): 7.90 ops vs coupling 8.23,
                                    gradient 7.63.  -> data/fci_amp_66.json
  retrain_residual_seq.py        -- graph-conditioned sequential (GRU) residual (held-out top-1
                                    0.41, worse than coupling 0.46). -> data/residual_seq.pt
  set_residual.py / set_eval.py  -- permutation-equivariant Set-Transformer residual; ties
                                    coupling on held-out operator count (7.12 vs 7.06).
                                    -> data/residual_set.pt, data/set_eval_66.json
  build_2rdm_data.py             -- ground-truth particle-particle 2-RDM (PSD Gram) per (6,6)
                                    molecule. -> data/rdm2_data_66.npz  (trace=15 = N(N-1)/2)
  train_cholesky_2rdm.py         -- N-representable 2-RDM regressor (PSD via Cholesky + trace
                                    constraint, Frobenius loss). 2.7% Frobenius error yet selects
                                    ~2x worse (13.5 vs 7.1 ops). -> data/cholesky_2rdm.pt, data/cholesky_eval_66.json
  tn_truncation.py               -- optimal rank-r (tensor-network upper-bound) truncation of the
                                    exact 2-RDM; compression is worse than the free readout until
                                    near-full rank. -> data/tn_truncation_66.json
  mp2_baseline.py                -- MP2 2-RDM ranking (no gain; 8.23 = coupling).
  make_2rdm_fig.py               -- paper Fig. (information ceiling + TN truncation).

Key diagnostic: the selection-relevant block Gamma_ijab is only 1.8% of the 2-RDM Frobenius
norm, so global (Frobenius) 2-RDM accuracy does not imply selection accuracy.
