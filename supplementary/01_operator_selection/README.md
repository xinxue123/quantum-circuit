# Operator selection (central result)

The training-free **coupling readout** ranks operators by the Hamiltonian-coupling magnitude on the graph's excitation edges (zero quantum evaluations). `adapt_compare.py` implements all selectors (graph/learned/gradient/random/...); `adapt_batch.py`/`run_scaling.sh` run the (6,6)/(8,8) scaling. `make_pipeline_fig.py` draws Fig. 1. See `comparison.csv` (Tables scaling, adapt).

## QM9 benchmark (training-free readout)
`make_qm9_readout_fig.py` plots Fig. (QM9): the coupling readout reaches chemical accuracy on all 128/128 QM9 molecules at (4,4) (mean 1.8 operators, zero quantum selection cost), training-free. Regenerate the data with
```
python scripts/adapt_batch.py --molecules=<128 qm9 (4,4) keys> --modes=graph --max_ops=26 --out outputs/.../qm9_readout.json
```
then `python scripts/make_qm9_readout_fig.py`. Data: `data/qm9_readout.json`.
