import os
adapt_path = '/home/ucas/workspace/QC_base_graph/src/data/trajectories_adapt'
adapt_files = [f for f in os.listdir(adapt_path) if f.endswith('_adapt.json')]
adapt_formulas = {f.replace('_adapt.json','') for f in adapt_files}
db_formulas = {'CH4', 'H3N', 'H2O', 'C2H2', 'CHN', 'CH2O', 'C2H6', 'CH4O', 'C2H3N', 'CH3NO'}
overlap = db_formulas & adapt_formulas
print('Overlap:', len(overlap), 'molecules:', sorted(overlap))
print('DB only (no traj):', sorted(db_formulas - adapt_formulas))
print('Traj only (no DB, first 5):', sorted(adapt_formulas - db_formulas)[:5])
print('Total adapt molecules:', len(adapt_formulas))