import sys, time, logging, json, argparse
import numpy as np
import pennylane as qml
from pennylane import qchem
import pennylane.numpy as plnp

sys.path.insert(0, '/home/ucas/workspace/QC_base_graph/src/model')
sys.path.insert(0, '/home/ucas/workspace/QC_base_graph/scripts')
logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(message)s')
logger = logging.getLogger(__name__)

MOL_DB = {
    'H2O':  {'symbols':['O','H','H'],         'coords':[[0,0,0.12],[0.76,0,-0.47],[-0.76,0,-0.47]],  'ae':4,'ao':4},
    'CH4':  {'symbols':['C','H','H','H','H'],  'coords':[[0,0,0],[0.63,0.63,0.63],[0.63,-0.63,-0.63],[-0.63,0.63,-0.63],[-0.63,-0.63,0.63]], 'ae':4,'ao':4},
    'NH3':  {'symbols':['N','H','H','H'],      'coords':[[0,0,0.12],[0,0.94,-0.28],[0.81,-0.47,-0.28],[-0.81,-0.47,-0.28]], 'ae':4,'ao':4},
    'LiH':  {'symbols':['Li','H'],             'coords':[[0,0,-0.80],[0,0,0.80]],  'ae':2,'ao':4},
    'C2H2': {'symbols':['C','C','H','H'],      'coords':[[0,0,0.60],[0,0,-0.60],[0,0,1.24],[0,0,-1.24]], 'ae':6,'ao':6},
    'CO':   {'symbols':['C','O'],              'coords':[[0,0,-0.65],[0,0,0.65]],  'ae':6,'ao':6},
    'CH4O': {'symbols':['C','O','H','H','H','H'], 'coords':[[0,0,0],[0,0,1.43],[1.03,0,-0.42],[-0.51,0.89,-0.42],[-0.51,-0.89,-0.42],[0,0,-0.75]], 'ae':6,'ao':7},
    'C2H6': {'symbols':['C','C','H','H','H','H','H','H'], 'coords':[[0,0,0.76],[0,0,-0.76],[0.89,0,1.19],[-0.89,0,1.19],[0,1.02,0.76],[-0.89,0,-1.19],[0.89,0,-1.19],[0,-1.02,-0.76]], 'ae':6,'ao':7},
}

def run_uccsd(mol_name, max_iter=200):
    cfg = MOL_DB[mol_name]
    ae, ao = cfg['ae'], cfg['ao']
    H, nq = qchem.molecular_hamiltonian(
        cfg['symbols'], np.array(cfg['coords'], dtype=float),
        active_electrons=ae, active_orbitals=ao, basis='sto-3g')
    hf_state = qchem.hf_state(ae, nq)
    singles, doubles = qchem.excitations(ae, nq)
    s_wires, d_wires = qml.qchem.excitations_to_wires(singles, doubles)
    dev = qml.device('lightning.qubit', wires=nq)
    @qml.qnode(dev)
    def hf_c():
        qml.BasisState(hf_state, wires=range(nq))
        return qml.expval(H)
    hf_e = float(hf_c())
    @qml.qnode(dev)
    def cost(p):
        qml.UCCSD(p, wires=range(nq), s_wires=s_wires, d_wires=d_wires, init_state=hf_state)
        return qml.expval(H)
    opt = qml.GradientDescentOptimizer(stepsize=0.05)
    p = plnp.zeros(len(singles) + len(doubles))
    t0 = time.time()
    for _ in range(max_iter):
        p, e = opt.step_and_cost(cost, p)
    return hf_e, float(e), time.time() - t0

def get_agent_de(ablation_dir, mol):
    try:
        with open(ablation_dir + '/full_results.json') as f:
            data = json.load(f)
        return data.get('hetero', {}).get(mol, {}).get('mean_improvement', float('nan'))
    except:
        return float('nan')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ablation-dir',
        default='/home/ucas/workspace/QC_base_graph/outputs/ablation_2026-05-19_12-08-28')
    ap.add_argument('--mols', nargs='+',
        default=['H2O','CH4','NH3','LiH','C2H2','CO','CH4O','C2H6'])
    ap.add_argument('--uccsd-iters', type=int, default=200)
    args = ap.parse_args()

    print('='*75)
    print('%-8s  %10s  %14s  %14s  %10s' % ('Mol','E_HF(Ha)','UCCSD_dE(mHa)','Agent_dE(mHa)','Recovery%'))
    print('-'*75)
    rows = {}
    for mol in args.mols:
        logger.info('=== ' + mol + ' ===')
        row = {}
        try:
            hf_e, uccsd_e, t = run_uccsd(mol, args.uccsd_iters)
            row['hf_e'] = hf_e
            row['uccsd_de'] = (hf_e - uccsd_e) * 1000
            row['t'] = t
            logger.info('  UCCSD E=%.6f Ha  dE=%.2f mHa  (%.1fs)' % (uccsd_e, row['uccsd_de'], t))
        except Exception as ex:
            logger.warning('  UCCSD failed: ' + str(ex))
            row = {'hf_e': float('nan'), 'uccsd_de': float('nan'), 't': float('nan')}
        agent_ha = get_agent_de(args.ablation_dir, mol)
        row['agent_de'] = agent_ha * 1000
        u = row.get('uccsd_de', float('nan'))
        row['pct'] = row['agent_de'] / u * 100 if (u == u and u > 0) else float('nan')
        rows[mol] = row
        pct_str = '%.1f' % row['pct'] if row['pct'] == row['pct'] else 'nan'
        print('%-8s  %10.4f  %14.2f  %14.2f  %9s%%' % (
            mol, row.get('hf_e', float('nan')),
            row.get('uccsd_de', float('nan')),
            row['agent_de'], pct_str))
    print('='*75)
    pcts = [r['pct'] for r in rows.values() if r.get('pct', float('nan')) == r.get('pct', float('nan'))]
    if pcts:
        print('Mean recovery: %.1f%%  Best: %.1f%%  Worst: %.1f%%' % (np.mean(pcts), max(pcts), min(pcts)))
    out = args.ablation_dir + '/comparison_uccsd.json'
    with open(out, 'w') as f:
        json.dump(rows, f, indent=2)
    logger.info('Saved to ' + out)

if __name__ == '__main__':
    main()
