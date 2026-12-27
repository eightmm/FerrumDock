"""Audit structural exposure to panel v2 without using experimental labels for selection."""
import argparse
import json
from pathlib import Path

from leakage_audit import (Chem, PairwiseAligner, audit_pair, ligand_keys, load_panel_v2,
                           receptor_chains)
from casf_native import atomic_json, digest, require, roster


def main():
    import Bio, rdkit
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','manifest','targets','out'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    require(Chem is not None and PairwiseAligner is not None,'RDKit and Biopython required')
    panel = roster(args.root)
    dev, held = load_panel_v2(args.manifest,args.targets)
    require((len(dev),len(held))==(82,39) and len({r['target_id'] for r in dev+held})==121,'panel drift')
    args.out.mkdir()
    rows = []
    for code in panel:
        folder = args.root/'coreset'/code
        protein, ligand = folder/f'{code}_protein.pdb',folder/f'{code}_ligand.mol2'
        mol = Chem.MolFromMol2File(str(ligand),removeHs=False)
        smiles = Chem.MolToSmiles(Chem.RemoveHs(mol)) if mol is not None else ''
        canon, scaffold, error = ligand_keys(smiles)
        rows.append(dict(pdb=code,target_id=code,chains=receptor_chains(protein),smiles=canon,
                         scaffold=scaffold,ligand_error=error,protein_sha=digest(protein),ligand_sha=digest(ligand)))
    atomic_json(args.out/'inputs.private.json',dict(panel=dev+held,casf=rows))
    stats = audit_pair(dev+held,rows,'all previous panel v2 vs CASF native')
    atomic_json(args.out/'pairs.private.json',stats)
    # Also exclude entire CASF groups if even one member fails the strict audit.
    clean = set(stats['clean_strict_ids'])
    excluded = {info['target'] for code,info in panel.items() if code not in clean}
    groups = sorted(code for code,info in panel.items() if info['target'] not in excluded)
    summary = dict(script=digest(__file__),inputs=digest(args.out/'inputs.private.json'),
                   audit=digest(args.out/'pairs.private.json'),rdkit=rdkit.__version__,biopython=Bio.__version__,
                   strict=len(clean),strict_whole_groups=len(groups)//5,
                   counts={key:len(stats[key]) for key in ('missing_train','missing_test','exact_pdb_overlap',
                           'exact_smiles_overlap','same_murcko_scaffold','seq_ratio_ge_0_30','seq_ratio_ge_0_50')})
    atomic_json(args.out/'summary.json',summary)
    print(json.dumps(summary))


if __name__=='__main__':
    main()
