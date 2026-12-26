"""Read-only PB2 stereo diagnostics. Never returns a docking atom map or modifies eligibility."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


def compare(start, ref, limit=256):
    from rdkit import Chem

    def describe(mol):
        # The references omit H. Compare attachment counts, not file atom counts.
        # Capture stereo on the *original* graph before skeleton construction.
        heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        index = {a.GetIdx(): i for i, a in enumerate(heavy)}
        atoms = [(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(),
                  a.GetTotalNumHs(includeNeighbors=True), a.GetNumRadicalElectrons()) for a in heavy]
        if any(a.GetAtomicNum() <= 1 and (a.GetAtomicNum() != 1 or a.GetIsotope() or a.GetFormalCharge()
               or a.GetDegree() != 1 or a.GetNeighbors()[0].GetAtomicNum() <= 1) for a in mol.GetAtoms()):
            raise ValueError('unsupported hydrogen or dummy atom')
        slots = {}
        for a in heavy:
            if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
                if not a.HasProp('_CIPCode') or a.GetProp('_CIPCode') not in ('R', 'S'):
                    raise ValueError('unresolved atom stereo')
                slots[(index[a.GetIdx()],)] = a.GetProp('_CIPCode')
        edges, hydrogen_defined = {}, set()
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if i not in index or j not in index:
                continue
            key = tuple(sorted((index[i], index[j])))
            edges[key] = str(bond.GetBondType())
            stereo = bond.GetStereo()
            if stereo == Chem.BondStereo.STEREONONE:
                continue
            if stereo not in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
                raise ValueError('unresolved bond stereo')
            slots[key] = str(stereo)[-1]
            if any(k not in index for k in bond.GetStereoAtoms()):
                hydrogen_defined.add(key)
        params = Chem.RemoveHsParameters()
        params.removeDefiningBondStereo = True
        skeleton = Chem.RemoveHs(mol, params)
        if skeleton.GetNumAtoms() != len(heavy) or not heavy:
            raise ValueError('incomplete diagnostic skeleton')
        return skeleton, atoms, edges, slots, hydrogen_defined

    s, sa, se, ss, sh = describe(start)
    r, ra, re, rs, rh = describe(ref)
    if len(sa) != len(ra) or len(se) != len(re):
        raise ValueError('graph size mismatch')
    matches = r.GetSubstructMatches(s, useChirality=False, uniquify=False, maxMatches=limit+1)
    if len(matches) > limit:
        raise ValueError('mapping enumeration truncated')
    outcomes = set()
    count = 0
    for mapping in matches:
        if any(sa[i] != ra[j] for i, j in enumerate(mapping)):
            continue
        inverse = {j: i for i, j in enumerate(mapping)}
        def remap(key):
            return tuple(sorted(inverse[j] for j in key))
        if {remap(k): v for k, v in re.items()} != se:
            continue
        mapped = {remap(k): v for k, v in rs.items()}
        differences = []
        for k in sorted(ss.keys() | mapped.keys()):
            if ss.get(k) == mapped.get(k):
                continue
            category = 'opposite' if k in ss and k in mapped else 'unspecified'
            symbol = '-'.join(s.GetAtomWithIdx(i).GetSymbol() for i in k)
            via_h = k in sh or k in {remap(h) for h in rh}
            differences.append((category, symbol, k, ss.get(k), mapped.get(k), via_h))
        count += 1
        outcomes.add(tuple(differences))
    if not count:
        raise ValueError('no exact H-count/charge/bond preserving mapping')
    if len(outcomes) > 1:
        return 'map_ambiguous', count, sorted(outcomes, key=repr)
    differences, = outcomes
    kinds = {d[0] for d in differences}
    return '+'.join(sorted(kinds)) or 'no_label_difference', count, differences


def main():
    import rdkit
    from rdkit import Chem
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    root = parser.parse_args().source
    if rdkit.__version__ != '2026.09.3' and rdkit.__version__ != '2026.9.3':
        raise ValueError('requires pinned RDKit 2026.9.3')
    manifest = (root/'source.json').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != '8ff74780ed7f05a2cead087381e46bd3559dbb4e76381e59b8b455d4a1496e38':
        raise ValueError('PB2 source manifest mismatch')
    roster = {t['target_id']: t['files'] for t in json.loads(manifest)['targets']}
    writer = csv.writer(sys.stdout)
    writer.writerow(['target_id','diagnostic_only','mappings','differences_start_heavy_0based','start_sha256','reference_sha256'])
    for tid in ('5SAK_ZRY','8D5D_5DK','6XHT_V2V','7B94_ANP','8G0V_YHT'):
        molecules, hashes = [], []
        for name in (tid+'_ligand_start_conf.sdf', tid+'_ligand.sdf'):
            file, = [v for v in roster[tid].values() if Path(v['path']).name == name]
            data = (root/file['path']).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != file['sha256']:
                raise ValueError('source digest mismatch')
            supplier = Chem.SDMolSupplier()
            supplier.SetData(data, removeHs=False, strictParsing=True)
            mol, = supplier
            if mol is None:
                raise ValueError('unreadable molecule')
            molecules.append(mol)
            hashes.append(digest)
        status, count, differences = compare(*molecules)
        writer.writerow([tid, status, count, json.dumps(differences), *hashes])


if __name__ == '__main__':
    main()
