"""Describe PDB residue spellings with local Gemmi/CCD annotations; never substitute a parent."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re


def component(name, cache, entries):
    import gemmi
    if gemmi.__version__ != '0.7.5':
        raise ValueError('expected Gemmi 0.7.5')
    info = gemmi.find_tabulated_residue(name)
    annotation = dict(name=name, gemmi_class=info.kind.name,
                      gemmi_letter=info.one_letter_code.strip(), ccd_type='',
                      ccd_parent='', ccd_letter='', ccd_charge='', ccd_sha256='')
    if name not in entries:
        return annotation
    if not re.fullmatch('[A-Z0-9]{1,3}', name):
        raise ValueError(f'unsupported CCD identifier {name}')
    data = (cache / 'ccd' / (name + '.cif')).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != entries[name]['sha256'] or entries[name]['name'] != name:
        raise ValueError(f'CCD hash or name mismatch for {name}')
    block = gemmi.cif.read_string(data).sole_block()

    def field(key):
        value = block.find_value('_chem_comp.' + key)
        return gemmi.cif.as_string(value) if value else ''

    if field('id') != name:
        raise ValueError(f'CCD component mismatch for {name}')
    annotation.update(ccd_type=field('type'), ccd_parent=field('mon_nstd_parent_comp_id'),
                      ccd_letter=field('one_letter_code'), ccd_charge=field('pdbx_formal_charge'),
                      ccd_sha256=digest)
    return annotation


def catalog(paths, cache=None):
    counts, files = Counter(), Counter()
    elements = defaultdict(set)
    for path in paths:
        residues = set()
        for line in path.read_text('ascii').splitlines():
            if line.startswith(('MODEL ', 'ENDMDL')):
                raise ValueError('expected one model without MODEL records')
            if line.startswith(('ATOM  ', 'HETATM')):
                name = line[17:20].strip()
                residues.add((name, line[21:27]))
                elements[name].add(line[76:78].strip().title())
        counts.update(name for name, _ in residues)
        files.update({name for name, _ in residues})
    entries = json.loads((cache / 'ccd.json').read_text()) if cache else {}
    return [dict(**component(name, cache, entries), structures=files[name], residues=counts[name],
                 observed_elements=' '.join(sorted(elements[name]))) for name in sorted(counts)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdb', nargs='+', type=Path)
    parser.add_argument('--ccd', type=Path)
    parser.add_argument('-o', '--out', type=Path, required=True)
    args = parser.parse_args()
    rows = catalog(args.pdb, args.ccd)
    if not rows:
        parser.error('no residue records')
    with args.out.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
