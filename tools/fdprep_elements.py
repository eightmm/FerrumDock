"""Read-only periodic element inventory of a fixed-column single-model PDB.

Optional external backend: call meeko_offline.load_backend() before inventory().
Elements come only from columns 77-78. Nothing is selected, typed, repaired or
inferred from atom names, valence or charge.
"""
import math
import re

import meeko_offline as pi

WARNING = ('Atomic weights and radii are values as reported by RDKit and may be generic '
           'defaults or placeholders. They are not qualified scoring, typing or force-field '
           'parameters.')
SCOPE = ('Read-only inventory of supplied ATOM/HETATM records; not a selection or support '
         'claim. No valence, charge or element is assigned or changed.')
PROPERTIES = dict(atomic_weight=('GetAtomicWeight', 'unified atomic mass unit'),
                  covalent_radius=('GetRcovalent', 'angstrom'),
                  vdw_radius=('GetRvdw', 'angstrom'))


def _value(table, getter, z):
    try:
        value = float(getattr(table, getter)(z))
    except (RuntimeError, ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _number(text, label, number):
    if not re.fullmatch(r' *[+-]?(\d+(\.\d*)?|\.\d+) *', text):
        raise ValueError(f'invalid {label} on PDB line {number}')
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f'nonfinite {label} on PDB line {number}')
    return value


def _atoms(data, symbols):
    """Strictly parse atom records; symbols maps upper-case text to canonical symbol."""
    try:
        text = data.decode('ascii')
    except UnicodeDecodeError:
        raise ValueError('PDB input must be ASCII') from None
    atoms, serials, names, residues = [], set(), set(), {}
    ended = False
    # Split on LF only: other separators must fail the control-character check.
    for number, line in enumerate(text.split('\n'), 1):
        line = line.removesuffix('\r')
        if not line.isprintable() and line:
            raise ValueError(f'control character on PDB line {number}')
        record = line[:6]
        if record.rstrip() in ('MODEL', 'ENDMDL') or line.startswith(('MODEL', 'ENDMDL')):
            raise ValueError('select a single PDB model before inventory')
        if record.rstrip() == 'END':
            ended = True
        if not line.upper().lstrip().startswith(('ATOM', 'HETATM')):
            continue
        if record not in ('ATOM  ', 'HETATM'):
            raise ValueError(f'malformed atom record name on PDB line {number}')
        if ended:
            raise ValueError(f'atom record after END on PDB line {number}')
        if (len(line) < 78 or len(line.rstrip()) > 80
                or any(line[i] != ' ' for i in (11, 20, 27, 28, 29))):
            raise ValueError(f'invalid PDB columns on line {number}')
        if not re.fullmatch(r' *\d+', line[6:11]) or int(line[6:11]) <= 0:
            raise ValueError(f'invalid atom serial on PDB line {number}')
        serial = int(line[6:11])
        if serial in serials:
            raise ValueError(f'duplicate atom serial {serial} on PDB line {number}')
        if line[16] != ' ':
            raise ValueError(f'alternate location on PDB line {number}')
        name, resname = line[12:16].strip(), line[17:20].strip()
        if not name or not resname or not re.fullmatch(r' *-?\d+', line[22:26]):
            raise ValueError(f'missing or invalid atom/residue identity on PDB line {number}')
        for start, label in ((30, 'x coordinate'), (38, 'y coordinate'), (46, 'z coordinate')):
            _number(line[start:start + 8], label, number)
        for start, label in ((54, 'occupancy'), (60, 'temperature factor')):
            if line[start:start + 6].strip():
                _number(line[start:start + 6], label, number)
        element = line[76:78].strip().upper()
        if element in ('D', 'T'):
            raise ValueError(f'isotope label {element} is unsupported on PDB line {number}')
        if element not in symbols:
            raise ValueError(f'missing or unknown element symbol {line[76:78]!r} on PDB line {number}')
        charge = line[78:80]
        if charge.strip() and not re.fullmatch(r'\d[+-]', charge):
            raise ValueError(f'malformed charge field on PDB line {number}')
        key = (line[21], int(line[22:26]), line[26])
        identity = (resname, record)
        if residues.setdefault(key, identity) != identity:
            raise ValueError(f'ambiguous residue identifier on PDB line {number}')
        if (key, name) in names:
            raise ValueError(f'ambiguous duplicate atom name in residue on PDB line {number}')
        serials.add(serial)
        names.add((key, name))
        # raw keeps every source column, including the uninterpreted charge field.
        atoms.append(dict(line=number, serial=serial, element=symbols[element], residue=key,
                          residue_name=resname, charge_field=charge, raw=line))
    if not atoms:
        raise ValueError('no ATOM or HETATM records')
    return atoms


def inventory(data: bytes) -> dict:
    """Return a JSON-serializable element table and source atom records."""
    table = pi.Chem.GetPeriodicTable()
    # Enumerate once so unknown input never reaches RDKit (which logs a stack trace).
    elements = [(z, table.GetElementSymbol(z)) for z in range(1, 119)]
    atoms = _atoms(data, {symbol.upper(): symbol for _, symbol in elements})
    counts = {symbol: 0 for _, symbol in elements}
    seen = {symbol: {} for _, symbol in elements}
    for atom in atoms:
        chain, resseq, icode = key = atom['residue']
        counts[atom['element']] += 1
        seen[atom['element']].setdefault(key, dict(chain=chain, number=resseq, insertion_code=icode,
                                                   name=atom['residue_name']))
        atom['residue'] = dict(chain=chain, number=resseq, insertion_code=icode,
                               name=atom.pop('residue_name'))
    rows = [dict(symbol=symbol, Z=z,
                 **{field: _value(table, getter, z) for field, (getter, _) in PROPERTIES.items()},
                 atom_count=counts[symbol], residue_count=len(seen[symbol]),
                 residues=list(seen[symbol].values()))
            for z, symbol in elements]
    return dict(schema='fdprep-element-inventory-v1', source_sha256=pi.sha256(data),
                source=dict(provider='RDKit Chem.GetPeriodicTable()', rdkit_version=pi.version('rdkit')),
                units={field: unit for field, (_, unit) in PROPERTIES.items()},
                warning=WARNING, scope=SCOPE, atom_count=len(atoms),
                residue_count=len({key for found in seen.values() for key in found}),
                present=[symbol for _, symbol in elements if counts[symbol]],
                table=rows, atoms=atoms)
