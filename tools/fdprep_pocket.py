"""General fail-closed pocket-cropped receptor builder with exact observed ACE/NME caps.

Experimental opt-in preparation mode (`scope: "pocket-cropped-v1"`).  Does NOT
alter strict default full-receptor preparation or full-receptor coverage counts.

Scientific & mathematical invariants:
1. Requires an explicit axis-aligned docking box (`center`, `size` in A) and a
   spatial margin >= 8.0 A (default 10.0 A) so every receptor atom within the
   full 8.0 A AutoDock Vina interaction cutoff of any point inside the box is
   retained unchanged.
2. Whole-residue + covalent-group retention: retains every residue having at
   least one heavy atom within Euclidean distance <= margin of the box AABB,
   then transitively closes over CONECT, SSBOND, and same-asymmetric-unit LINK
   records so no residue, disulfide, glycan, or metal coordination sphere is
   ever split in half.
3. Exact observed-coordinate boundary capping: wherever cropping breaks a
   continuous observed polymer chain (C-N in 1.10..1.65 A, no intervening TER),
   bridges short 1-2 residue gaps to prevent cap overlap, inserts clean TER
   boundaries, and caps artificial N-terminal cuts with ACE (CH3, C, O taken
   verbatim from observed residue i-1 CA, C, O) and artificial C-terminal cuts
   with NME (N, CH3 taken verbatim from observed residue i+1 N, CA).  Zero
   invented heavy coordinates and zero fake zwitterionic charges at cut sites.
4. Full provenance & validation: emits `REMARK FerrumDock pocket-crop ...` in
   PDBQT and `pocket-crop=<sha256>` in fdmol `preparation_options`, and
   verifies exact coordinate identity, cap peptide bonds, neutral cap states,
   and completeness within box + margin.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from fdprep_carbonyl import SIDE
import meeko_offline as pi

RULE = 'pocket-crop-v1'
SCOPE = 'pocket-cropped-v1'
MIN_MARGIN_A = 8.0
DEFAULT_MARGIN_A = 10.0
PEPTIDE_MIN_A = 1.10
PEPTIDE_MAX_A = 1.65
STANDARD_AA = frozenset(SIDE.keys()) | frozenset({'HID', 'HIE', 'HIP', 'CYX', 'CYM', 'ASH', 'GLH', 'LYN'})
METAL_ELEMENTS = frozenset({'LI', 'NA', 'K', 'RB', 'CS', 'MG', 'CA', 'SR', 'BA', 'MN', 'FE', 'CO', 'NI', 'CU', 'ZN', 'CD', 'HG', 'MO', 'W', 'V', 'CR', 'AL'})


def _check(condition, message):
    if not condition:
        raise ValueError('pocket-crop: ' + message)


def load_box(box_or_path):
    """Load and validate a box specification dict or JSON file path."""
    if isinstance(box_or_path, (str, Path)):
        data = json.loads(Path(box_or_path).read_text(encoding='utf-8'))
    elif isinstance(box_or_path, dict):
        data = box_or_path
    else:
        raise ValueError('pocket-crop: box must be a dict or JSON file path')
    _check('center' in data and 'size' in data, 'box JSON must contain "center" and "size"')
    center = [float(v) for v in data['center']]
    size = [float(v) for v in data['size']]
    _check(len(center) == 3 and all(math.isfinite(v) for v in center), 'box center must be 3 finite floats')
    _check(len(size) == 3 and all(math.isfinite(v) and v > 0.0 for v in size), 'box size must be 3 positive finite floats')
    return dict(center=center, size=size)


def _aabb_dist(point, bmin, bmax):
    dx = max(0.0, bmin[0] - point[0], point[0] - bmax[0])
    dy = max(0.0, bmin[1] - point[1], point[1] - bmax[1])
    dz = max(0.0, bmin[2] - point[2], point[2] - bmax[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _parse_source(source):
    _check(isinstance(source, (bytes, bytearray)), 'source must be bytes')
    text = bytes(source).decode('ascii')
    lines = text.splitlines(True)
    residues = []       # list of dicts: key, site, resname, record, atoms, ter_after, seg_id
    res_by_key = {}
    site_to_keys = defaultdict(list)
    serial_to_key = {}
    conects = []        # list of (serial, [neighbors])
    header_lines = []
    current_key = None
    seg_id = 0
    for lineno, line in enumerate(lines, 1):
        tag = line[:6]
        if tag.strip() in ('MODEL', 'ENDMDL'):
            raise ValueError('pocket-crop: multi-model PDB is unsupported')
        if tag.startswith('TER'):
            if residues:
                residues[-1]['ter_after'] = True
            current_key = None
            seg_id += 1
            continue
        if tag in ('SSBOND', 'LINK  '):
            header_lines.append(line)
            continue
        if tag == 'CONECT':
            body = line.rstrip('\r\n')[6:]
            vals = [int(body[k:k + 5]) for k in range(0, len(body), 5) if body[k:k + 5].strip()]
            if len(vals) >= 2:
                conects.append((vals[0], vals[1:]))
            continue
        if tag not in ('ATOM  ', 'HETATM'):
            continue
        body = line.rstrip('\r\n')
        _check(len(body) >= 78, f'line {lineno}: truncated record or blank element column')
        _check(body[16] == ' ', f'line {lineno}: alternate locations are unsupported')
        elem = body[76:78].strip().upper()
        _check(bool(elem), f'line {lineno}: blank element column')
        serial = int(body[6:11])
        _check(serial not in serial_to_key, f'duplicate serial {serial}')
        pos = pi.xyz(body)
        _check(all(math.isfinite(v) for v in pos), f'line {lineno}: nonfinite coordinates')
        chain = body[21]
        resseq = int(body[22:26])
        icode = body[26]
        resname = body[17:20].strip()
        rec_kind = tag.strip()
        key = (chain, resseq, icode, resname, rec_kind)
        if key != current_key:
            _check(key not in res_by_key, f'discontinuous residue records: {key}')
            entry = dict(key=key, site=(chain, resseq, icode), chain=chain, resseq=resseq,
                         icode=icode, resname=resname, record=rec_kind, atoms=[],
                         by_name={}, ter_after=False, seg_id=seg_id)
            residues.append(entry)
            res_by_key[key] = entry
            site_to_keys[(chain, resseq, icode)].append(key)
            current_key = key
        atom = dict(serial=serial, name=body[12:16].strip(), element=elem, xyz=pos,
                    occ=float(body[54:60]), line=line)
        entry = res_by_key[key]
        entry['atoms'].append(atom)
        entry['by_name'][atom['name']] = atom
        serial_to_key[serial] = key
    _check(bool(residues), 'empty receptor input')
    return residues, res_by_key, site_to_keys, serial_to_key, conects, header_lines


def _build_covalent_graph(residues, res_by_key, site_to_keys, serial_to_key, conects, extra_lines, *, follow_metal_links=False):
    adj = defaultdict(set)
    # 1. Explicit CONECT edges (always covalent)
    for src, dsts in conects:
        if src not in serial_to_key:
            continue
        k1 = serial_to_key[src]
        for dst in dsts:
            if dst in serial_to_key:
                k2 = serial_to_key[dst]
                if k1 != k2:
                    adj[k1].add(k2)
                    adj[k2].add(k1)
    # 2. SSBOND (always covalent) and LINK edges from source and optional header
    for line in extra_lines:
        if line.startswith('SSBOND') and len(line) >= 36:
            s1 = (line[15], int(line[17:21]), line[21])
            s2 = (line[29], int(line[31:35]), line[35])
            for k1 in site_to_keys.get(s1, ()):
                for k2 in site_to_keys.get(s2, ()):
                    if k1 != k2:
                        adj[k1].add(k2)
                        adj[k2].add(k1)
        elif line.startswith('LINK  ') and len(line) >= 57:
            sym1 = line[59:65].strip() if len(line) >= 65 else ''
            sym2 = line[66:72].strip() if len(line) >= 72 else ''
            if sym1 != sym2:
                continue  # Ignore crystal symmetry-mate links
            a1_name, a2_name = line[12:16].strip(), line[42:46].strip()
            s1 = (line[21], int(line[22:26]), line[26])
            s2 = (line[51], int(line[52:56]), line[56])
            for k1 in site_to_keys.get(s1, ()):
                for k2 in site_to_keys.get(s2, ()):
                    if k1 == k2:
                        continue
                    if not follow_metal_links:
                        a1 = res_by_key[k1]['by_name'].get(a1_name)
                        a2 = res_by_key[k2]['by_name'].get(a2_name)
                        if (a1 and a1['element'] in METAL_ELEMENTS) or (a2 and a2['element'] in METAL_ELEMENTS):
                            continue
                    adj[k1].add(k2)
                    adj[k2].add(k1)
    return adj


def _polymer_runs(residues):
    """Split standard ATOM polymer residues into maximal covalently bonded runs."""
    runs = []
    cur = []
    for idx, res in enumerate(residues):
        is_poly = res['record'] == 'ATOM' and res['resname'] in STANDARD_AA
        if not is_poly:
            if cur:
                runs.append(cur)
                cur = []
            continue
        if cur:
            prev = residues[cur[-1]]
            same_seg = (prev['chain'] == res['chain'] and prev['seg_id'] == res['seg_id']
                        and not prev['ter_after'])
            c_prev = prev['by_name'].get('C')
            n_curr = res['by_name'].get('N')
            bonded = (same_seg and c_prev is not None and n_curr is not None
                      and PEPTIDE_MIN_A < math.dist(c_prev['xyz'], n_curr['xyz']) < PEPTIDE_MAX_A)
            if not bonded:
                runs.append(cur)
                cur = []
        cur.append(idx)
        if res['ter_after']:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def _ace_valid(dropped_res, kept_res):
    by = dropped_res['by_name']
    if not ({'CA', 'C', 'O'} <= by.keys()) or 'N' not in kept_res['by_name']:
        return False
    d_cac = math.dist(by['CA']['xyz'], by['C']['xyz'])
    d_co = math.dist(by['C']['xyz'], by['O']['xyz'])
    d_cn = math.dist(by['C']['xyz'], kept_res['by_name']['N']['xyz'])
    return 1.38 < d_cac < 1.68 and 1.10 < d_co < 1.38 and 1.15 < d_cn < 1.55


def _nme_valid(kept_res, dropped_res):
    by = dropped_res['by_name']
    if not ({'N', 'CA'} <= by.keys()) or 'C' not in kept_res['by_name']:
        return False
    d_nca = math.dist(by['N']['xyz'], by['CA']['xyz'])
    d_cn = math.dist(kept_res['by_name']['C']['xyz'], by['N']['xyz'])
    return 1.32 < d_nca < 1.62 and 1.15 < d_cn < 1.55


def _cap_line(atom, cap_resname, cap_atom_name):
    raw = atom['line'].rstrip('\r\n').ljust(80)
    aname = f' {cap_atom_name:<3}' if len(cap_atom_name) < 4 else cap_atom_name[:4]
    # Preserve exact observed serial, chain, resseq, icode, xyz, occ, bfac, element; clear formal charge.
    return f'ATOM  {raw[6:12]}{aname} {cap_resname:<3} {raw[21:78]}  \n'


def _format_site(res):
    return f'{res["resname"]}:{res["chain"]}:{res["resseq"]}{res["icode"].strip()}'


def crop(source, box, *, margin=DEFAULT_MARGIN_A, header_bytes=None, follow_links=True,
         follow_metal_links=False, extend_missing_cap=True):
    """Crop receptor PDB bytes to box + margin with whole-residue + covalent closure and exact ACE/NME caps."""
    box = load_box(box)
    margin = float(margin)
    _check(math.isfinite(margin) and margin >= MIN_MARGIN_A,
           f'margin must be >= {MIN_MARGIN_A} A (full Vina cutoff); got {margin}')
    residues, res_by_key, site_to_keys, serial_to_key, conects, src_links = _parse_source(source)
    extra_links = list(src_links)
    if header_bytes is not None:
        _check(isinstance(header_bytes, (bytes, bytearray)), 'header_bytes must be bytes')
        for l in bytes(header_bytes).decode('ascii').splitlines():
            if l.startswith(('SSBOND', 'LINK  ')):
                extra_links.append(l)

    bmin = [box['center'][i] - 0.5 * box['size'][i] for i in range(3)]
    bmax = [box['center'][i] + 0.5 * box['size'][i] for i in range(3)]

    res_dist = {}
    for res in residues:
        heavy = [a for a in res['atoms'] if a['element'] not in ('H', 'D')]
        if not heavy:
            res_dist[res['key']] = math.inf
        else:
            res_dist[res['key']] = min(_aabb_dist(a['xyz'], bmin, bmax) for a in heavy)

    initial_kept = {res['key'] for res in residues if res_dist[res['key']] <= margin}
    _check(bool(initial_kept), 'no receptor heavy atoms found within box + margin')

    cov_adj = _build_covalent_graph(
        residues, res_by_key, site_to_keys, serial_to_key, conects,
        extra_links if follow_links else [l for l in extra_links if l.startswith('SSBOND')],
        follow_metal_links=follow_metal_links,
    )

    def close_covalent(keys):
        closed = set(keys)
        stack = list(keys)
        while stack:
            u = stack.pop()
            for v in cov_adj.get(u, ()):
                if v not in closed:
                    closed.add(v)
                    stack.append(v)
        return closed

    kept = close_covalent(initial_kept)
    covalent_pulled = sorted(kept - initial_kept)
    runs = _polymer_runs(residues)

    # Bridge short dropped polymer gaps (<= 2 residues) and extend if a cap residue lacks backbone anchors.
    bridged_gaps = []
    extended_for_caps = []
    changed = True
    while changed:
        changed = False
        for run in runs:
            kept_positions = [pos for pos, idx in enumerate(run) if residues[idx]['key'] in kept]
            if not kept_positions:
                continue
            # Bridge any 1- or 2-residue dropped gap between kept segments on the same run.
            for p_left, p_right in zip(kept_positions, kept_positions[1:]):
                gap = p_right - p_left - 1
                if 0 < gap <= 2:
                    for pos in range(p_left + 1, p_right):
                        k = residues[run[pos]]['key']
                        if k not in kept:
                            kept.add(k)
                            bridged_gaps.append(_format_site(residues[run[pos]]))
                            changed = True
            # Check cap anchors at every artificial cut on this run.
            segments = []
            seg_start = None
            for pos, idx in enumerate(run):
                if residues[idx]['key'] in kept:
                    if seg_start is None:
                        seg_start = pos
                elif seg_start is not None:
                    segments.append((seg_start, pos - 1))
                    seg_start = None
            if seg_start is not None:
                segments.append((seg_start, len(run) - 1))
            for s_pos, e_pos in segments:
                if s_pos > 0:
                    prev_res = residues[run[s_pos - 1]]
                    first_res = residues[run[s_pos]]
                    if not _ace_valid(prev_res, first_res):
                        _check(extend_missing_cap, f'cannot build ACE cap at {_format_site(prev_res)}')
                        kept.add(prev_res['key'])
                        extended_for_caps.append(_format_site(prev_res))
                        changed = True
                if e_pos < len(run) - 1:
                    last_res = residues[run[e_pos]]
                    next_res = residues[run[e_pos + 1]]
                    if not _nme_valid(last_res, next_res):
                        _check(extend_missing_cap, f'cannot build NME cap at {_format_site(next_res)}')
                        kept.add(next_res['key'])
                        extended_for_caps.append(_format_site(next_res))
                        changed = True
        if changed:
            before_close = set(kept)
            kept = close_covalent(kept)
            for k in sorted(kept - before_close):
                covalent_pulled.append(k)

    # Emit capped polymer runs + kept HETATMs/non-run residues in original file order.
    run_member = {idx for run in runs for idx in run}
    run_starts = {run[0]: run for run in runs}
    out_lines = []
    emitted_serials = set()
    boundary_caps = []
    cap_heavy_atoms = 0

    idx = 0
    while idx < len(residues):
        if idx in run_starts:
            run = run_starts[idx]
            segments = []
            seg_start = None
            for pos, r_idx in enumerate(run):
                if residues[r_idx]['key'] in kept:
                    if seg_start is None:
                        seg_start = pos
                elif seg_start is not None:
                    segments.append((seg_start, pos - 1))
                    seg_start = None
            if seg_start is not None:
                segments.append((seg_start, len(run) - 1))

            for s_pos, e_pos in segments:
                if s_pos > 0:
                    cap_src = residues[run[s_pos - 1]]
                    adj_res = residues[run[s_pos]]
                    _check(_ace_valid(cap_src, adj_res), f'invalid ACE cap at {_format_site(cap_src)}')
                    cap_serials = {}
                    cap_xyz = {}
                    for orig_nm, cap_nm in (('CA', 'CH3'), ('C', 'C'), ('O', 'O')):
                        a = cap_src['by_name'][orig_nm]
                        _check(a['serial'] not in emitted_serials, f'cap serial collision {a["serial"]}')
                        out_lines.append(_cap_line(a, 'ACE', cap_nm))
                        emitted_serials.add(a['serial'])
                        cap_serials[cap_nm] = a['serial']
                        cap_xyz[cap_nm] = [round(v, 3) for v in a['xyz']]
                        cap_heavy_atoms += 1
                    boundary_caps.append(dict(
                        cap_type='ACE',
                        chain=cap_src['chain'],
                        resseq=cap_src['resseq'],
                        icode=cap_src['icode'].strip(),
                        source_resname=cap_src['resname'],
                        adjacent_kept=_format_site(adj_res),
                        serials=cap_serials,
                        xyz=cap_xyz,
                        peptide_CN_A=round(math.dist(cap_src['by_name']['C']['xyz'], adj_res['by_name']['N']['xyz']), 4),
                    ))
                for pos in range(s_pos, e_pos + 1):
                    res = residues[run[pos]]
                    for a in res['atoms']:
                        out_lines.append(a['line'])
                        emitted_serials.add(a['serial'])
                if e_pos < len(run) - 1:
                    cap_src = residues[run[e_pos + 1]]
                    adj_res = residues[run[e_pos]]
                    _check(_nme_valid(adj_res, cap_src), f'invalid NME cap at {_format_site(cap_src)}')
                    cap_serials = {}
                    cap_xyz = {}
                    for orig_nm, cap_nm in (('N', 'N'), ('CA', 'CH3')):
                        a = cap_src['by_name'][orig_nm]
                        _check(a['serial'] not in emitted_serials, f'cap serial collision {a["serial"]}')
                        out_lines.append(_cap_line(a, 'NME', cap_nm))
                        emitted_serials.add(a['serial'])
                        cap_serials[cap_nm] = a['serial']
                        cap_xyz[cap_nm] = [round(v, 3) for v in a['xyz']]
                        cap_heavy_atoms += 1
                    boundary_caps.append(dict(
                        cap_type='NME',
                        chain=cap_src['chain'],
                        resseq=cap_src['resseq'],
                        icode=cap_src['icode'].strip(),
                        source_resname=cap_src['resname'],
                        adjacent_kept=_format_site(adj_res),
                        serials=cap_serials,
                        xyz=cap_xyz,
                        peptide_CN_A=round(math.dist(adj_res['by_name']['C']['xyz'], cap_src['by_name']['N']['xyz']), 4),
                    ))
                out_lines.append('TER\n')
            idx = run[-1] + 1
        elif idx not in run_member:
            res = residues[idx]
            if res['key'] in kept:
                for a in res['atoms']:
                    out_lines.append(a['line'])
                    emitted_serials.add(a['serial'])
                if res['ter_after']:
                    out_lines.append('TER\n')
            idx += 1
        else:
            idx += 1

    # Emit CONECT records whose endpoints are both retained.
    for src, dsts in conects:
        if src in emitted_serials:
            kept_dsts = [d for d in dsts if d in emitted_serials]
            if kept_dsts:
                out_lines.append(f'CONECT{src:5d}' + ''.join(f'{d:5d}' for d in kept_dsts) + '\n')

    cropped_bytes = ''.join(out_lines).encode('ascii')
    source_heavy = sum(1 for r in residues for a in r['atoms'] if a['element'] not in ('H', 'D'))
    kept_heavy = sum(1 for r in residues if r['key'] in kept for a in r['atoms'] if a['element'] not in ('H', 'D'))
    kept_chains = {r['chain'] for r in residues if r['key'] in kept}
    all_chains = {r['chain'] for r in residues}
    dropped_chains = sorted(all_chains - kept_chains)
    kept_list = [_format_site(r) for r in residues if r['key'] in kept]
    dropped_list = [_format_site(r) for r in residues if r['key'] not in kept]

    policy_core = dict(
        rule=RULE,
        scope=SCOPE,
        source_sha256=hashlib.sha256(source).hexdigest(),
        cropped_sha256=hashlib.sha256(cropped_bytes).hexdigest(),
        box=box,
        margin_A=margin,
        follow_links=bool(follow_links),
    )
    policy_sha = hashlib.sha256(json.dumps(policy_core, sort_keys=True).encode('ascii')).hexdigest()

    record = dict(
        **policy_core,
        policy_sha256=policy_sha,
        source_residues=len(residues),
        kept_residue_count=len(kept_list),
        dropped_residue_count=len(dropped_list),
        kept_residues=kept_list,
        dropped_residues=dropped_list,
        kept_chains=sorted(kept_chains),
        dropped_chains=dropped_chains,
        covalent_pulled_residues=[_format_site(res_by_key[k]) for k in sorted(set(covalent_pulled))],
        bridged_short_gaps=sorted(set(bridged_gaps)),
        extended_for_caps=sorted(set(extended_for_caps)),
        boundary_caps=boundary_caps,
        source_heavy_atoms=source_heavy,
        kept_heavy_atoms=kept_heavy,
        cap_heavy_atoms=cap_heavy_atoms,
        dropped_heavy_atoms=source_heavy - kept_heavy,
        limitations=(
            'Pocket-cropped receptor representation (scope: pocket-cropped-v1); NOT a full-receptor '
            'preparation and must be reported separately from full-receptor counts. Exact for Vina '
            'interactions of ligand poses inside the declared box (margin >= 8.0 A covers full cutoff).'
        ),
    )
    return cropped_bytes, record


def remark_line(record):
    c = record['box']['center']
    s = record['box']['size']
    return (f"REMARK FerrumDock pocket-crop {record['policy_sha256']} "
            f"margin={record['margin_A']:.2f} "
            f"center={c[0]:.3f},{c[1]:.3f},{c[2]:.3f} "
            f"size={s[0]:.3f},{s[1]:.3f},{s[2]:.3f}")


def annotate_pdbqt(pdbqt_text, record):
    """Prepend the pocket-crop provenance REMARK line to PDBQT text."""
    return remark_line(record) + '\n' + pdbqt_text


def options_token(record):
    """Return the fdmol preparation_options token for this pocket-crop record."""
    return f"pocket-crop={record['policy_sha256']}"


def validate(raw_source, cropped_pdb, pdbqt_text, serial_map, bonds, metadata, parents, record,
             *, allowed_excluded_sites=frozenset()):
    """Independently verify pocket-crop provenance, coordinate preservation, caps, and box+margin coverage."""
    _check(hashlib.sha256(raw_source).hexdigest() == record['source_sha256'], 'raw source SHA-256 mismatch')
    _check(remark_line(record) in pdbqt_text.splitlines(), 'missing pocket-crop REMARK in PDBQT')

    raw_res, _, _, raw_ser_to_key, _, _ = _parse_source(raw_source)
    raw_atoms_by_serial = {a['serial']: (r, a) for r in raw_res for a in r['atoms']}
    out = {int(l[6:11]): l for l in pi.pdbqt_atoms(pdbqt_text)}

    # 1. Verify zero residues within box + margin were silently dropped (except explicitly disclosed sites).
    box = record['box']
    margin = float(record['margin_A'])
    _check(margin >= MIN_MARGIN_A, f'margin {margin} < {MIN_MARGIN_A}')
    bmin = [box['center'][i] - 0.5 * box['size'][i] for i in range(3)]
    bmax = [box['center'][i] + 0.5 * box['size'][i] for i in range(3)]
    kept_set = set(record['kept_residues'])
    for r in raw_res:
        site_label = _format_site(r)
        if site_label in allowed_excluded_sites:
            continue
        heavy = [a for a in r['atoms'] if a['element'] not in ('H', 'D')]
        if heavy and min(_aabb_dist(a['xyz'], bmin, bmax) for a in heavy) <= margin:
            _check(site_label in kept_set, f'residue within box + margin silently dropped: {site_label}')

    # 2. Verify every kept heavy atom and every cap heavy atom matches raw_source coordinates exactly.
    cap_serials_all = {s for cap in record['boundary_caps'] for s in cap['serials'].values()}
    for old_s, new_s in serial_map.items():
        if old_s not in raw_atoms_by_serial:
            continue  # Downstream modeled/repaired atoms handled by target validators
        _, raw_atom = raw_atoms_by_serial[old_s]
        exp_xyz = pi.xyz(out[new_s])
        _check(exp_xyz == tuple(round(v, 3) for v in raw_atom['xyz']),
               f'exported heavy atom serial {old_s} drifted from raw source')

    # 3. Verify every ACE/NME cap: exact coordinates, neutral charge, peptide bond, no fake zwitterion!
    for cap in record['boundary_caps']:
        c_type = cap['cap_type']
        adj_resname, adj_ch, adj_num_ic = cap['adjacent_kept'].split(':')
        adj_num = int(adj_num_ic.rstrip('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'))
        adj_ic = adj_num_ic[len(str(adj_num)):] or ' '
        adj_tag = f'{adj_resname:<3} {adj_ch}{adj_num:4d}{adj_ic}'
        adj_atoms = {out[s][12:16].strip(): s for s in out
                     if out[s][17:27] == adj_tag and out[s][77:].strip() not in ('H', 'HD')}
        for nm, old_s in cap['serials'].items():
            _check(old_s in serial_map, f'{c_type} cap atom {nm} serial {old_s} missing from export')
            exp_s = serial_map[old_s]
            _check(pi.xyz(out[exp_s]) == tuple(cap['xyz'][nm]), f'{c_type} cap {nm} coordinate mismatch')
            _check(metadata[exp_s] == (0, 0), f'{c_type} cap {nm} non-neutral formal charge {metadata[exp_s]}')
        if c_type == 'ACE':
            ace_c = serial_map[cap['serials']['C']]
            adj_n = adj_atoms['N']
            _check(bonds.get(tuple(sorted((ace_c, adj_n)))) == ('single', False),
                   f'missing ACE C - {cap["adjacent_kept"]} N peptide bond')
            _check(metadata[adj_n] == (0, 0), f'artificial N-term charge on {cap["adjacent_kept"]} N')
            expected_nh = 0 if adj_resname == 'PRO' else 1
            actual_nh = sum(1 for p in parents.values() if p == adj_n)
            _check(actual_nh == expected_nh, f'{cap["adjacent_kept"]} N polar H count {actual_nh} != {expected_nh}')
        elif c_type == 'NME':
            nme_n = serial_map[cap['serials']['N']]
            adj_c = adj_atoms['C']
            _check(bonds.get(tuple(sorted((adj_c, nme_n)))) == ('single', False),
                   f'missing {cap["adjacent_kept"]} C - NME N peptide bond')
            _check('OXT' not in adj_atoms, f'unexpected OXT on NME-capped {cap["adjacent_kept"]}')
            _check(sum(1 for p in parents.values() if p == nme_n) == 1, f'NME N at {cap["adjacent_kept"]} missing amide H')
    _check(len(cap_serials_all) == record['cap_heavy_atoms'], 'cap heavy-atom accounting mismatch')
