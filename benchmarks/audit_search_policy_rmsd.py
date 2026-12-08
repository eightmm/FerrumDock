"""Independent coordinate/graph audit for the four declared prepared fixtures."""

import argparse, datetime, hashlib, json, math, platform, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
if not __debug__:
 raise RuntimeError('Run this audit without Python -O: assertions are required validation gates.')
parser=argparse.ArgumentParser(description='Independently audit saved benchmark coordinates and selection summaries.')
parser.add_argument('input',type=Path)
parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
parser.add_argument('--output',type=Path)
args=parser.parse_args()
root=args.repo
protocol = None
runs = {}
fixtures = {}
groups = defaultdict(list)
input_hash = hashlib.sha256()
last_row = None
with args.input.open('rb') as stream:
 for raw in stream:
  input_hash.update(raw)
  if not raw.strip():
   continue
  row = json.loads(raw)
  kind = row['record']
  if kind == 'protocol':
   assert protocol is None, 'duplicate protocol'
   protocol = row
  elif kind == 'fixture':
   fixtures[row['complex']] = row
  elif kind == 'run':
   assert row['run_id'] not in runs, ('duplicate run', row['run_id'])
   runs[row['run_id']] = row
  elif kind == 'candidate':
   groups[row['run_id'], row['selection']].append(row['candidate'])
  last_row = row
assert protocol is not None and len(runs) == protocol['expected_runs']
assert last_row and last_row['record'] == 'completion' and last_row['completed']
native_csa=protocol['schema']=='fd-search-policy-native-csa-v1'
if native_csa:
 assert protocol['arms']==['csa-native-cuda-v1'] and protocol['success_metric']=='direct-atom-order-rmsd'
selections={'native_bank_top_k':'native_output'} if native_csa else {'common':'common_output','native':'native_output'}
for rid, selection in groups:
 assert rid in runs and selection in selections, ('unknown candidate owner or selection', rid, selection)
fixture_data={}
fixture_certificates={}
for name,f in fixtures.items():
 d=root/'fixtures/pdb_complexes'/name
 for filename,want_hash in f['input_sha256'].items():
  assert hashlib.sha256((d/filename).read_bytes()).hexdigest()==want_hash,(name,filename,'input hash')
 sidecar=(d/'ligand.fdmol').read_text()
 assert 'formal_charge=' not in sidecar and 'isotope=' not in sidecar,(name,'audit requires these fixtures absent explicit formal charge/isotope labels')
 raw=[]
 for l in (d/'ligand.pdbqt').read_text().splitlines():
  if l.startswith(('ATOM  ','HETATM')): raw.append((int(l[6:11]),l[77:].strip(),[float(l[30:38]),float(l[38:46]),float(l[46:54])]))
 serial=[r[0] for r in raw]; ad={r[0]:r[1] for r in raw}; rawcoords=np.array([r[2] for r in raw]); serialindex={s:i for i,s in enumerate(serial)}
 heavy=[i for i,r in enumerate(raw) if r[1] not in ['H','HD','HS']]; hs=[serial[i] for i in heavy]; hi={s:i for i,s in enumerate(hs)}
 refraw=json.loads((d/'crystal_ligand_heavy.json').read_text()); refmap={r['serial']:r['coords'] for r in refraw}
 assert len(refmap)==len(refraw)==len(heavy) and set(refmap)==set(hs)
 ref=np.array([refmap[s] for s in hs])
 assert f['atom_serials']==serial and f['heavy_atom_indices']==heavy
 assert np.array_equal(ref,np.array(f['reference_heavy_coords_angstrom']))
 assert np.array_equal(rawcoords,np.array(f['prepared_atom_coords_angstrom']))
 assert np.array_equal(rawcoords[heavy],ref)
 full={s:[] for s in serial}; adj=[{} for s in hs]; aromatic=[False]*len(hs); hydrogens=[0]*len(hs); allbonds=[]
 for l in (d/'ligand.fdmol').read_text().splitlines():
  t=l.split()
  if not t or t[0]!='bond': continue
  a,b=int(t[1]),int(t[2]); ar='aromatic=true' in t; tag=2*{'single':1,'double':2,'triple':3,'aromatic':4}[t[3]]+int(ar)
  full[a].append(b); full[b].append(a); allbonds.append(tuple(sorted((serialindex[a],serialindex[b]))))
  if a in hi and b in hi:
   i,j=hi[a],hi[b]; adj[i][j]=tag; adj[j][i]=tag; aromatic[i]|=ar; aromatic[j]|=ar
  elif a in hi: hydrogens[hi[a]]+=1
  elif b in hi: hydrogens[hi[b]]+=1
 labels=[]
 for i,s in enumerate(hs):
  a=ad[s]; nb=[ad[t] for t in full[s]]; hetero=any(t not in ['C','A','H','HD'] for t in nb); hd='HD' in nb
  el={'A':'C','NA':'N','OA':'O','SA':'S'}.get(a,a)
  if a in ['C','A']: xs='CP' if hetero else 'CH'
  elif a in ['N','NA','O','OA']: xs={'N':('NP','ND'),'NA':('NA','NDA'),'O':('OP','OD'),'OA':('OA','ODA')}[a][int(hd)]
  else: xs=a
  labels.append((el,0,0,aromatic[i],hydrogens[i],xs))
 def encode(xs):
  output={}; return [output.setdefault(x,len(output)) for x in xs]
 colors=encode(labels)
 while True:
  new=encode([(colors[i],tuple(sorted((b,colors[j]) for j,b in adj[i].items()))) for i in range(len(hs))])
  if new==colors: break
  colors=new
 choices=[[j for j in range(len(hs)) if colors[j]==colors[i]] for i in range(len(hs))]
 permutations=[]; mapping={}; used=set()
 def visit():
  if len(mapping)==len(hs): permutations.append(tuple(mapping[i] for i in range(len(hs)))); return
  options=[]
  for i in range(len(hs)):
   if i in mapping: continue
   poss=[j for j in choices[i] if j not in used and all(adj[i].get(a)==adj[j].get(b) for a,b in mapping.items())]
   if not poss: return
   options.append((len(poss),-sum(k in mapping for k in adj[i]),i,poss))
  _,_,i,poss=min(options)
  for j in poss:
   mapping[i]=j; used.add(j); visit(); used.remove(j); del mapping[i]
 visit()
 assert f['retained_graph_automorphisms_exact']
 assert len(permutations)==f['graph_automorphism_count']
 assert set(permutations)==set(map(tuple,f['graph_automorphisms']))
 box=json.loads((d/'box.json').read_text()); center=np.array(box['center']); size=np.array(box['size'])
 assert np.array_equal(center,np.array(f['box_center_angstrom'])) and np.array_equal(size,np.array(f['box_size_angstrom']))
 # All candidates share topology, reference geometry and box limits.
 bonds = np.asarray(sorted(set(allbonds)), dtype=np.intp).reshape(-1, 2)
 reference_lengths = np.array([np.linalg.norm(rawcoords[i] - rawcoords[j]) for i, j in bonds])
 # A batched norm and a scalar dot can round differently at a strict cutoff.
 bond_roundoff = 8 * np.finfo(float).eps * np.maximum(reference_lengths, 1.0)
 nonbond_mask = np.triu(np.ones((len(serial), len(serial)), dtype=bool), k=1)
 nonbond_mask[bonds[:, 0], bonds[:, 1]] = False
 nonbond_i, nonbond_j = np.nonzero(nonbond_mask)
 perm_indices = np.asarray(permutations, dtype=np.intp)
 fixture_data[name] = (heavy, ref, perm_indices, ref[perm_indices], rawcoords.shape, bonds,
                       reference_lengths, bond_roundoff, nonbond_i, nonbond_j, center-size*.5, center+size*.5)
 fixture_certificates[name]={'atom_count':len(serial),'heavy_atom_count':len(heavy),'exact_retained_graph_automorphism_count':len(permutations),'input_hashes_verified':True,'raw_prepared_crystal_serial_mappings_verified':True}
 print('fixture',name,'atoms',len(serial),'heavy',len(heavy),'independent_exact_automorphisms',len(permutations))
max_direct=max_sym=max_geometry=0.0; checked=0; invalid=0; summary_checks=0; clustering_checks=0
def same(got,want,label):
 global summary_checks
 summary_checks+=1
 if isinstance(want,float):
  assert got is not None and abs(got-want)<=1e-10,(label,got,want)
 else: assert got==want,(label,got,want)
for rid,run in runs.items():
 (heavy, ref, perms, reference_permutations, coord_shape, bonds, reference_lengths, bond_roundoff,
  nonbond_i, nonbond_j, lower, upper) = fixture_data[run['complex']]
 if native_csa:
  assert run['strategy']=='csa-native-cuda-v1'
  assert run['success_metric']==run['bank_rmsd_metric']=='direct-atom-order-rmsd'
  if run['status']=='search_error':
   assert 'native_output' not in run and not groups.get((rid,'native_bank_top_k'))
   continue
  assert run['status'] in ('ok','no_native_candidate')
  bank={c['candidate_id']:c for c in run['native_bank']}
  assert len(bank)==len(run['native_bank'])
 for selection,summary_key in selections.items():
  cs=sorted(groups.pop((rid,selection), ()), key=lambda c: c['rank'])
  assert [c['rank'] for c in cs]==list(range(1,len(cs)+1))
  assert len(cs)<=protocol['top_k']
  assert len({c['candidate_id'] for c in cs})==len(cs)
  assert all(a['search_objective_kcal_mol']<=b['search_objective_kcal_mol'] for a,b in zip(cs,cs[1:]))
  direct=[]; sym=[]; valid=[]; coordinates=[]
  for c in cs:
   if native_csa:
    assert c['candidate_id'] in bank, (rid, 'selected candidate absent from final bank', c['candidate_id'])
    member = bank[c['candidate_id']]
    assert member['feasible'], (rid, 'selected infeasible bank member')
    for field in ('chain_id', 'proposal_index', 'pose', 'search_objective_kcal_mol'):
     assert member[field] == c[field], (rid, c['candidate_id'], field)
   fullcoords=np.array(c['atom_coords_angstrom']); x=fullcoords[heavy]
   assert fullcoords.shape==coord_shape and np.isfinite(fullcoords).all()
   d=float(np.sqrt(np.sum((x-ref)**2)/len(heavy)))
   s = float(np.sqrt(np.min(np.sum((x-reference_permutations)**2, axis=(1, 2))) / len(heavy)))
   max_direct=max(max_direct,abs(d-c['direct_rmsd_angstrom'])); max_sym=max(max_sym,abs(s-c['retained_graph_rmsd_angstrom']))
   assert abs(d-c['direct_rmsd_angstrom'])<=1e-10
   assert abs(s-c['retained_graph_rmsd_angstrom'])<=1e-10
   bond_vectors = fullcoords[bonds[:, 0]] - fullcoords[bonds[:, 1]]
   deviations = np.abs(np.linalg.norm(bond_vectors, axis=1) - reference_lengths)
   for bond in np.flatnonzero(np.abs(deviations - 1e-4) <= bond_roundoff):
    deviations[bond] = abs(np.linalg.norm(bond_vectors[bond]) - reference_lengths[bond])
   bd = float(np.max(deviations, initial=0.0))
   bv = float(np.max(np.linalg.norm(fullcoords - np.clip(fullcoords, lower, upper), axis=1)))
   differences = fullcoords[nonbond_i] - fullcoords[nonbond_j]
   distances = np.linalg.norm(differences, axis=1)
   for pair in np.flatnonzero(np.abs(distances - .5) <= 8 * np.finfo(float).eps):
    distances[pair] = np.linalg.norm(differences[pair])
   clashes = int(np.count_nonzero(distances < .5))
   pose=c['pose']; q=pose['quaternion_wxyz']; pose_finite=all(math.isfinite(v) for field in pose.values() for v in field)
   count=int(np.count_nonzero(deviations > 1e-4))+int(bv>1e-3)+clashes+int(abs(math.sqrt(sum(v*v for v in q))-1)>1e-12)
   ok=pose_finite and count==0
   assert ok==c['geometry_valid'] and count==c['geometry_violations'],(rid,selection,c['rank'],'geometry')
   assert abs(bd-c['max_bond_deviation_angstrom'])<=1e-10
   assert abs(bv-c['max_all_atom_box_violation_angstrom'])<=1e-10
   max_geometry=max(max_geometry,abs(bd-c['max_bond_deviation_angstrom']),abs(bv-c['max_all_atom_box_violation_angstrom']))
   direct.append(d); sym.append(s); valid.append(ok); coordinates.append(x); checked+=1; invalid+=int(not ok)
  for i,x in enumerate(coordinates):
   for y in coordinates[i+1:]:
    if native_csa:
     dist=float(np.sqrt(np.sum((x-y)**2)/len(heavy)))
    else:
     dist = float(np.sqrt(np.min(np.sum((x-y[perms])**2, axis=(1, 2))) / len(heavy)))
    assert dist>=protocol['cluster_cutoff_angstrom']-1e-10
    clustering_checks+=1
  summary=run[summary_key]
  success_rmsd=direct if native_csa else sym
  if native_csa:
   assert bool(cs) == bool(bank), (rid, 'bank and selected candidate emptiness disagree')
   assert (run['status'] == 'ok') == bool(cs), (rid, 'status disagrees with selected output')
  expected={
   'returned_count':len(cs),
   'top1_objective_kcal_mol':cs[0]['search_objective_kcal_mol'] if cs else None,
   'top1_reported_vina_score_kcal_mol':cs[0]['reported_vina_score_kcal_mol'] if cs else None,
   'top1_direct_rmsd_angstrom':direct[0] if cs else None,
   'top1_retained_graph_rmsd_angstrom':sym[0] if cs else None,
   'topk_best_direct_rmsd_angstrom':min(direct) if cs else None,
   'topk_best_retained_graph_rmsd_angstrom':min(sym) if cs else None,
   'top1_success_2a':bool(cs) and success_rmsd[0]<=2,
   'topk_success_2a':any(s<=2 for s in success_rmsd),
   'top1_geometry_valid':bool(cs) and valid[0],
   'top1_valid_success_2a':bool(cs) and valid[0] and success_rmsd[0]<=2,
   'topk_valid_success_2a':any(v and s<=2 for v,s in zip(valid,success_rmsd)),
   'geometry_valid_count':sum(valid)
  }
  assert set(expected)==set(summary)
  for key,want in expected.items():same(summary[key],want,(rid,selection,key))
  print('verified',rid,selection,'K',len(cs),'RMSD1',round(success_rmsd[0],9) if cs else None,'RMSD9',round(min(success_rmsd),9) if cs else None,'valid',sum(valid))
certificate={
 'schema':'fd-search-policy-rmsd-audit-v1',
 'status':'pass',
 'audited_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'input_path':str(args.input.resolve()),
 'input_sha256':input_hash.hexdigest(),
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'source_revision':protocol['source_revision'],
 'harness_source_sha256':protocol['harness_source_sha256'],
 'python_version':platform.python_version(),
 'numpy_version':np.__version__,
 'input_schema':protocol['schema'],'run_status_counts':dict(Counter(r['status'] for r in runs.values())),
 'runs':len(runs),'candidates':checked,'invalid_geometry':invalid,
 'summary_field_checks':summary_checks,'cluster_pair_checks':clustering_checks,
 'max_direct_rmsd_error_A':max_direct,'max_graph_rmsd_error_A':max_sym,
 'max_geometry_numeric_error_A':max_geometry,'comparison_tolerance_A':1e-10,
 'completion':True,'fixtures':fixture_certificates,
 'rmsd_scope':'Independent scalar/numpy receptor-frame RMSD against checked-in crystal atom serials, no centering or alignment; exact retained-heavy graph automorphisms independently enumerated from sidecar topology and PDBQT labels.',
 'selection_metrics':{'success_and_clustering':'direct' if native_csa else 'retained_graph','candidate_rmsd':['direct','retained_graph']},
 'summary_scope':'Top1 and TopK recomputed for each returned list. Objective order, candidate IDs, consecutive ranks and pairwise clustering checked.',
 'geometry_scope':'Finite coordinates/pose, unit quaternion, retained all-atom bond drift <=1e-4 A, nonbonded separation >=0.5 A and box violation <=1e-3 A independently checked.',
 'limitations':['Retained graph symmetry is not a complete stereochemical equivalence guarantee.',('Coordinates are checked for selected final-bank members. Pre-bank local outcomes are unavailable.' if native_csa else 'Full observer pool is not serialized: greedy selection against every discarded pool candidate is source-reviewed, not independently reconstructed from output.'),'Reported Vina energies are not recomputed; summary energy fields are checked against selected candidate fields.']
}
if args.output:
 with args.output.open('x') as out: json.dump(certificate,out,indent=2); out.write('\n')
print('AUDIT_PASS',json.dumps(certificate))
