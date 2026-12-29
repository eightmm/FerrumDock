"""CH42: refine the direct-ranked nine in their own systems, then recluster the full pool."""
import json
import subprocess
import numpy as np
from cooperative_ensemble import require, select, sha


def decode(line,record,indices):
    fields = line.split()
    initial,calls,status,final = float(fields[0]),int(fields[1]),fields[2],float(fields[3])
    original = np.asarray(record['atom_coords_angstrom'])
    xyz = np.asarray(fields[4:],dtype=float).reshape(2,*original.shape)
    require(2<=calls<=33 and status in ('kept','failed','improved') and np.isfinite(xyz).all()
            and np.isfinite([initial,final]).all() and initial==record['direct_objective']
            and np.linalg.norm(xyz[0]-original,axis=1).max()<=1e-9,'input replay or work drift')
    if status=='improved':
        require(final<initial,'non-improving replacement')
        return final,xyz[1][indices],calls,status
    require(final==initial and np.array_equal(xyz[0],xyz[1]),'fallback drift')
    return initial,original[indices],calls,status


def refine(binary,out,t,seed,parts,fixtures,perms):
    pool = [x for _,candidates in parts for x in candidates]
    chosen = select(pool,perms)
    replacements = {}
    work = dict(refine_calls=0,improved=0,kept=0,solve_failed=0)
    for j,((run,_),(folder,indices)) in enumerate(zip(parts,fixtures,strict=True)):
        ids = [x[2] for x in chosen if x[1]==j]
        if not ids:
            continue
        records = {r['candidate_id']:r for r in run['hard_pool'] if r['geometry_valid']}
        lines = []
        for cid in ids:
            pose = records[cid]['pose']
            lines.append(' '.join(map(str,pose['translation_angstrom']+pose['quaternion_wxyz']+pose['torsions_rad'])))
        text = '\n'.join(lines)+'\n'
        path = out/f'{t}-{seed}-{j}.json'
        proc = subprocess.run([binary,folder],input=text,capture_output=True,text=True,timeout=120)
        path.write_text(json.dumps(dict(ids=ids,stdin=text,stdout=proc.stdout,stderr=proc.stderr,exit=proc.returncode)))
        require(proc.returncode==0,'refinement failed: '+str(path))
        for cid,line in zip(ids,proc.stdout.splitlines(),strict=True):
            energy,xyz,calls,status = decode(line,records[cid],indices)
            replacements[j,cid] = energy,j,cid,xyz
            work['refine_calls'] += calls
            work['solve_failed' if status=='failed' else status] += 1
    require(len(replacements)==len(chosen),'nonunique refinement identity')
    return [replacements.get((x[1],x[2]),x) for x in pool],work
