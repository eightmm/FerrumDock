"""CPU start controls. Geometry and typed contact proxies, not docking energies."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from contacts25 import atoms, fingerprint, jaccard
from frozen24 import sha
from cooperative_panel import require


def novel_rank(fps):
    """Keep the best-energy representative; stable fallback on missing contacts."""
    if not fps or not fps[0]:
        return 1
    return min((i for i in range(1,len(fps)) if fps[i]),
               key=lambda i:jaccard(fps[0],fps[i]),default=1)


class Pocket:
    def __init__(self,folder,donor,receiver):
        self.rec = list(atoms(folder/'receptor.fdmol').values())
        self.tree = cKDTree([x[-1] for x in self.rec])
        def ordered(c):
            from pathlib import Path
            path = Path(c['path'])
            require(sha(path)==c['receipt']['fdmol_sha256'] and
                    sha(path.with_suffix('.pdbqt'))==c['receipt']['pdbqt_sha256'],'contact input drift')
            by_serial = atoms(path)
            require(len(c['serials'])==len(by_serial) and set(c['serials'])==set(by_serial),'heavy identity drift')
            return [by_serial[s] for s in c['serials']]
        self.donor,self.receiver = ordered(donor),ordered(receiver)
        self.probes = self.contacts = self.changed = 0

    def fp(self,xyz,ligand):
        self.contacts += 1
        # Incomplete formal-charge metadata: do not interpret ionic contacts.
        return {x for x in fingerprint(xyz,ligand,self.rec,self.tree)[0] if x[0]!='ionic'}

    def novel(self,bank):
        if len(bank)<2:
            return bank
        rank = novel_rank([self.fp(x[3],self.donor) for x in bank[:4]])
        self.changed += int(rank!=1)
        return [bank[0],bank[rank]]

    def assess(self,xyz,center,size):
        """Reward near-surface atoms, penalize severe overlaps and box excursions."""
        require(np.isfinite(xyz).all() and xyz.ndim==3 and xyz.shape[1]>0,'invalid probes')
        self.probes += len(xyz)
        d = self.tree.query(xyz)[0]
        outside = (np.abs(xyz-center)>size/2).any(axis=-1)
        return ((d>=2.5)&(d<=4.5)).sum(axis=1) - 4*(d<2.0).sum(axis=1) - 2*outside.sum(axis=1)

    def spread(self,candidates,indices,center,size,worst):
        scores = sum(self.assess(x[:,indices],center,size) for _,x in candidates)
        pick = max(range(len(scores)),key=lambda i:(scores[i],worst[i]))
        self.changed += int(pick!=int(worst.argmax()))
        return pick

    def mutate(self,frame,donor,indices,center,size,rng):
        """Select one of the unchanged fit and eight near-anchor rigid perturbations."""
        values, xyz = frame
        anchor = np.asarray(values[:3])
        q = Rotation.from_quat(np.roll(values[3:],-1))
        target = self.fp(donor,self.donor)
        if not target:
            return frame
        trials = [frame]
        for _ in range(8):
            delta = Rotation.from_rotvec(rng.normal(0,0.12,3))
            shift = anchor+rng.uniform(-0.75,0.75,3)
            if np.all(np.abs(shift-center)<=size/2):
                trials.append(([*shift,*np.roll((delta*q).as_quat(),1)],delta.apply(xyz-anchor)+shift))
        heavy = np.asarray([x[1][indices] for x in trials])
        scores = self.assess(heavy,center,size)
        fps = [self.fp(x,self.receiver) for x in heavy]
        pick = max(range(len(scores)),key=lambda i:(scores[i]+2*len(target&fps[i]),jaccard(target,fps[i])))
        self.changed += int(pick!=0)
        return trials[pick]
