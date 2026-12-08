"""Six-term (H,V,I,E,P,M) KRINA scoring of the re-docked TSA poses: does the physical selector put a near-crystal pose first?"""
import sys, os, glob, json, numpy as np
KR = os.environ.get("KRINA_ROOT", "")  # set to your multi_dock_pose_selector checkout
sys.path[:0] = [f"{KR}/interaction_pattern", f"{KR}/docking/vina", f"{KR}/scripts", f"{KR}/krina"]
from scoring import PoseScorer
from consensus import vina_score
W = os.environ.get("KRINA_WORK", "/tmp/krina_hdac6"); D = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/docking"; pk = json.load(open(f"{D}/receptor/pocket.json")); rm = json.load(open(f"{W}/redock_poses/rmsd.json"))
c = np.array(pk["center"]); half = np.array(pk["size"]) / 2; axes = [np.linspace(c[k] - half[k], c[k] + half[k], 5) for k in range(3)]; site = np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
sc = PoseScorer(f"{D}/receptor/receptor.pdbqt", prefer_gpu=True, verbose=False, site_coords=site)
for run in sorted(rm):
    poses = sorted(glob.glob(f"{W}/redock_poses/{run}/pose_*.pdbqt")); rows = []
    for p in poses:
        tot, pr = sc.score(p, per_residue=True); rows.append((float(tot), vina_score(p)))
    six = np.array([r[0] for r in rows]); vn = np.array([r[1] for r in rows], float); r_ = np.array(rm[run])
    print(f"{run:24s} | engine order top-1 RMSD {r_[0]:.2f} | six-term pick: pose {int(six.argmin())+1} RMSD {r_[six.argmin()]:.2f} | Vina-score pick: pose {int(np.nanargmin(vn))+1} RMSD {r_[np.nanargmin(vn)]:.2f} | best pose RMSD {r_.min():.2f} (rank by six-term {int((six < six[r_.argmin()]).sum())+1})")
tot, pr = sc.score(poses[int(six.argmin())], per_residue=True); print("\nexample per-residue pattern keys:", list(pr.items())[:3] if isinstance(pr, dict) else type(pr))
