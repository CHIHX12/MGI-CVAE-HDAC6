"""Interaction patterns (KRINA six physical terms: H hydrogen bond, V van der Waals, I ionic, E electrostatics, P pi-stacking, M metal coordination) for every docked ligand.

For each ligand-isomer the engine returns <=9 poses.  Every pose is scored with KRINA's PoseScorer (residue x term matrix).  Per LIGAND (parent compound):
  * isomer choice  : the isomer whose best Vina/engine score (pose 1) is lowest
  * pose 'six'     : pose with the lowest six-term total (the physical pick)           -> pattern_six
  * pose 'vina'    : pose 1 in engine order (best docking score)                      -> pattern_vina
Stored sparsely in dock_patterns.jsonl: {id, iso, n_poses, six_total[], vina[], pick_six, pattern_six{res_term: value}, pattern_vina{...}}.
Resumable.  Run in the tf2-gpu9 env (needs torch+CUDA).   Usage: python 84_pattern_scoring.py"""
import sys, os, glob, json, re, time, numpy as np
KR = os.environ.get("KRINA_ROOT", "")  # set to your multi_dock_pose_selector checkout
sys.path[:0] = [f"{KR}/interaction_pattern", f"{KR}/docking/vina", f"{KR}/scripts", f"{KR}/krina"]
from scoring import PoseScorer
from consensus import vina_score
W = os.environ.get("KRINA_WORK", "/tmp/krina_hdac6"); D = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/docking"; OUTF = f"{W}/dock_patterns.jsonl"; pk = json.load(open(f"{D}/receptor/pocket.json"))
c = np.array(pk["center"]); half = np.array(pk["size"]) / 2; axes = [np.linspace(c[k] - half[k], c[k] + half[k], 5) for k in range(3)]; site = np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
sc = PoseScorer(f"{D}/receptor/receptor.pdbqt", prefer_gpu=True, verbose=False, site_coords=site)
done = set()
if os.path.exists(OUTF): done = {json.loads(l)["id"] for l in open(OUTF)}
files = sorted(glob.glob(f"{W}/docked/*.pdbqt")); by = {}
for f in files:
    m = re.match(r"(.+)_i(\d+)_out\.pdbqt$", os.path.basename(f))
    if m: by.setdefault(m.group(1), {})[int(m.group(2))] = f
todo = [k for k in sorted(by) if k not in done]; print(f"{len(by)} ligands docked, {len(done)} already scored, {len(todo)} to score", flush=True)
tmp = f"{W}/tmp_poses"; os.makedirs(tmp, exist_ok=True); t0 = time.time()
with open(OUTF, "a") as fo:
    for n, lid in enumerate(todo):
        best = None
        for k, f in by[lid].items():
            txt = open(f).read(); blocks = [b for b in re.split(r"(?=^MODEL)", txt, flags=re.M) if b.startswith("MODEL")]
            if not blocks: continue
            v1 = vina_score_txt = None
            m = re.search(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)", blocks[0]); v1 = float(m.group(1)) if m else 0.0
            if best is None or v1 < best[0]: best = (v1, k, blocks)
        if best is None: continue
        v1, k, blocks = best; six, vin, pats = [], [], []
        for j, b in enumerate(blocks):
            p = f"{tmp}/{lid}_{j}.pdbqt"; open(p, "w").write(b.replace("ENDMDL", "").rstrip() + "\n")
            try: tot, pr = sc.score(p, per_residue=True)
            except Exception as e: tot, pr = float("nan"), {}
            m = re.search(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)", b); vin.append(float(m.group(1)) if m else float("nan")); six.append(float(tot)); pats.append(pr); os.remove(p)
        s = np.array(six); pick = int(np.nanargmin(s)) if np.isfinite(s).any() else 0
        rnd = lambda d: {kk: round(float(vv), 4) for kk, vv in d.items() if abs(vv) > 1e-4}
        fo.write(json.dumps(dict(id=lid, iso=k, n_poses=len(blocks), six_total=[round(x, 3) for x in six], vina=vin, pick_six=pick, pattern_six=rnd(pats[pick]), pattern_vina=rnd(pats[0]))) + "\n")
        if n % 200 == 0: fo.flush(); print(f"{n}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
print("finished", time.time() - t0)
