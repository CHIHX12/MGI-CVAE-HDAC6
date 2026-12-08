"""split KRINA engine multi-model outputs of the TSA re-dock into one PDBQT per pose + per-pose RMSD to the crystal pose (venv: meeko 0.8)."""
import json, os, re, glob, sys
sys.argv = ["x"]; src = open(os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts/80_krina_redock.py").read().split("states = {")[0]; exec(src)
W = os.environ.get("KRINA_WORK", "/tmp/krina_hdac6"); info = {}
for out in sorted(glob.glob(f"{W}/redock_out/neutral_wm-0.6_s*")):
    run = os.path.basename(out); f = glob.glob(f"{out}/*.pdbqt")[0]; txt = open(f).read(); blocks = [b for b in re.split(r"(?=^MODEL)", txt, flags=re.M) if b.startswith("MODEL")]
    d = f"{W}/redock_poses/{run}"; os.makedirs(d, exist_ok=True); rms = []
    pm = PDBQTMolecule(txt, is_dlg=False, skip_typing=True); mol = RDKitMolCreate.from_pdbqt_mol(pm)[0]
    for k, b in enumerate(blocks):
        open(f"{d}/pose_{k+1:02d}.pdbqt", "w").write(b.replace("ENDMDL", "").rstrip() + "\n"); p = Chem.Mol(mol); p.RemoveAllConformers(); p.AddConformer(Chem.Conformer(mol.GetConformer(k)), assignId=True); rms.append(rmsd(p))
    info[run] = rms
json.dump(info, open(f"{W}/redock_poses/rmsd.json", "w")); print({k: [round(x, 2) for x in v] for k, v in info.items()})
