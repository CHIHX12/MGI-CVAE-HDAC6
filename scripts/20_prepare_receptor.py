"""Strict receptor preparation from PDB 5EDU (human HDAC6 CD2 + trichostatin A, 2.79 A).
 chain A only, HDAC6 CD2 residues >= 479 (MBP fusion partner removed); all waters, K+ ions, glucose and TSA removed
 (no catalytic water is resolved within 5 A of Zn at this resolution); alt-locs -> highest occupancy;
 Zn (A901) kept and written separately; protein protonated at pH 7.4 with PROPKA via PDB2PQR (AMBER names, H-bond-network optimisation)."""
import os
import gemmi, subprocess, json, numpy as np
D = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/docking/receptor"
st = gemmi.read_structure(f"{D}/5EDU.pdb"); st.remove_alternative_conformations(); m = st[0]; ch = m["A"]
prot = gemmi.Structure(); prot.cell = st.cell; prot.spacegroup_hm = st.spacegroup_hm; mod = gemmi.Model("1"); nc = gemmi.Chain("A")
zn = None; tsa = None; n_wat = 0
for r in ch:
    if r.name == "ZN": zn = r.clone()
    elif r.name == "TSN": tsa = r.clone()
    elif r.is_water(): n_wat += 1
    elif r.het_flag == "A" and r.seqid.num >= 479: nc.add_residue(r)
mod.add_chain(nc); prot.add_model(mod); prot.write_pdb(f"{D}/A_protein_noH.pdb")
for name, res in (("A_zn", zn), ("A_TSA_crystal", tsa)):
    s = gemmi.Structure(); mm = gemmi.Model("1"); c = gemmi.Chain("A"); c.add_residue(res); mm.add_chain(c); s.add_model(mm); s.write_pdb(f"{D}/{name}.pdb")
nres = len(nc); print("protein residues kept:", nres, "first/last:", nc[0].seqid.num, nc[nres - 1].seqid.num, "| waters removed:", n_wat)
# PDB2PQR + PROPKA at pH 7.4
r = subprocess.run([os.environ.get("PDB2PQR_BIN", "pdb2pqr30"), "--ff=AMBER", "--ffout=AMBER", "--with-ph=7.4", "--titration-state-method=propka", "--keep-chain",
                    "--drop-water", "--pdb-output", f"{D}/A_protein_H.pdb", f"{D}/A_protein_noH.pdb", f"{D}/A_protein_H.pqr"], capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-1500:])
