"""Post-fix of PDB2PQR/PROPKA protonation for the Zn site (PROPKA/PDB2PQR ran without Zn).
 His651 : ND1 ligates Zn (2.1 A). PDB2PQR flipped the ring 180 deg and set HIP -> restore crystal ring coordinates,
          make it neutral HIE (H on NE2 only), rebuild ring H atoms in-plane.
 His610 : catalytic; PROPKA pKa 10.6 is a no-Zn artefact -> neutral; proton on the N with a heavy-atom H-bond acceptor
          (O/N of another residue) within 3.3 A; if both/none -> HIE.
 His611 : PROPKA pKa 0.76 -> neutral HIE (kept).
 Any other His whose ring was flipped vs the crystal is reported (flip = standard H-bond optimisation, not altered).
Then Zn (A901, +2) is added back and the final receptor written."""
import os
import gemmi, numpy as np, json
D = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/docking/receptor"
s = gemmi.read_structure(f"{D}/A_protein_H.pdb"); ch = s[0]["A"]
xtal = gemmi.read_structure(f"{D}/A_protein_noH.pdb")[0]["A"]; xres = {r.seqid.num: r for r in xtal}
heavy = [(r.seqid.num, a) for r in ch for a in r if a.element.name != "H"]
def acceptor_near(res, an):
    p = res[an][0].pos; return sum(1 for n, a in heavy if n != res.seqid.num and a.element.name in ("O", "N") and a.pos.dist(p) < 3.3)
log = {"flipped_His_vs_crystal": []}
for r in ch:
    if r.name.startswith("HI") and r.seqid.num in xres:
        d = r["ND1"][0].pos.dist(xres[r.seqid.num]["ND1"][0].pos)
        if d > 1.0: log["flipped_His_vs_crystal"].append(f"{r.name}{r.seqid.num} (ND1 moved {d:.1f} A)")
def rebuild_ring_H(r, keep_HE2, keep_HD1):
    ring = ["CG", "ND1", "CD2", "CE1", "NE2"]; cen = np.mean([[r[a][0].pos.x, r[a][0].pos.y, r[a][0].pos.z] for a in ring], axis=0)
    for i in range(len(r) - 1, -1, -1):
        if r[i].name in ("HD1", "HE2", "HD2", "HE1"): del r[i]
    tmpl = [a for a in r if a.name == "HB2"][0]
    for hn, parent, L in (("HD2", "CD2", 1.08), ("HE1", "CE1", 1.08)) + ((("HE2", "NE2", 1.01),) if keep_HE2 else ()) + ((("HD1", "ND1", 1.01),) if keep_HD1 else ()):
        p = r[parent][0].pos; v = np.array([p.x, p.y, p.z]) - cen; v = v / np.linalg.norm(v) * L; h = gemmi.Atom(); h.name = hn; h.element = gemmi.Element("H"); h.occ = 1.0
        h.pos = gemmi.Position(*(np.array([p.x, p.y, p.z]) + v)); r.add_atom(h)
for r in ch:
    if r.seqid.num == 651:
        for an in ("CG", "ND1", "CD2", "CE1", "NE2"): r[an][0].pos = xres[651][an][0].pos      # restore crystal ring orientation
        rebuild_ring_H(r, True, False); r.name = "HIE"; log["His651"] = "HIE (crystal ring orientation restored)"
    elif r.seqid.num == 610:
        nd, ne = acceptor_near(r, "ND1"), acceptor_near(r, "NE2"); dnor_on_ND1 = nd > ne
        rebuild_ring_H(r, not dnor_on_ND1, dnor_on_ND1); r.name = "HID" if dnor_on_ND1 else "HIE"; log["His610"] = f"{r.name} (acceptors near ND1/NE2 = {nd}/{ne})"
log["His611"] = "HIE (kept; PROPKA pKa 0.76)"
zn = gemmi.read_structure(f"{D}/A_zn.pdb")[0]["A"][0]; zr = zn.clone(); zr.seqid = gemmi.SeqId(901, ' '); ch.add_residue(zr)
s.write_pdb(f"{D}/receptor_final.pdb"); zpos = zn[0].pos; coord = {}
for r in ch:
    for a in r:
        if r.name != "ZN" and a.element.name != "H" and a.pos.dist(zpos) < 2.6: coord[f"{r.name}{r.seqid.num}:{a.name}"] = round(a.pos.dist(zpos), 2)
log["Zn_coordination_in_receptor"] = coord
nH = {r.seqid.num: [a.name for a in r if a.element.name == "H" and a.name in ("HD1", "HE2")] for r in ch if r.seqid.num in (610, 611, 651)}; log["ring_NH_hydrogens"] = nH
json.dump(log, open(f"{D}/protonation_notes.json", "w"), indent=1); print(json.dumps(log, indent=1))
