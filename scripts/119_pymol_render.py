"""PyMOL (OPEN-SOURCE build, no evaluation watermark) renders of the docked lead poses for Fig. 5 (run with the interpreter that provides PyMOL:
/root/hdac6_venv/bin/python scripts/119_pymol_render.py).  Ray-traced at 1920 x 1080."""
import sys, os
import pymol
from pymol import cmd
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); D = f"{P}/docking"; W = f"{D}/leads_poses"
pymol.finish_launching(["pymol", "-qck"])
JOBS = [("NM1", "top"), ("NM1", "zinc_bound"), ("NM2", "top"), ("NM1p", "top"), ("TubA", "top")]
for tag, which in JOBS:
    lig = f"{W}/{tag}_{which}.pdb"
    if not os.path.exists(lig): print("missing", lig); continue
    cmd.reinitialize()
    cmd.load(f"{D}/receptor/receptor_final.pdb", "rec"); cmd.load(lig, "lig")
    cmd.remove("solvent"); cmd.remove("hydrogens"); cmd.hide("everything"); cmd.bg_color("white")
    cmd.show("cartoon", "rec"); cmd.color("grey80", "rec"); cmd.set("cartoon_transparency", 0.6)
    cmd.select("pocket", "byres (rec within 4.5 of lig) and polymer")
    cmd.show("sticks", "pocket and sidechain"); cmd.color("palecyan", "pocket and elem C"); cmd.set("stick_radius", 0.11, "pocket")
    cmd.select("zn", "rec and elem Zn")
    if cmd.count_atoms("zn"): cmd.show("spheres", "zn"); cmd.set("sphere_scale", 0.42, "zn"); cmd.color("grey30", "zn")
    cmd.show("sticks", "lig"); cmd.set("stick_radius", 0.17, "lig"); cmd.color("orange", "lig and elem C"); cmd.util.cnc("lig")
    if cmd.count_atoms("zn"):
        cmd.distance("dzn", "lig and (elem N+O+S)", "zn", 4.0, mode=0); cmd.color("black", "dzn"); cmd.set("dash_width", 2.5); cmd.set("dash_gap", 0.3); cmd.hide("labels", "dzn")
    cmd.distance("dhb", "lig", "pocket and (elem N+O)", 3.4, mode=2); cmd.color("tv_blue", "dhb"); cmd.hide("labels", "dhb")
    OFF = {610: (0, 1.6, 0), 611: (0, -1.8, 0), 620: (-1.8, -0.6, 0), 680: (0, 1.6, 0),
           782: (0, 1.8, 0), 649: (0, 1.6, 0), 651: (0, 1.8, 0), 742: (0, -1.8, 0)}
    for rid, off in OFF.items():                                   # label the catalytic / channel residues, nudged apart so neighbours do not collide
        sel = f"pocket and resi {rid} and name CA"
        if cmd.count_atoms(sel):
            cmd.label(sel, '"%s%s" % (resn, resi)')
            cmd.set("label_position", off, sel)
    if cmd.count_atoms("zn"):
        cmd.label("zn", '"Zn"'); cmd.set("label_position", (0, 1.7, 0), "zn")
    cmd.set("label_size", 17); cmd.set("label_color", "black"); cmd.set("label_outline_color", "white")
    cmd.orient("lig"); cmd.turn("y", 12); cmd.zoom("lig or zn", 4.8)
    cmd.set("ray_opaque_background", 1); cmd.set("antialias", 2); cmd.set("ray_trace_mode", 0); cmd.set("specular", 0.2)
    png = f"{W}/{tag}_{which}.png"; cmd.ray(1920, 1440); cmd.png(png, dpi=1200)
    print("rendered", png, flush=True)
cmd.quit()
