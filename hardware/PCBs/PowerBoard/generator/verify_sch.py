"""Compare schematic netlist (kicad-cli export) against routed PCB pad nets.

usage: python3 verify_sch.py [sch] [pcb]
Prints pad-level mismatches (name and connectivity) and exits non-zero if any.
"""
import re, subprocess, sys, os
import pcbnew

HERE = os.path.dirname(os.path.abspath(__file__))
sch = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'out', 'spider_powerboard.kicad_sch')
pcb = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'out', 'spider_powerboard.kicad_pcb')
net = '/tmp/verify_sch.net'
r = subprocess.run(['kicad-cli', 'sch', 'export', 'netlist', '-o', net, sch], capture_output=True, text=True)
if r.returncode:
    print(r.stdout, r.stderr); sys.exit(2)
txt = open(net).read()
S = {}
for blk in txt.split('(net (code')[1:]:
    name = re.search(r'\(name "([^"]*)"', blk).group(1).lstrip('/')
    for ref, pin in re.findall(r'\(node \(ref "([^"]+)"\) \(pin "([^"]+)"', blk):
        if ref.startswith('#'):
            continue
        S[(ref, pin)] = name

b = pcbnew.LoadBoard(pcb)
Pn = {}
for fp in b.GetFootprints():
    for pad in fp.Pads():
        num = pad.GetNumber()
        if num in ('', 'MP'):
            continue
        n = pad.GetNetname()
        Pn[(fp.GetReference(), num)] = n

bad = 0
for k in sorted(set(S) | set(Pn)):
    s = S.get(k, '<none>'); p = Pn.get(k, '<none>')
    if s.startswith('unconnected-') or s.startswith('Net-('):
        s_cmp = '' if s.startswith('unconnected-') else s
    else:
        s_cmp = s
    if s_cmp != (p or ''):
        if k[0].startswith('H') and p == '':
            continue
        bad += 1
        print('MISMATCH', k, 'sch=', s, 'pcb=', p)
# connectivity partition check (independent of names)
from collections import defaultdict
gs, gp = defaultdict(set), defaultdict(set)
for k, v in S.items():
    if not v.startswith('unconnected-'):
        gs[v].add(k)
for k, v in Pn.items():
    if v:
        gp[v].add(k)
ps = sorted(sorted(x) for x in gs.values() if len(x) > 0)
pp = sorted(sorted(x) for x in gp.values() if len(x) > 0)
print('nets sch', len(ps), 'pcb', len(pp), 'partition equal:', ps == pp)
# footprint fields: the schematic must name the footprint that is on the board
SF = dict(re.findall(r'\(comp \(ref "([^"]+)"\)\s*\(value "[^"]*"\)\s*\(footprint "([^"]*)"\)', txt))
fpbad = 0
for fp in b.GetFootprints():
    ref = fp.GetReference(); fid = f'{fp.GetFPID().GetLibNickname()}:{fp.GetFPID().GetLibItemName()}'
    if ref in SF and SF[ref] != fid:
        fpbad += 1; print('FOOTPRINT MISMATCH', ref, 'sch=', SF[ref], 'pcb=', fid)
print('footprint fields checked:', len(SF), 'mismatches:', fpbad)
bad += fpbad
print('pad mismatches:', bad - fpbad)
sys.exit(1 if bad or ps != pp else 0)
