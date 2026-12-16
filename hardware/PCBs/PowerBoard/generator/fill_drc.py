"""Reload the board with its project (net classes), fill pours, save, run DRC (KiCad 7 Python API)."""
import os, re, collections
import pcbnew
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out'))
PCB = os.path.join(OUT, 'spider_powerboard.kicad_pcb')
b = pcbnew.LoadBoard(PCB)
pcbnew.ZONE_FILLER(b).Fill(b.Zones())
b.Save(PCB)
rpt = os.path.join(OUT, 'drc.rpt')
pcbnew.WriteDRCReport(b, rpt, pcbnew.EDA_UNITS_MILLIMETRES, True)
txt = open(rpt).read()
kinds = collections.Counter(re.findall(r'^\[(\w+)\]', txt, re.M))
print(dict(kinds))
ignore = ('lib_footprint_issues', 'lib_footprint_mismatch')
blocks = re.split(r'\n(?=\[)', txt)
for blk in blocks:
    m = re.match(r'\[(\w+)\]', blk)
    if m and m.group(1) not in ignore:
        print(blk.strip()[:400]); print('--')
unconnected = int(re.search(r'Found (\d+) unconnected', txt).group(1))
bad = sum(n for k, n in kinds.items() if k not in ignore) + unconnected
if bad:
    raise SystemExit(f'DRC FAILED: {bad} violations or unconnected items')
