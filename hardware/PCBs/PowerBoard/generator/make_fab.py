"""Fab package for the PowerBoard: KiCad project, Gerbers + drill, BOM and mating-parts list,
hand-assembly BOM, schematic and assembly PDFs, renders, mechanical DXF."""
import csv, os, re, shutil, subprocess, sys, zipfile
from collections import OrderedDict
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pcbnew

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design as D
OUT = os.path.abspath(f'{HERE}/../out'); FAB = os.path.abspath(f'{HERE}/../fab')
BRD = f'{OUT}/spider_powerboard.kicad_pcb'
def run(*a):
    r = subprocess.run(a, capture_output=True, text=True)
    if r.returncode: print(r.stdout, r.stderr); raise SystemExit(f'failed: {a}')

shutil.rmtree(FAB, ignore_errors=True)
os.makedirs(f'{FAB}/kicad')
for ext in ('kicad_pcb', 'kicad_pro', 'kicad_dru', 'kicad_sch'):
    shutil.copy(f'{OUT}/spider_powerboard.{ext}', f'{FAB}/kicad/spider_powerboard.{ext}')
shutil.copytree(f'{OUT}/spider.pretty', f'{FAB}/kicad/spider.pretty'); shutil.copy(f'{OUT}/fp-lib-table', f'{FAB}/kicad/fp-lib-table')
run('kicad-cli', 'sch', 'export', 'pdf', '-o', f'{FAB}/spider_powerboard_schematic.pdf', f'{FAB}/kicad/spider_powerboard.kicad_sch')
shutil.copytree(HERE, f'{FAB}/generator', ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy(f'{HERE}/README_fab.md', f'{FAB}/README.md')

# ---------------------------------------------------------------- gerbers + drill
G = f'{FAB}/gerbers'; os.makedirs(G)
run('kicad-cli', 'pcb', 'export', 'gerbers', '--subtract-soldermask', '-l',
    'F.Cu,B.Cu,F.Mask,B.Mask,F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,Edge.Cuts', '-o', G + '/', BRD)
run('kicad-cli', 'pcb', 'export', 'drill', '--excellon-separate-th', '--generate-map', '--map-format', 'gerberx2', '-o', G + '/', BRD)
with zipfile.ZipFile(f'{FAB}/spider_powerboard_gerbers.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(G)):
        if 'drl_map' in f or f.endswith('.gbrjob'): continue      # JLCPCB's importer can mis-assign these
        z.write(f'{G}/{f}', f)

# ---------------------------------------------------------------- BOM (everything is hand-soldered)
b = pcbnew.LoadBoard(BRD)
rows = OrderedDict()
import json
FP = json.load(open(f'{OUT}/fpids.json'))
for p in D.P:
    if p['sym'] is None: continue
    fpn = FP[p['ref']].split(':')[-1]
    val = 'fuse holder' if p['fp'] == D.FUSEH else re.sub(r' [LR]?\d+$', '', p['value'])
    rows.setdefault((val, fpn, p['mpn'], p['lcsc']), []).append(p['ref'])
with open(f'{FAB}/BOM.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['Designators', 'Qty', 'Value', 'Footprint', 'Part', 'LCSC Part #'])
    for (val, fpn, mpn, lc), refs in rows.items():
        w.writerow([' '.join(refs), len(refs), val, fpn, mpn, lc])
with open(f'{FAB}/BOM_mating_parts.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['Item', 'Qty', 'Part', 'Where']); w.writerows(D.MATING)
print('BOM lines', len(rows))

# ---------------------------------------------------------------- assembly drawing + mechanical DXF
run('kicad-cli', 'pcb', 'export', 'svg', '--exclude-drawing-sheet', '--page-size-mode', '2', '-l', 'F.Fab,F.Silkscreen,Edge.Cuts', '-o', '/tmp/fab.svg', BRD)
run('rsvg-convert', '-f', 'pdf', '-b', 'white', '/tmp/fab.svg', '-o', f'{FAB}/assembly_top.pdf')
run('rsvg-convert', '-b', 'white', '-w', '2400', '/tmp/fab.svg', '-o', f'{FAB}/render_assembly.png')
run('kicad-cli', 'pcb', 'export', 'dxf', '--output-units', 'mm', '-l', 'Edge.Cuts,F.Fab', '-o', f'{FAB}/spider_powerboard_outline.dxf', BRD)

# ---------------------------------------------------------------- realistic board faces
S = 16.0; W, H = D.BOARD_W, D.BOARD_H; OX, OY = 60.0, 80.0
def layer_mask(name, blur=0.6):
    # full A4 page (board sits at 100..100+W, 100..100+H mm), rendered at S px/mm, then cropped to the board
    run('kicad-cli', 'pcb', 'export', 'svg', '--exclude-drawing-sheet', '--page-size-mode', '1', '--black-and-white',
        '--drill-shape-opt', '2', '-l', name, '-o', '/tmp/lyr.svg', BRD)
    run('rsvg-convert', '-b', 'white', '-w', str(int(297 * S)), '/tmp/lyr.svg', '-o', '/tmp/lyr.png')
    im = Image.open('/tmp/lyr.png').convert('L').crop((int(OX * S), int(OY * S), int(OX * S) + int(W * S), int(OY * S) + int(H * S)))
    if blur: im = im.filter(ImageFilter.GaussianBlur(blur))
    return 1 - np.asarray(im, dtype=np.float32) / 255.0
holes = Image.new('L', (int(W * S), int(H * S)), 0); dr = ImageDraw.Draw(holes)
def hole(x, y, d):
    x, y, r = (x - OX) * S, (y - OY) * S, d / 2 * S; dr.ellipse((x - r, y - r, x + r, y + r), fill=255)
for fp in b.GetFootprints():
    for p in fp.Pads():
        d = pcbnew.ToMM(p.GetDrillSize().x)
        if d > 0: hole(pcbnew.ToMM(p.GetPosition().x), pcbnew.ToMM(p.GetPosition().y), d)
for t in b.GetTracks():
    if t.GetClass() == 'PCB_VIA': hole(pcbnew.ToMM(t.GetPosition().x), pcbnew.ToMM(t.GetPosition().y), pcbnew.ToMM(t.GetDrillValue()))
HM = np.asarray(holes, dtype=np.float32) / 255
def face(side):
    cu, mk, sk = layer_mask(f'{side}.Cu'), layer_mask(f'{side}.Mask'), layer_mask(f'{side}.Silkscreen', 0.4)
    c = lambda t: np.array(t, dtype=np.float32)[None, None, :]
    img = (c((16, 72, 40)) * (1 - cu[..., None]) + c((38, 112, 58)) * cu[..., None]) * (1 - mk[..., None]) + \
          (c((196, 176, 118)) * (1 - cu[..., None]) + c((214, 178, 96)) * cu[..., None]) * mk[..., None]
    silk = sk * (1 - mk); img = img * (1 - silk[..., None]) + c((236, 238, 232)) * silk[..., None]
    img = img * (1 - HM[..., None]) + c((25, 22, 18)) * HM[..., None]
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    return im if side == 'F' else im.transpose(Image.FLIP_LEFT_RIGHT)
face('F').save(f'{FAB}/render_top.png'); face('B').save(f'{FAB}/render_bottom.png')
print('fab outputs written to', FAB)
