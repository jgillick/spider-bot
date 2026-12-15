"""Fab package for the leg board: KiCad project, Gerbers + drill, JLCPCB BOM/CPL,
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
BRD = f'{OUT}/legboard.kicad_pcb'
def run(*a):
    r = subprocess.run(a, capture_output=True, text=True)
    if r.returncode: print(r.stdout, r.stderr); raise SystemExit(f'failed: {a}')

shutil.rmtree(FAB, ignore_errors=True)
os.makedirs(f'{FAB}/kicad')
for ext in ('kicad_pcb', 'kicad_pro', 'kicad_dru', 'kicad_sch'):
    shutil.copy(f'{OUT}/legboard.{ext}', f'{FAB}/kicad/legboard.{ext}')
run('kicad-cli', 'sch', 'export', 'pdf', '-o', f'{FAB}/legboard_schematic.pdf', f'{FAB}/kicad/legboard.kicad_sch')
shutil.copytree(HERE, f'{FAB}/generator', ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy(f'{HERE}/README_fab.md', f'{FAB}/README.md')

# ---------------------------------------------------------------- gerbers + drill
G = f'{FAB}/gerbers'; os.makedirs(G)
run('kicad-cli', 'pcb', 'export', 'gerbers', '--subtract-soldermask', '-l',
    'F.Cu,B.Cu,F.Mask,B.Mask,F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,Edge.Cuts', '-o', G + '/', BRD)
run('kicad-cli', 'pcb', 'export', 'drill', '--excellon-separate-th', '--generate-map', '--map-format', 'gerberx2', '-o', G + '/', BRD)
with zipfile.ZipFile(f'{FAB}/legboard_gerbers.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(G)): z.write(f'{G}/{f}', f)

# ---------------------------------------------------------------- BOM / CPL
b = pcbnew.LoadBoard(BRD)
parts = {p['ref']: p for p in D.P}
HAND = [r for r, p in parts.items() if p['hand']]
rows, cpl = OrderedDict(), []
key_ref = lambda f: (re.sub(r'\d', '', f.GetReference()), int(re.sub(r'\D', '', f.GetReference()) or 0))
for fp in sorted(b.GetFootprints(), key=key_ref):
    ref = fp.GetReference()
    if ref.startswith(('H', 'JP')) or ref in HAND: continue
    p = parts[ref]; fpname = str(fp.GetFPID().GetLibItemName())
    rows.setdefault((p['value'], fpname, p['mpn'], p['lcsc']), []).append(ref)
    pos = fp.GetPosition()
    cpl.append([ref, f'{pcbnew.ToMM(pos.x):.4f}mm', f'{-pcbnew.ToMM(pos.y):.4f}mm', 'Top', f'{fp.GetOrientationDegrees() % 360:.1f}'])
with open(f'{FAB}/BOM_JLCPCB.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['Comment', 'Designator', 'Footprint', 'LCSC Part #', 'MPN / description'])
    for (val, fpn, mpn, lc), refs in rows.items():
        w.writerow([val, ','.join(refs), fpn, lc, mpn])
with open(f'{FAB}/CPL_JLCPCB.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['Designator', 'Mid X', 'Mid Y', 'Layer', 'Rotation']); w.writerows(cpl)
with open(f'{FAB}/BOM_hand_assembly.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['Designator', 'Value', 'Qty per board', 'MPN', 'LCSC Part #', 'Note'])
    for ref in HAND:
        p = parts[ref]; w.writerow([ref, p['value'], 1, p['mpn'], p['lcsc'], p['note']])
print('BOM lines', len(rows), 'placements', len(cpl), 'hand', HAND)

# ---------------------------------------------------------------- assembly drawing + mechanical DXF
run('kicad-cli', 'pcb', 'export', 'svg', '--exclude-drawing-sheet', '--page-size-mode', '2', '-l', 'F.Fab,F.Silkscreen,Edge.Cuts', '-o', '/tmp/fab.svg', BRD)
run('rsvg-convert', '-f', 'pdf', '-b', 'white', '/tmp/fab.svg', '-o', f'{FAB}/assembly_top.pdf')
run('rsvg-convert', '-b', 'white', '-w', '1700', '/tmp/fab.svg', '-o', f'{FAB}/render_assembly.png')
run('kicad-cli', 'pcb', 'export', 'dxf', '--output-units', 'mm', '-l', 'Edge.Cuts,F.Fab', '-o', f'{FAB}/legboard_outline.dxf', BRD)

# ---------------------------------------------------------------- realistic board faces
S = 30.0; W, H = D.BOARD_W, D.BOARD_H
def layer_mask(name, blur=0.6):
    # full A4 page (board sits at 100..100+W, 100..100+H mm), rendered at S px/mm, then cropped to the board
    run('kicad-cli', 'pcb', 'export', 'svg', '--exclude-drawing-sheet', '--page-size-mode', '1', '--black-and-white',
        '--drill-shape-opt', '2', '-l', name, '-o', '/tmp/lyr.svg', BRD)
    run('rsvg-convert', '-b', 'white', '-w', str(int(297 * S)), '/tmp/lyr.svg', '-o', '/tmp/lyr.png')
    im = Image.open('/tmp/lyr.png').convert('L').crop((int(100 * S), int(100 * S), int(100 * S) + int(W * S), int(100 * S) + int(H * S)))
    if blur: im = im.filter(ImageFilter.GaussianBlur(blur))
    return 1 - np.asarray(im, dtype=np.float32) / 255.0
holes = Image.new('L', (int(W * S), int(H * S)), 0); dr = ImageDraw.Draw(holes)
def hole(x, y, d):
    x, y, r = (x - 100) * S, (y - 100) * S, d / 2 * S; dr.ellipse((x - r, y - r, x + r, y + r), fill=255)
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
