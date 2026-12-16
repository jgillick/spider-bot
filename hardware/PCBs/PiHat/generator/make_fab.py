"""Produce the fab package from out/spider_hat_routed.kicad_pcb.

Gerbers + drill, JLCPCB BOM/CPL, hand-assembly BOM, schematic and assembly PDFs,
board renders, 3D-viewer textures and part data, then the zip.
"""
import csv, json, os, re, shutil, subprocess, sys, zipfile
from collections import OrderedDict
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pcbnew

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design as D

OUT, FAB, R3D = f'{HERE}/out', f'{HERE}/fab', f'{HERE}/r3d'
BRD = f'{OUT}/spider_hat_routed.kicad_pcb'
Image.MAX_IMAGE_PIXELS = None
def run(*a):
    r = subprocess.run(a, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout, r.stderr); raise SystemExit(f'failed: {a}')

# ---------------------------------------------------------------- KiCad project
os.makedirs(f'{FAB}/kicad', exist_ok=True)
for ext in ('kicad_pcb', 'kicad_pro', 'kicad_dru'):
    shutil.copy(f'{OUT}/spider_hat_routed.{ext}', f'{FAB}/kicad/spider_hat.{ext}')
shutil.copy(f'{OUT}/spider_hat.kicad_sch', f'{FAB}/kicad/spider_hat.kicad_sch')
run('kicad-cli', 'sch', 'export', 'pdf', '-o', f'{FAB}/spider_hat_schematic.pdf', f'{FAB}/kicad/spider_hat.kicad_sch')

# ---------------------------------------------------------------- gerbers + drill
G = f'{FAB}/gerbers'
shutil.rmtree(G, ignore_errors=True); os.makedirs(G)
layers = 'F.Cu,In1.Cu,In2.Cu,B.Cu,F.Mask,B.Mask,F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,Edge.Cuts'
run('kicad-cli', 'pcb', 'export', 'gerbers', '--subtract-soldermask', '-l', layers, '-o', G + '/', BRD)
run('kicad-cli', 'pcb', 'export', 'drill', '--excellon-separate-th', '--generate-map', '--map-format', 'gerberx2', '-o', G + '/', BRD)
with zipfile.ZipFile(f'{FAB}/spider_hat_gerbers.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(G)):
        z.write(f'{G}/{f}', f)

# ---------------------------------------------------------------- BOM / CPL
b = pcbnew.LoadBoard(BRD)
parts = {p['ref']: p for p in D.P}
HAND = {'J9', 'J1', 'J7', 'U1', 'C30'}
def lcsc(mpn):
    m = re.search(r'LCSC (C\d+)', mpn or '')
    return m.group(1) if m else ''
rows, cpl = OrderedDict(), []
for fp in sorted(b.GetFootprints(), key=lambda f: (re.sub(r'\d', '', f.GetReference()), int(re.sub(r'\D', '', f.GetReference()) or 0))):
    ref = fp.GetReference()
    if ref.startswith(('H', 'JP')) or ref in HAND or ref not in parts:
        continue
    p = parts[ref]
    fpname = str(fp.GetFPID().GetLibItemName())
    key = (p['value'], fpname, p['mpn'])
    rows.setdefault(key, []).append(ref)
    pos = fp.GetPosition()
    cpl.append([ref, f'{pcbnew.ToMM(pos.x):.4f}mm', f'{-pcbnew.ToMM(pos.y):.4f}mm', 'Top', f'{fp.GetOrientationDegrees() % 360:.1f}'])
with open(f'{FAB}/BOM_JLCPCB.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['Comment', 'Designator', 'Footprint', 'LCSC Part #', 'MPN / description'])
    for (val, fpn, mpn), refs in rows.items():
        comment = re.sub(r'\s*\(LCSC C\d+\)', '', mpn) if refs[0].startswith('J') else val
        w.writerow([comment, ','.join(refs), fpn, lcsc(mpn), mpn])
with open(f'{FAB}/CPL_JLCPCB.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['Designator', 'Mid X', 'Mid Y', 'Layer', 'Rotation']); w.writerows(cpl)
with open(f'{FAB}/BOM_hand_assembly.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['Designator', 'Value', 'Note', 'MPN'])
    for ref in ('J9', 'J1', 'J7', 'U1', 'C30'):
        p = parts[ref]; w.writerow([ref, p['value'], p['note'], p['mpn']])
print('BOM lines', len(rows), 'placements', len(cpl))

# ---------------------------------------------------------------- assembly drawing
run('kicad-cli', 'pcb', 'export', 'svg', '--exclude-drawing-sheet', '--page-size-mode', '2', '-l', 'F.Fab,Edge.Cuts', '-o', '/tmp/fab.svg', BRD)
run('rsvg-convert', '-f', 'pdf', '-b', 'white', '/tmp/fab.svg', '-o', f'{FAB}/assembly_top.pdf')
run('rsvg-convert', '-b', 'white', '-w', '1700', '/tmp/fab.svg', '-o', f'{FAB}/render_assembly.png')
run('kicad-cli', 'pcb', 'export', 'svg', '--exclude-drawing-sheet', '--page-size-mode', '2', '-l', 'In2.Cu,B.Cu,Edge.Cuts', '-o', '/tmp/in2b.svg', BRD)
run('rsvg-convert', '-b', 'white', '-w', '1400', '/tmp/in2b.svg', '-o', f'{FAB}/render_inner2_bottom.png')

# ---------------------------------------------------------------- realistic board faces (renders + 3D textures)
S, BOX = 30.0, (3000, 3000, 4950, 4695)          # 30 px/mm; page coords put the board at x,y 100..165, 100..156.5
def layer_mask(name, blur=0.6):
    run('kicad-cli', 'pcb', 'export', 'svg', '--exclude-drawing-sheet', '--page-size-mode', '1', '--black-and-white',
        '--drill-shape-opt', '2', '-l', name, '-o', '/tmp/lyr.svg', BRD)
    run('rsvg-convert', '-b', 'white', '-w', '8910', '/tmp/lyr.svg', '-o', '/tmp/lyr.png')
    im = Image.open('/tmp/lyr.png').convert('L').crop(BOX)
    if blur: im = im.filter(ImageFilter.GaussianBlur(blur))
    return 1 - np.asarray(im, dtype=np.float32) / 255.0
holes = Image.new('L', (1950, 1695), 0); dr = ImageDraw.Draw(holes)
fps = []
for fp in b.GetFootprints():
    th = np.radians(fp.GetOrientationDegrees()); fx, fy = pcbnew.ToMM(fp.GetPosition().x), pcbnew.ToMM(fp.GetPosition().y)
    pads = []
    for p in fp.Pads():
        ax, ay = pcbnew.ToMM(p.GetPosition().x), pcbnew.ToMM(p.GetPosition().y)
        ox, oy = ax - fx, ay - fy
        lx, ly = ox * np.cos(th) - oy * np.sin(th), ox * np.sin(th) + oy * np.cos(th)
        drill = pcbnew.ToMM(p.GetDrillSize().x)
        if drill > 0:
            x, y, r = (ax - 100) * S, (ay - 100) * S, drill / 2 * S; dr.ellipse((x - r, y - r, x + r, y + r), fill=255)
        pads.append([p.GetNumber(), round(lx, 3), round(ly, 3), round(pcbnew.ToMM(p.GetSize().x), 3), round(pcbnew.ToMM(p.GetSize().y), 3),
                     round(ax, 3), round(ay, 3), round(drill, 3)])
    fps.append(dict(ref=fp.GetReference(), val=fp.GetValue(), fp=str(fp.GetFPID().GetLibItemName()),
                    side='B' if fp.IsFlipped() else 'F', x=round(fx, 3), y=round(fy, 3), rot=fp.GetOrientationDegrees(), pads=pads))
for t in b.GetTracks():
    if t.GetClass() == 'PCB_VIA':
        x, y, r = (pcbnew.ToMM(t.GetPosition().x) - 100) * S, (pcbnew.ToMM(t.GetPosition().y) - 100) * S, pcbnew.ToMM(t.GetDrillValue()) / 2 * S
        dr.ellipse((x - r, y - r, x + r, y + r), fill=255)
H = np.asarray(holes, dtype=np.float32) / 255
def face(side):
    cu, mk, sk = layer_mask(f'{side}.Cu'), layer_mask(f'{side}.Mask'), layer_mask(f'{side}.Silkscreen', 0.4)
    c = lambda t: np.array(t, dtype=np.float32)[None, None, :]
    img = (c((16, 72, 40)) * (1 - cu[..., None]) + c((38, 112, 58)) * cu[..., None]) * (1 - mk[..., None]) + \
          (c((196, 176, 118)) * (1 - cu[..., None]) + c((214, 178, 96)) * cu[..., None]) * mk[..., None]
    silk = sk * (1 - mk); img = img * (1 - silk[..., None]) + c((236, 238, 232)) * silk[..., None]
    img = img * (1 - H[..., None]) + c((25, 22, 18)) * H[..., None]
    img += np.random.default_rng(1).normal(0, 2.0, img.shape[:2])[..., None]
    met = Image.fromarray((cu * mk * 255).clip(0, 255).astype(np.uint8)).resize((975, 848))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)), met
top, tmet = face('F'); bot, bmet = face('B')
top.save(f'{FAB}/render_top.png')
os.makedirs(R3D, exist_ok=True)
top.save(f'{R3D}/top.jpg', quality=88); bot.save(f'{R3D}/bottom.jpg', quality=88)
tmet.save(f'{R3D}/top_metal.jpg', quality=85); bmet.save(f'{R3D}/bottom_metal.jpg', quality=85)
json.dump({'fps': fps}, open(f'{R3D}/parts.json', 'w'), separators=(',', ':'))
print('fab outputs written')
