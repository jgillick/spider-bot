"""Small schematic-building toolkit on top of kiutils.

Coordinates: schematic mm, y down. All public point arguments are ABSOLUTE
unless noted; Builder.P(x, y) converts block-local to absolute.
"""
import copy, math, uuid
from collections import defaultdict
from kiutils.schematic import Schematic
from kiutils.symbol import SymbolLib, Symbol, SymbolPin
from kiutils.items.common import Position, Property, Effects, Font, Justify, Stroke
from kiutils.items.schitems import (SchematicSymbol, LocalLabel, GlobalLabel, NoConnect, Junction,
                                    Connection, SymbolProjectInstance, SymbolProjectPath, Text)
from kiutils.items.syitems import SyRect

SYMDIR = '/usr/share/kicad/symbols'
G = 1.27
_libs = {}


def U(): return str(uuid.uuid4())
def snap(v): return round(round(v / G) * G, 4)
def font(h=1.27, bold=False): return Font(height=h, width=h, bold=bold)


def libsym(spec):
    lib, name = spec.split(':')
    if lib not in _libs:
        _libs[lib] = SymbolLib.from_file(f'{SYMDIR}/{lib}.kicad_sym')
    syms = {s.entryName: s for s in _libs[lib].symbols}
    s = syms[name]
    if s.extends:
        base = copy.deepcopy(syms[s.extends]); base.entryName = name
        base.properties = copy.deepcopy(s.properties)
        for u in base.units:
            u.entryName = name
        base.extends = None
        s = base
    s = copy.deepcopy(s); s.libraryNickname = lib
    return s


def power_symbol(net, style):
    """style: 'gnd' (down arrow) or 'vcc' (up bar). Net name == pin name."""
    s = libsym('power:GND' if style == 'gnd' else 'power:VCC')
    s.libraryNickname = 'spider'; s.entryName = 'PWR_' + net
    for u in s.units:
        u.entryName = 'PWR_' + net
        for p in u.pins:
            p.name = net
    for p in s.properties:
        if p.key == 'Value':
            p.value = net
    return s


def box_symbol(name, pins, w=15.24):
    s = Symbol(); s.libraryNickname = 'spider'; s.entryName = name
    s.inBom = True; s.onBoard = True
    nl = [p for p in pins if p[2] == 'L']; nr = [p for p in pins if p[2] == 'R']
    h = max(len(nl), len(nr)) * 2.54 + 2.54
    s.properties = [Property(key='Reference', value='U', id=0, position=Position(-w / 2, h / 2 + 1.27, 0),
                             effects=Effects(font=font(), justify=Justify(horizontally='left'))),
                    Property(key='Value', value=name, id=1, position=Position(-w / 2, -h / 2 - 1.27, 0),
                             effects=Effects(font=font(), justify=Justify(horizontally='left'))),
                    Property(key='Footprint', value='', id=2, position=Position(0, 0, 0), effects=Effects(hide=True)),
                    Property(key='Datasheet', value='', id=3, position=Position(0, 0, 0), effects=Effects(hide=True))]
    body = Symbol(); body.entryName = name; body.unitId = 0; body.styleId = 1
    r = SyRect(start=Position(-w / 2, h / 2), end=Position(w / 2, -h / 2))
    r.fill.type = 'background'; r.stroke.width = 0.254; r.stroke.type = 'default'
    body.graphicItems = [r]
    pinsu = Symbol(); pinsu.entryName = name; pinsu.unitId = 1; pinsu.styleId = 1
    for side, lst, x, ang in (('L', nl, -w / 2 - 2.54, 0), ('R', nr, w / 2 + 2.54, 180)):
        for i, (num, pname, _) in enumerate(lst):
            y = round(h / 2 - 2.54 * (i + 1), 2)
            pinsu.pins.append(SymbolPin(electricalType='passive', graphicalStyle='line', position=Position(x, y, ang),
                                        length=2.54, name=pname, number=str(num),
                                        nameEffects=Effects(font=font()), numberEffects=Effects(font=font())))
    s.units = [body, pinsu]
    return s


def T(px, py, rot, mir):
    """symbol-local (y up) offset -> schematic offset (y down) for rot/mirror (KiCad convention)."""
    x, y = px, -py
    for _ in range(int(round(rot / 90)) % 4):
        x, y = y, -x
    if mir == 'y':
        x = -x
    if mir == 'x':
        y = -y
    return x, y


class Builder:
    def __init__(self, parts, paper='A1', title=''):
        self.sch = Schematic.create_new()
        self.sch.version = 20230121; self.sch.generator = 'spider_hat_gen'
        self.sch.paper.paperSize = paper
        self.root = U(); self.sch.uuid = self.root
        self.sch.titleBlock = None
        self.parts = parts
        self.libs = {}
        self.tips = {}          # ref -> {pin: (x, y, (dx, dy))}
        self.wires = []         # [(x1,y1,x2,y2)]
        self.pwr_n = 0; self.flg_n = 0
        self.ox = self.oy = 0
        self.custom = {}
        self.placed = set()
        self.pin_points = []    # all symbol pin tips (for junction degree)
        self.bboxes = []

    # ------------------------------------------------------------ helpers
    def origin(self, x, y): self.ox, self.oy = x, y
    def P(self, x, y): return (snap(self.ox + x), snap(self.oy + y))

    def lib(self, s):
        key = f'{s.libraryNickname}:{s.entryName}'
        if key not in self.libs:
            c = copy.deepcopy(s); self.libs[key] = c; self.sch.libSymbols.append(c)
        return self.libs[key]

    def _inst(self, ls, X, Y, rot, mir, ref, value, in_bom=True):
        inst = SchematicSymbol()
        inst.libraryNickname = ls.libraryNickname; inst.entryName = ls.entryName
        inst.position = Position(X, Y, rot); inst.mirror = mir; inst.unit = 1
        inst.inBom = in_bom; inst.onBoard = in_bom; inst.uuid = U()
        pins = [pp for u in ls.units for pp in u.pins]
        inst.pins = {pp.number: U() for pp in pins}
        inst.instances = [SymbolProjectInstance(name='spider_leg', paths=[SymbolProjectPath(
            sheetInstancePath='/' + self.root, reference=ref, unit=1)])]
        self.sch.schematicSymbols.append(inst)
        return inst, pins

    def _body_bbox(self, ls, X, Y, rot, mir):
        xs, ys = [], []
        for u in ls.units:
            for g in u.graphicItems:
                pts = []
                for a in ('start', 'end', 'center'):
                    v = getattr(g, a, None)
                    if v is not None and hasattr(v, 'X'):
                        pts.append((v.X, v.Y))
                if hasattr(g, 'points') and g.points:
                    pts += [(p.X, p.Y) for p in g.points]
                if getattr(g, 'radius', None) and getattr(g, 'center', None):
                    r = g.radius; c = g.center; pts += [(c.X - r, c.Y - r), (c.X + r, c.Y + r)]
                for px, py in pts:
                    dx, dy = T(px, py, rot, mir); xs.append(X + dx); ys.append(Y + dy)
            for p in u.pins:
                dx, dy = T(p.position.X, p.position.Y, rot, mir); xs.append(X + dx); ys.append(Y + dy)
        if not xs:
            return (X - 1, Y - 1, X + 1, Y + 1)
        return (min(xs), min(ys), max(xs), max(ys))

    # ------------------------------------------------------------ parts
    def place(self, ref, x, y, rot=0, mir=None, fields=None, absolute=False):
        """Place design part `ref` with origin at block-local (x, y)."""
        p = self.parts[ref]
        s = self.custom.get(ref) or libsym(p['sym'])
        ls = self.lib(s)
        X, Y = (snap(x), snap(y)) if absolute else self.P(x, y)
        inst, pins = self._inst(ls, X, Y, rot, mir, ref, p['value'])
        self.placed.add(ref)
        fp = getattr(self, 'fpids', {}).get(ref) or (p['fp'] if ':' in p['fp'] else '')
        bb = self._body_bbox(ls, X, Y, rot, mir)
        self.bboxes.append(bb)
        props = self._fields(ls, ref, p['value'], X, Y, rot, mir, bb, fields, len(pins))
        props += [Property(key='Footprint', value=fp, id=2, position=Position(X, Y, 0), effects=Effects(font=font(), hide=True)),
                  Property(key='Datasheet', value='', id=3, position=Position(X, Y, 0), effects=Effects(font=font(), hide=True)),
                  Property(key='MPN', value=p['mpn'], id=4, position=Position(X, Y, 0), effects=Effects(font=font(), hide=True))]
        if p['note']:
            props.append(Property(key='Note', value=p['note'], id=5, position=Position(X, Y, 0), effects=Effects(font=font(), hide=True)))
        if p.get('dnp'):
            inst.inBom = False
        inst.properties = props
        t = {}
        for pp in pins:
            dx, dy = T(pp.position.X, pp.position.Y, rot, mir)
            a = math.radians(pp.position.angle or 0)
            ox_, oy_ = T(-math.cos(a), -math.sin(a), rot, mir)   # outward unit vector
            tip = (snap(X + dx), snap(Y + dy))
            t[pp.number] = (tip[0], tip[1], (round(ox_), round(oy_)))
            self.pin_points.append(tip)
        self.tips[ref] = t
        return inst

    def place_pin(self, ref, pin, pt, rot=0, mir=None, fields=None):
        """Place `ref` so that `pin` tip lands on absolute point pt."""
        p = self.parts[ref]
        s = self.custom.get(ref) or libsym(p['sym'])
        pp = [q for u in s.units for q in u.pins if q.number == str(pin)][0]
        dx, dy = T(pp.position.X, pp.position.Y, rot, mir)
        return self.place(ref, pt[0] - dx, pt[1] - dy, rot, mir, fields, absolute=True)

    def _fields(self, ls, ref, value, X, Y, rot, mir, bb, fields, npins):
        x0, y0, x1, y1 = bb
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        F = lambda h, just=None: Effects(font=font(h), justify=Justify(horizontally=just) if just else Justify())
        fa = 90 if int(rot) % 180 == 90 else 0
        _r, _m = int(rot) % 360, mir
        if _m == 'x':
            _r, _m = (_r + 180) % 360, 'y'
        flip = (_r in (90, 180)) != (_m == 'y')
        def prop(k, v, i, x, y, just):
            w = len(v) * 1.2
            xa = x - (w if just == 'right' else w / 2 if just in ('center', 'exact') else 0)
            self.bboxes.append((xa, y - 0.8, xa + w, y + 0.8))
            fj = just
            if flip and just in ('left', 'right'):
                fj = 'right' if just == 'left' else 'left'
            return Property(key=k, value=v, id=i, position=Position(snap(x) if just != 'exact' else x, y, fa),
                            effects=F(1.27, None if just in ('center', 'exact') else fj))
        if fields is None:
            if npins <= 3 and abs(x1 - x0) < abs(y1 - y0):
                fields = 'right'
            elif npins <= 3:
                fields = 'above'
            elif rot == 0 and not mir:
                fields = 'lib'
            else:
                fields = 'topleft'
        if isinstance(fields, tuple):          # ((dx,dy,just),(dx,dy,just)) relative to symbol origin
            (rx, ry, rj), (vx, vy, vj) = fields
            return [prop('Reference', ref, 0, X + rx, Y + ry, rj), prop('Value', value, 1, X + vx, Y + vy, vj)]
        if fields == 'lib':
            self.bboxes.append((x0, y0 - 4, x1, y1 + 4))
            out = []
            for k, v, i in (('Reference', ref, 0), ('Value', value, 1)):
                lp = [q for q in ls.properties if q.key == k][0]
                dx, dy = T(lp.position.X, lp.position.Y, rot, mir)
                e = copy.deepcopy(lp.effects) if lp.effects else F(1.27)
                e.hide = False
                out.append(Property(key=k, value=v, id=i, position=Position(X + dx, Y + dy, 0), effects=e))
            return out
        if fields == 'right':
            bx = x1 + 1.27
            return [prop('Reference', ref, 0, bx, cy - 1.27, 'left'), prop('Value', value, 1, bx, cy + 1.27, 'left')]
        if fields == 'left':
            bx = x0 - 1.27
            return [prop('Reference', ref, 0, bx, cy - 1.27, 'right'), prop('Value', value, 1, bx, cy + 1.27, 'right')]
        if fields == 'above':
            return [prop('Reference', ref, 0, cx, y0 - 3.3, 'center'), prop('Value', value, 1, cx, y0 - 1.6, 'center')]
        if fields == 'below':
            return [prop('Reference', ref, 0, cx, y1 + 1.9, 'center'), prop('Value', value, 1, cx, y1 + 3.6, 'center')]
        if fields == 'topleft':
            return [prop('Reference', ref, 0, x0, y0 - 3.3, 'left'), prop('Value', value, 1, x0, y0 - 1.6, 'left')]
        raise ValueError(fields)

    def tip(self, ref, pin):
        t = self.tips[ref][str(pin)]
        return (t[0], t[1])

    def out(self, ref, pin):
        return self.tips[ref][str(pin)][2]

    # ------------------------------------------------------------ wiring
    def W(self, *pts):
        pts = [(snap(a), snap(b)) for a, b in pts]
        for a, b in zip(pts, pts[1:]):
            if a != b:
                assert a[0] == b[0] or a[1] == b[1], ('non-manhattan', a, b)
                self.wires.append((a[0], a[1], b[0], b[1]))
        return pts[-1]

    def stub(self, ref, pin, n=1):
        """wire from pin tip outward n*2.54; returns end point"""
        x, y, (dx, dy) = self.tips[ref][str(pin)]
        e = (x + dx * 2.54 * n, y + dy * 2.54 * n)
        self.W((x, y), e)
        return (snap(e[0]), snap(e[1]))

    def go(self, pt, dx=0, dy=0):
        """wire from pt by (dx, dy) in grid units (2.54); returns end"""
        e = (pt[0] + dx * 2.54, pt[1] + dy * 2.54)
        self.W(pt, e)
        return (snap(e[0]), snap(e[1]))

    # ------------------------------------------------------------ power / labels
    GND_NETS = {'GND', 'GND_ISO'}

    def pwr(self, net, pt, d=None):
        """power symbol with its pin at pt; d = direction the symbol body points ('up','down','left','right')"""
        style = 'gnd' if net in self.GND_NETS else 'vcc'
        if d is None:
            d = 'down' if style == 'gnd' else 'up'
        ls = self.lib(power_symbol(net, style))
        base = 'down' if style == 'gnd' else 'up'
        order = ['up', 'left', 'down', 'right']    # CCW visual rotation steps of 90
        rot = ((order.index(d) - order.index(base)) % 4) * 90
        self.pwr_n += 1
        ref = f'#PWR{self.pwr_n:03d}'
        X, Y = snap(pt[0]), snap(pt[1])
        inst, pins = self._inst(ls, X, Y, rot, None, ref, net, in_bom=False)
        fa = 90 if rot % 180 == 90 else 0
        # value text beyond the symbol body
        off = {'up': (0, -3.6, None), 'down': (0, 4.2, None), 'left': (-3.0, 0, 'right'), 'right': (3.0, 0, 'left')}[d]
        if style == 'gnd' and d in ('left', 'right'):
            off = (off[0] * 1.4, off[1], off[2])
        hj = off[2]
        if hj and rot in (90, 180):
            hj = 'right' if hj == 'left' else 'left'
        e = Effects(font=font(1.27), justify=Justify(horizontally=hj) if hj else Justify())
        inst.properties = [Property(key='Reference', value=ref, id=0, position=Position(X, Y, 0), effects=Effects(font=font(), hide=True)),
                           Property(key='Value', value=net, id=1, position=Position(X + off[0], Y + off[1], fa), effects=e),
                           Property(key='Footprint', value='', id=2, position=Position(X, Y, 0), effects=Effects(font=font(), hide=True)),
                           Property(key='Datasheet', value='', id=3, position=Position(X, Y, 0), effects=Effects(font=font(), hide=True))]
        self.pin_points.append((X, Y))
        return inst

    def flag(self, pt):
        ls = self.lib(libsym('power:PWR_FLAG'))
        self.flg_n += 1
        ref = f'#FLG{self.flg_n:02d}'
        X, Y = snap(pt[0]), snap(pt[1])
        inst, _ = self._inst(ls, X, Y, 0, None, ref, 'PWR_FLAG', in_bom=False)
        inst.properties = [Property(key='Reference', value=ref, id=0, position=Position(X, Y, 0), effects=Effects(font=font(), hide=True)),
                           Property(key='Value', value='PWR_FLAG', id=1, position=Position(X, Y - 3.8, 0), effects=Effects(font=font(1.0), hide=True)),
                           Property(key='Footprint', value='', id=2, position=Position(X, Y, 0), effects=Effects(font=font(), hide=True)),
                           Property(key='Datasheet', value='', id=3, position=Position(X, Y, 0), effects=Effects(font=font(), hide=True))]
        self.pin_points.append((X, Y))

    _ang = {'right': 0, 'up': 90, 'left': 180, 'down': 270}

    def glabel(self, text, pt, d='left', shape='bidirectional'):
        """global label anchored at pt; text extends in direction d"""
        a = self._ang[d]
        just = 'right' if d in ('left', 'down') else 'left'
        gl = GlobalLabel(text=text, shape=shape, position=Position(snap(pt[0]), snap(pt[1]), a), uuid=U(),
                         effects=Effects(font=font(1.27), justify=Justify(horizontally=just)))
        gl.properties = [Property(key='Intersheetrefs', value='${INTERSHEET_REFS}', id=0,
                                  position=Position(snap(pt[0]), snap(pt[1]), 0), effects=Effects(font=font(), hide=True))]
        self.sch.globalLabels.append(gl)

    def label(self, text, pt, d='right'):
        """local net label sitting on a wire at pt"""
        a = self._ang[d]
        just = 'right' if d in ('left', 'down') else 'left'
        w = len(text) * 1.2
        self.bboxes.append((pt[0] - (w if d == 'left' else 0), pt[1] - 2, pt[0] + (w if d == 'right' else 0), pt[1] + (w if d == 'down' else 0)))
        self.sch.labels.append(LocalLabel(text=text, position=Position(snap(pt[0]), snap(pt[1]), a), uuid=U(),
                                          effects=Effects(font=font(1.27), justify=Justify(horizontally=just, vertically='bottom'))))

    def nc(self, ref, pin):
        x, y, _ = self.tips[ref][str(pin)]
        self.sch.noConnects.append(NoConnect(position=Position(x, y), uuid=U()))

    def text(self, s, pt, h=1.27, bold=False, just='left'):
        w = len(s) * h * 0.95
        x0 = pt[0] - (w if just == 'right' else w / 2 if just == 'center' else 0)
        self.bboxes.append((x0, pt[1] - h, x0 + w, pt[1] + h))
        self.sch.texts.append(Text(text=s, position=Position(snap(pt[0]), snap(pt[1]), 0),
                                   effects=Effects(font=font(h, bold), justify=Justify(horizontally=just))))

    # ------------------------------------------------------------ finalize
    def finalize(self):
        # split wires at every wire endpoint / pin tip lying in a segment interior
        segs = list(dict.fromkeys(self.wires))
        ends = set()
        for x1, y1, x2, y2 in segs:
            ends.add((x1, y1)); ends.add((x2, y2))
        cut_pts = ends | set(self.pin_points)
        out = []
        for x1, y1, x2, y2 in segs:
            pts = [(x1, y1), (x2, y2)]
            for (px, py) in cut_pts:
                if (px, py) in pts:
                    continue
                if x1 == x2 == px and min(y1, y2) < py < max(y1, y2):
                    pts.append((px, py))
                elif y1 == y2 == py and min(x1, x2) < px < max(x1, x2):
                    pts.append((px, py))
            pts.sort()
            for a, b in zip(pts, pts[1:]):
                out.append((a[0], a[1], b[0], b[1]))
        out = list(dict.fromkeys(out))
        deg = defaultdict(int)
        for x1, y1, x2, y2 in out:
            deg[(x1, y1)] += 1; deg[(x2, y2)] += 1
        for p in self.pin_points:
            if p in deg:
                deg[p] += 1
        for p, n in deg.items():
            if n >= 3:
                self.sch.junctions.append(Junction(position=Position(p[0], p[1]), diameter=0, uuid=U()))
        for x1, y1, x2, y2 in out:
            c = Connection(type='wire', points=[Position(x1, y1), Position(x2, y2)], uuid=U())
            c.stroke = Stroke(width=0, type='default')
            self.sch.graphicalItems.append(c)
        self.final_wires = out
        return out

    def unplaced(self):
        return [r for r, p in self.parts.items() if p['sym'] and r not in self.placed]
