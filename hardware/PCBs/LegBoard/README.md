# LegBoard (not yet built)

In the repo this design is **LegBoard**; the silkscreen says "SPIDER LEG", with no version number, since this is the first production order. The last change was to the power input, for the PowerBoard's XT30 leg sockets (see "Power input change" below).

One board per leg, eight in total. Each board takes the feed from that leg's fused XT30 socket on the PowerBoard, through a 16 AWG pigtail soldered to the board with an XT30U-M plug on its far end, and fans it out to the leg's three actuators (hip, femur, knee) on XT30(2+2) plugs, which carry both power and CAN. The CAN chain passes through the board between the two short sides.

51 × 26 mm, 2 layers, 2 × M3 holes. The top layer is a 48 V plane and the bottom layer is a ground plane.

## Edges

- **Top edge (faces the body centre):** 16 AWG power pigtail. It can bend off in any direction.
- **Bottom edge (faces the hip):** three actuator plugs, faces flush with the edge.
- **Short sides:** one CAN connector each, so the chain runs front to back from hip to hip.

## Connectors

| Ref | Part | Pins |
| --- | --- | --- |
| J1 | Two plated holes for 16 AWG silicone leads (2.0 mm drill, 4.2 mm pads, 5.5 mm apart) | IN+ (left, viewed from the top) and IN−, marked on both sides. Twist and tin the strands, push the lead through from the top and solder it on the bottom. Tie the pigtail to the bracket close to the board so the joints don't carry the strain. The far end gets an **Amass XT30U-M** (male) plug, + to the plug's flat side and − to its chamfered side, to mate with the PowerBoard's XT30UPB-F socket. |
| J2–J4 | Amass XT30PW(2+2)-M.G.B, right angle (LCSC C19268030) | One per actuator. This is the same part as on the Steadywin driver, so each harness is a pin-to-pin cable with female plugs on both ends. Pad 1 = + (the power pin furthest from the CAN pins), pad 2 = GND (next to the CAN pins), pad 3 = CANH (upper signal pin), pad 4 = CANL (lower). Polarity confirmed against the driver. The footprint follows Amass's installation drawing. |
| J5, J6 | JST GH 4-pin, SM04B-GHS-TB, on the short sides | CAN chain in either direction, Dronecode pinout: 1 V+ (not connected), 2 CANH, 3 CANL, 4 GND (through JP1 / JP2 only). |

## Jumpers and LED

| Ref | Default | Purpose |
| --- | --- | --- |
| JP3 "TERM" | open | 120 Ω termination across CANH/CANL. Bridge it only on the last board of each CAN chain (the HAT terminates the other end). |
| JP1 / JP2 "GND" | open | Ties pin 4 of the left / right CAN connector to ground. This gives a USB-CAN adapter on a laptop a ground reference. Bridge only the one next to the connector you're debugging from, on one board, to avoid ground loops between legs. Leave the HAT's JP2/JP4 open. |
| D2 "48V" | — | "48 V on this leg." Fed through R1 (47 kΩ), which also drains C1 after power-off. With the power off, wait for the LED to go out before working on a harness. |

## Protection and bulk capacitance

- **C1**, 22 µF 63 V electrolytic (6.3 × 7.7 mm): local supply for load steps. Its ESR damps ringing between the feed's inductance and the drives' ceramic capacitors when the anti-spark switch closes. The drives also have their own bulk and ceramic capacitors.
- **D1**, SMAJ51A TVS (unidirectional, cathode on VBAT): protection against ESD and short spikes only. Its 51 V standoff clears a full pack (50.4 V), but its breakdown (56.7 V minimum) is above the drives' 56 V limit. The Regen Clamp is what holds the bus down. If the bus can sit near 56 V for long periods, D1 will conduct and heat up; check the Regen Clamp's threshold.
- **D3**, NUP2105L ESD clamp on CANH/CANL, next to the left-hand CAN connector.
- **No fuses on the board.** The leg fuse on the PowerBoard (10 A, 15 A at most) protects the pigtail, the board and all three actuator leads.

## Mounting

- **Holes:** M3 at (17.0, 9.6) and (34.0, 9.6) mm, measured from the top-left corner, viewed from the component side.
  - Both sit between the XT30 pin pairs, right behind the plugs, so they take the insertion force.
  - There's no copper within 3.5 mm of either hole on either layer.
- **Bracket files:** design it in Fusion from `legboard_outline.dxf`, `legboard_envelope.step` or `legboard_mechanical.pdf`.
  - The tallest part is C1, at 7.7 mm. The XT30(2+2) bodies are 5.2 mm tall and 15.5 mm wide (Amass drawing). The GH heights are rough envelopes.
  - On the bottom, the XT30 tails and the pigtail joints stick out. Trim the pigtail joints and keep the board on standoffs at least 3 mm tall.
  - Leave room past the hip edge and both short sides for the mated plugs, and at the top for the pigtail's bend.
  - The bracket should also tie down the pigtail.

## Layout notes

- **48 V clearance** is 0.6 mm everywhere (IPC-2221 B2). It's enforced by the HV48 net class and a `.kicad_dru` rule. With the rule temporarily raised, DRC shows the smallest real gap is 0.60 mm.
- **CAN routing:**
  - From each GH, CANH and CANL drop to the bottom layer right at the connector pins, so the 48 V plane on top flows freely around them.
  - The trunk runs along the actuator edge, between the plug pins and the board edge: CANH on top, CANL on the bottom. Neither crosses the power path into the plugs.
  - Each actuator harness is a stub. Keep harnesses short (under 20–30 cm) with the CAN pair twisted.
- **Power pins:** the pigtail holes and the XT30 power pins connect solidly to the pours, with no thermal reliefs. That gives the most current capacity, but use a hot iron (about 400 °C, chisel tip) when soldering them. The other pads have thermal reliefs.
- **48 V feed:** the copper into each plug's + pin is at least about 3.5 mm wide.
- **Copper weight:** 1 oz is enough for the measured loads. 2 oz adds margin for fault currents if the order options allow it, but makes the power joints harder still to solder.
- **Checks:** DRC shows no violations; the only warnings are library-path warnings, because the XT30(2+2), pigtail and mounting-hole footprints are built by script. The schematic matches the PCB pad for pad (`generator/verify_sch.py`).

## Assembly

- **Bare boards (e.g. OSH Park, standard 1.6 mm / 1 oz):** solder everything by hand, buying parts from LCSC with the numbers in `BOM_JLCPCB.csv`. Avoid 0.8 mm boards: they flex under plug forces.
- **Or JLCPCB assembly:** JLC places the SMD parts on the top side. Use `BOM_JLCPCB.csv` and `CPL_JLCPCB.csv`.
  - Every SMD line has a verified LCSC number.
  - Check part rotations in the placement preview. The HAT needed fixes for SOT-23 and the JST parts, and the LED, electrolytic and TVS polarity marks are worth a look too.
  - Ask for plugged (or at least tented) vias, as on the HAT.
- **By hand:** J2–J4 (XT30s) and the pigtail. See `BOM_hand_assembly.csv`.

## Before ordering and first power

1. **XT30 signal pins.** When the connectors arrive, use a continuity meter on a loose part to confirm that pad 3 is the upper pin. Check each harness pin to pin.
2. **Termination.** Plug the three actuators into one board, with no GH cables and the power off, and measure across CANH and CANL.
   - A reading that's open or drifting is good.
   - A steady reading around 40 Ω means each drive has its own 120 Ω resistor fitted, and those resistors need to come out.
3. **Pigtail polarity.** There's no reverse-polarity protection. If the pigtail is soldered backwards, D1 conducts forward and crowbars the feed until the leg fuse blows, and D1 may not survive. Check IN+/IN− with a meter before the first power-up.

## Power input change (2026-12-12)
- **Power input for XT30.** The PowerBoard now has a vertical XT30 socket (XT30UPB-F) per leg, so the pigtail is 16 AWG silicone (was 14 AWG) ending in an XT30U-M plug. The pigtail holes are now 2.0 mm (were 2.4 mm) so 16 AWG fills them. The pads, their position and the rest of the board are unchanged, so earlier prototype boards also take 16 AWG.
- **Name.** Project and file names are now `legboard.*`; the silkscreen still says SPIDER LEG.
- **Check with real parts:** that the 2-pin XT30U-M on the pigtail can't be pushed into an actuator harness's XT30(2+2) female plug.

## Design review (2026-12-07): what changed

Found and fixed:
1. **XT30(2+2) footprint.** It had been built from the LCSC/EasyEDA footprint, which is snapped to a mil grid. It now uses Amass's installation drawing:
   - Power pitch 5.00 mm (was 5.08).
   - Pin row 11.73 mm from the mating face (was 11.65).
   - Signal pins 3.85 mm past power pin 2 (was 3.93).
   - Signal holes 1.0 mm for the 0.6 mm square pins (was 0.91 mm, too tight for drill tolerance).
   - The drawing shows no locating pegs, so none are needed.
2. **TVS symbol.** The schematic used KiCad's bidirectional TVS symbol for the unidirectional SMAJ51A. It now uses `Diode:SMAJ51A`, with the cathode on VBAT. The board was already correct.
3. **48 V feed to J4.** The pour into J4's + pin squeezed through about 2 mm between the right mounting hole and the termination parts. Up to about 20 A can flow for seconds in a fault before a blade fuse of up to 15 A blows. The termination jumper and resistor moved next to the right CAN connector, so that path is now about 3.5 mm wide. J2 and J3 were already fed through several millimetres.
4. **BOM.** The 120 Ω, 47 k, SMAJ51A, electrolytic and LED now have verified LCSC numbers.
5. **Mechanical envelope.** The XT30 height is now 5.2 mm (was 7.5 mm estimated).

Checked and left as is:
- **Clearance and ratings.** 48 V clearance is ≥ 0.60 mm everywhere. C1 is rated 63 V for a 50.4 V pack. R1 is rated 200 V and dissipates about 50 mW of its 250 mW. The XT30(2+2) is rated 15 A / 500 V, matching the largest leg fuse the PowerBoard allows.
- **Termination resistor.** It sees about 2 V differential (≈ 33 mW worst case), well inside an 0603's 100 mW.
- **CAN capacitance.** Each board adds a NUP2105L, so a chain carries about nine clamps' worth of capacitance (HAT plus four legs). At classic 1 Mbit/s the bus still settles well inside a bit time.
- **TVS limits.** D1 cannot keep the bus under the drives' 56 V limit; that's the Regen Clamp's job. Its usual failure mode is a short, which would blow that leg's fuse rather than let a spike through.
- **CAN stubs.** At 1 Mbit/s, the twelve actuator stubs per bus are the biggest signal-integrity risk. Keep each harness short. If the bus shows errors, try 500 kbit/s first.

## Files

| Path | What it is |
| --- | --- |
| `kicad/` | KiCad 7 project: PCB (routed and filled), schematic, net classes, `.kicad_dru` |
| `legboard_gerbers.zip`, `gerbers/` | Gerbers and Excellon drill files (PTH and NPTH) |
| `BOM_JLCPCB.csv`, `CPL_JLCPCB.csv`, `BOM_hand_assembly.csv` | Assembly files |
| `legboard_schematic.pdf`, `assembly_top.pdf` | Schematic, and the assembly drawing with reference designators |
| `legboard_mechanical.pdf/.png`, `legboard_outline.dxf`, `legboard_envelope.step` | For the bracket: outline, holes, connector positions, and part heights |
| `render_*.png` | Board renders |
| `generator/` | `design.py` (parts, nets, placement, routes) → `build_pcb.py` → `fill_drc.py` → `gen_sch.py` → `verify_sch.py` → `make_fab.py` → `make_mech.py` |

The routes are hand-placed in `design.py`, with no autorouter, so a rebuild comes out the same every time.
