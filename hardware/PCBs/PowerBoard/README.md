# Spider PowerBoard v1.0 (not yet built)

The PowerBoard is the robot's power distribution board. It carries the battery-side junction with the Pi tap, and the fused star that feeds the eight leg boards. The anti-spark switch, the regen clamp and the main fuse stay off the board.

150 × 46 mm, 2 layers, **2 oz copper (required)**, 4 × M3 and 2 × M2.5 holes, all hand-soldered. DRC is clean and the schematic matches the board pad for pad. `spider_powerboard_wiring.pdf` shows where every pad goes in the rest of the robot.

v1.0 is the first version to be ordered. Versions 0.1 to 0.7 were design iterations that were never built; "Changes" at the end keeps their history.

## Three power nets

| Net | Live when | What's on it |
| --- | --- | --- |
| BAT+ | the pack is plugged in | J9 battery in, J10 out to the anti-spark switch, F9 → J12 → J13 Pi tap |
| BUS+ | the anti-spark switch is on | J11 bus in, F1–F8, J1–J8, bus LED |
| GND | always | one plane under the whole board: battery −, switch −, clamp −, every leg return |

**The anti-spark switch must break the positive lead**, and so must anything else placed between BAT and BUS. Because every − shares one plane, a switch that breaks the negative lead would be bypassed by the board and the motors would never turn off. The silkscreen says "SWITCH THE + LEAD ONLY" on the top.

- About 90% of the return current flows through the board's plane, not through the − wires to the switch and clamp. Those wires are references only, and anything that measures current on the negative side will read low.
- The BMS switches the pack negative. Nothing else may connect the robot to the battery's own negative: isolate any BMS data link to the Pi (the HAT's RS485 link is isolated), and use no separate charge negative.
- First power-up test: with the anti-spark switch off, BUS+ must read 0 V and the LED must be dark. If the bus is live, the switch is breaking the wrong lead.

## Connections

| Ref | Silkscreen | Part | Notes |
| --- | --- | --- | --- |
| J9 | BAT+ / BAT− | two plated holes, 5.0 mm, 8–12 AWG | From the pack, after the inline 25 A main fuse. Square pad = +. |
| J10 | ASW+ / ASW− | same | On to the anti-spark switch input. Wire it straight to the switch, with no connector. |
| J11 | BUS+ / BUS− | same | From the regen clamp output. Wire it straight to the clamp, with no connector. |
| J1–J4 | 1 2 3 4 (left block) | Amass XT30UPB-F, vertical | Legs 1–4 of one side, front to rear; 1 is the outermost socket. Leg cable carries a male XT30 (XT30U-M) on 16 AWG wire. |
| J5–J8 | 4 3 2 1 (right block) | same | Legs 1–4 of the other side; 1 is the outermost socket. |

| F1–F8 | 58V ONLY 10A MAX | Keystone 3557-2 holder | One per leg, directly in front of its socket. Fit Low Profile MINI 58 V 10 A and nothing larger: the sockets are 15 A parts. |
| F9 | F9 2A 58V | Keystone 3557-2 holder | Pi branch, between the BAT+ and BAT− pads. Low Profile MINI 58 V 2 A. |
| J12 | PI SW | JST VH 2-pin (B2P-VH-B) | The guarded Pi main switch, in series with the Pi feed. Not polarised. |
| J13 | PI, + | JST XH 2-pin (B2B-XH-A) | Pin 1 (square pad, marked +) to Spider HAT J1 pin 1. |
| D1 | BUS LED | green LED + R1 47 kΩ | "Motor bus live". Rear right, visible behind the battery. |

The silkscreen numbers carry no L or R, so the board works either way round: whichever block ends up on the robot's left serves L1–L4. The schematic and net names (LEG_L1 … LEG_R4) assume the fuse edge faces the head.

The + and − of each trunk pair are 18.5 mm apart, and all six trunk pads are behind the battery and clear of the centre rods. Use 10 AWG silicone wire and solder the leads on the bench, from the bottom, after F9's holder is in.

Only the battery pigtail (J9) gets a connector: an XT90 male, to mate with the pack's female XT90-S. Wire J10 and J11 straight to the switch and the clamp. A connector on either could accept the pack or a leg cable, which would bypass the anti-spark switch and the E-stop. If J11 has to unplug, use an XT60 and never an XT90.

## Before soldering the sockets

- **Part.** Amass XT30UPB-F (LCSC C108769), the vertical board-mount female, rated 15 A. The footprint is KiCad's library one (two 1.8 mm holes, 5.0 mm apart). Check one socket in the bare board before soldering all eight.
- **Polarity.** The socket fits either way round. + is the straight end of the housing, − the chamfered end, and the silkscreen outline shows the chamfer. The square pad is +, nearest the fuse. Meter every socket before the first power-up; the leg boards have no reverse-polarity protection.
- **Not for the actuators' plugs.** The leg boards use the 4-pin XT30(2+2). Before wiring, check with real parts that a leg-feed plug cannot be pushed into an actuator connector or the other way round.
- **Fuses.** The Keystone 3557-2 takes Low Profile MINI fuses and standard-size (ATO/ATC) blade fuses, including ordinary 32 V ones; regular MINI fuses do not fit. Fit only 58 V parts: Littelfuse 0891010.NXS (10 A) for the legs, 0891002.NXS for F9. With low-profile fuses the stack is about 10 mm tall (holder 7.4 mm), so the fuses can stay in while the board is fitted. Neighbouring fuses are about 6 mm apart: use a puller or pliers.

## Assembly

- Order: R1 and D1, J13, the nine fuse holders, J12, the sockets, then the three trunk pigtails.
- The fuse holders, sockets and trunk pads connect solidly to 2 oz pours. Use a hot iron with a wide chisel tip, and preheat if you can. The socket's + pin is the one nearest its fuse, and the chamfered − end is by the socket number. The silkscreen + marks sit just outside the housing and stay visible. The footprint's pin marking could not be checked against Amass's drawing: meter one real socket against its moulded + before soldering all eight. Solder each socket with a mating plug inserted, so the contacts stay aligned if the housing softens.
- On the bottom, each socket's + pad is 1.2 mm from its − pad and 0.6 mm from the ground plane. Inspect every socket for solder bridges.
- Plug and unplug leg cables only with the bus off. Check with a meter: the LED only shows that the bus is live, and a failed LED reads as safe. The bus can take tens of seconds to discharge.
- First power-up: use a current-limited supply. Nothing on the board protects against a reversed battery or bus lead.

## Mounting (see spider_powerboard_mechanical.pdf and the STEP files)

- Position: flat under the battery's tail end, parts up, top surface at robot Z = −8. Board origin (front-left corner) at robot X = −111, Y = +75; the long edge runs across the body and the fuse edge (called the front in the drawings) faces the head.
- Holes: M3 at (3, 3), (147, 3), (57, 4.5), (93, 4.5); M2.5 at (19.45, 43.4), (130.55, 43.4), measured in mm from the front-left corner. None are over the centre rods.
  - M3: head or washer up to 6 mm. The two at the front centre are under the battery.
  - M2.5: these sit between the sockets and hold the rows down when plugs are pulled. Use a low head up to 4.5 mm with no washer; a hip clamp is 2.6 mm behind each one.
  - No copper within 4.5 mm of the M3 holes or 3.5 mm of the M2.5 holes. Use insulating washers and standoffs.
- **Installing.** The board goes in between the upper and lower centre rods, which are 21.9 mm apart; a socket block with its joints is about 16 mm with XT30 sockets, so the board also passes between the rods. Withdrawing the upper centre rod still makes it easier. The board's rear edge sits exactly at the front faces of the rear hip clamps, so it cannot be lowered straight down: bring it in tilted, front edge low, or 1–2 mm forward and slide it back once it is below the clamps.
- **What the frame offers for a carrier** (checked against SpiderBody.step, 2026-12-11; see mount_check.png):
  - Front: the 6 mm cross rod at robot X = −102, Z = 0 is bare for 13 mm on each side (|Y| 61–74), 9 mm ahead of the board's front edge and 5 mm above its top. The M3 corner holes are 12 mm behind it. This is the place to clamp a bracket.
  - Centre: the lower centre rod runs under the board (top at Z = −17, 7.4 mm below the board, 3.4 mm below the joints). A clip-on saddle fits under board x = 71–79, between the BAT− and BUS− joints, so it must be an insulator.
  - Rear: nothing to fasten to. The rear cross rod is inside the hip clamps for its whole length. The clamp underside (Z = −5.5) overhangs the hip motor by only 3.5 mm, enough for a tab that stops the rear edge lifting, not for a support.
  - Cross connector 3: its outer wings are flat underneath at Z = −7 (|Y| 38–57), 1 mm above the board's top surface and 2 mm ahead of its edge, with no holes. A carrier cannot hang from them.
- **Carrier:** `powerboard_carrier_in_body.step` (drawing: carrier.png) is one printed frame, 151 × 61.5 × 37.5 mm, in the SpiderBody.step frame. It lowers straight down onto three rods: two hooks over the front cross rod and one clip over the lower centre rod, each locked by an M3 screw (3.4 mm clearance hole on one side, 2.8 mm pilot on the other). The board sits on six bosses 4.6 mm above the frame; pilots are 2.8 mm for M3 and 2.1 mm for M2.5. The two rear (M2.5) bosses are 9 mm wide blocks cut flat at the back to pass the hip clamps, which leaves only 0.55 mm of plastic behind the pilot: drive those screws gently, and if one strips, drill it through 2.7 mm and use a nut under the bar. Nearest frame part in place is 2.6 mm (cross connector 3); while lowering it passes the rear hip clamps with 1.0 mm. Battery, rear shell panels and upper centre rod must be out. Not printed or tested: check the rod slots (0.15–0.2 mm radial clearance) on a test print. The trunk leads must leave from the top of the board, because the rear bar runs under all six trunk pads, 0.6 mm below the 4 mm joint allowance.
- No pad sits over the centre rods (the nearest pad edge is 4 mm away), but the + joints are exposed underneath: keep the underside insulated from the carbon and the rods.
- `spider_powerboard_envelope_in_body.step` is in the SpiderBody.step frame. `fit_check.txt` lists the gap from each envelope to the nearest body part.
- The leg plugs go in from above. The envelope allows 35.5 mm above the board for socket, plug and cable bend (estimate; it was 46 mm with XT60). Check with real parts.
- A rear leg yawed 35–40° forward reaches the board's end. The frame's own limit for the rear legs is about 24° forward, which leaves 15 mm. Keep leg cables inboard of |Y| = 75.

## Copper and ratings

- 0.6 mm clearance between all nets (IPC-2221 B2), enforced by the `.kicad_dru` rule. Positive pours stay 1.5 mm from the board edge.
- BUS+ trunk: a band along the front edge, 21 mm deep across the centre, fed from the BUS+ pad at the rear right. Each leg has its own island from fuse to socket.
- The main fuse is 25 A (Littelfuse 0999025.ZXN), chosen for the regen clamp; the copper is sized for 40 A at 2 oz. The measured load is 4.9 A average and 12–13 A at the 99th percentile for the whole robot.
- A dead short on one leg will probably trip the BMS or the anti-spark switch before the leg fuse blows, which also drops the Pi. The leg fuses protect against overloads of roughly 15–150 A. Bench-test a leg short before relying on either.

## Ordering

Upload `spider_powerboard_gerbers.zip` to JLCPCB: 2 layers, 1.6 mm, **2 oz outer copper**, any colour, no assembly. `BOM.csv` lists the parts on the board and `BOM_mating_parts.csv` the fuses, plugs, wire and off-board parts, including the ones not chosen yet.

## Not yet checked

- A real XT30UPB-F and a real Keystone 3557-2 in the bare board. The 3557-2 footprint follows Keystone's sheet (4 flat pins on 13.5 × 3.4 mm, centred on the body; 1.8 mm holes).
- The XT30UPB-F's height above the board and the mated plug height. 10.5 mm is assumed; a distributor lists 11.4 mm overall with 3.0 mm tails, which would make it about 8.4 mm seated and about 33–35 mm with plug and cable bend.
- How deep a low-profile fuse seats in the holder (the 10.5 mm envelope is an estimate; it may sit lower and be harder to grip).
- Whether 10 A leg fuses survive the hardest moves (jumps, a stalled leg). If one blows in normal use, find out why before changing anything: a 15 A fuse would leave the XT30 socket with no margin.
- Which anti-spark switch and regen clamp, and where they mount.
- An inline main-fuse holder rated for 58 V.
- That the HAT has a damping capacitor and clamp at J1 for hot-switching 50 V.

## Changes

v1.0, from v0.7 (silkscreen only; copper, holes and parts unchanged):

- All warnings are on the top: "PLUG LEGS ONLY WITH THE BUS OFF", "BAT+ IS LIVE WHEN THE PACK IS CONNECTED", "SWITCH THE + LEAD ONLY". The bottom keeps the name, version, "2 OZ COPPER", pad names and socket + / − marks.
- Removed "FRONT" and the "LEG SOCKETS: + IS THE END NEAR THE FUSE" note (each socket has its own + mark).
- Numbered v1.0 as the first version to be ordered.

v0.7, from v0.6 (after the v0.6 review):

- Silkscreen reads "58V ONLY 10A MAX" (was 15A MAX): a 15 A fuse leaves no margin on a 15 A XT30 socket.
- One + mark per socket (the extra one beside it is gone). Nothing else on the board changed.

v0.6 documents revised after review (2026-12-12; board files unchanged):

- Parts list: leg wire is 16 AWG (one line still said 14 AWG); XT30UPB-F LCSC number added to the BOM.
- README: hole count, + mark visibility, install note about the rear hip clamps, trunk pads over the carrier's rear bar.
- Carrier: rear M2.5 bosses widened from 5.5 mm round to 9 mm blocks.

v0.6, from v0.5:

- Leg sockets are Amass XT30UPB-F (were cable-type XT60-F in 4.8 mm holes). The + pin stays where it was; the − pin moved 2.2 mm forward. Leg cables become 16 AWG with XT30U-M plugs.
- Board outline, mounting holes, fuses and trunk pads are unchanged, so the carrier still fits.

v0.5, from v0.4:

- Leg fuses are 10 A (0891010.NXS); silkscreen reads "58V ONLY 15A MAX". Main fuse is 25 A (0999025.ZXN). No copper changed.
- Sockets are labelled 1–4 in each block, without L and R, so the board can be fitted either way round.
- Mounting section rewritten from a check against the body STEP.

v0.4, from v0.3 (second review):

- F9 moved 1.5 mm away from the BAT− pad; the Pi-feed track is 0.7 mm wide where it passes between the BAT− and ASW− pads.
- Rear hold-down holes are M2.5 (were M3); fuse-holder holes 1.8 mm; "F9 2A 58V" label moved to F9; "LIVE" at the BAT+ pads; "SWITCH THE + LEAD ONLY" also on the bottom.
- Schematic names the right holder, fuses and footprints; the board's own footprints ship as `kicad/spider.pretty`; the build stops if DRC fails.
- Parts list: one connector only in the trunk (XT90 male on J9), M2.5 hardware, 10 AWG trunk wire.
- README: install, mounting, grounding and power-up sections rewritten.

v0.3, from v0.2:

- Fuse holders are Keystone 3557-2 (were 3568), for Littelfuse Low Profile MINI 58 V fuses: 0891015.NXS and 0891002.NXS. The fuse rows, BUS+ band and leg islands moved to suit the longer holder.
- Corner holes moved to (3, 3) and (147, 3).

v0.2, from v0.1:

- BAT− and BUS− are one ground plane (were separate zones).
- All trunk pads moved behind the battery and off the centre rods; + and − now 18.5 mm apart (were 11 mm).
- Legs renamed L1–L4 and R1–R4, front to rear (were L1 L3 L5 L7 / R8 R6 R4 R2).
- XT60 holes 4.8 mm (were 4.5 mm).
- Six mounting holes, two of them between the sockets; none over the rods; larger copper keepouts.
- F9 moved behind the battery so the fuse can be pulled with the battery in.
- "SW" pads renamed ASW; "SWITCH" renamed PI SW.
- Bus LED moved to the rear right, where it can be seen.
- Silkscreen text 1.0 mm or larger.
- Via 1.2 / 0.6 mm; positive pours 1.5 mm from the edge; Gerber zip without drill maps.

## Rebuilding

`generator/build.sh [SpiderBody.step]` runs `build_pcb.py` → `fill_drc.py` → `gen_sch.py` → `verify_sch.py` → `make_fab.py` (KiCad 7 Python), then `make_mech.py` (needs `cadquery-ocp`; the STEP path enables the fit check) and `make_wiring.py`. `make_fab.py` clears the fab folder, so edit this README in `generator/README_fab.md`.
