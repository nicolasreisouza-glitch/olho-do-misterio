---
date: 2026-12-03T17:06:51.377Z
project: olho-do-misterio
session: eb64c27a
schema_version: 1
next_steps_count: 3
has_blockers: false
keywords: casa 3d, cura stl, arduino house, hinged roof, manifold3d
headline: Side task, unrelated to olho-do-misterio: 3D-printable single-storey L-shaped house (user reference image: dollhouse-sty
---

# Session Handoff Snapshot
> **Generated:** 12/3/2026, 5:06:51 PM

## 🎯 High-Level Objective
* **Goal:** Side task, unrelated to olho-do-misterio: 3D-printable single-storey L-shaped house (user reference image: dollhouse-style room) for Ultimaker Cura. Goal: house to host Arduino system — UNO in attic, wires routed down into room, roof opens/closes, every part ≤19x19 cm to fit printer, support-free prints.

## 📌 Current State & Next Steps
* **Status:** Done: all 4 STLs delivered to user, valid manifolds, single body each. Remaining: user feedback after real print (tolerances untested on hardware).
* **Next Action:** Await user print feedback: hinge pin/door pin hole tolerances (holes 2.3mm hinge, 3.0mm door), deck fit clearance 0.4mm

### Remaining Queue
- [ ] Offer variants: Arduino Nano/ESP32 standoffs, servo mount to open door or roof, interior walls/rooms, sensor holes
- [ ] If editing: run python3 casa_arduino.py in scratchpad casa/ — prints collision checks; render with render4.py / render_porta.py

## 🛠️ Modified Files Delta
* /tmp/claude-0/s/424965368191/scratchpad/casa/casa_arduino.py: main generator (walls, deck, hinged roof, door, collision checks)
* /tmp/claude-0/s/424965368191/scratchpad/casa/render4.py, render_porta.py: z-buffer preview renderers
* /tmp/claude-0/s/424965368191/scratchpad/casa/casa.py, casa_l.py: superseded earlier versions

## 🚫 Failed Approaches (DO NOT RETRY)
* Approach: first single-piece cottage casa.py with chimney → Result: user wanted reference-image L layout, roof separate, one storey → Lesson: ask/match reference before detailing
* Approach: painter's-algorithm PIL preview → Result: sorting artifacts (Arduino showing through roof) → Lesson: use z-buffer rasterizer render4.py
* Approach: manifold3d CrossSection with clockwise polygons → Result: empty/InvalidConstruction → Lesson: always orient CCW via ccw helper
* Approach: 100x85 house with 45° roof → Result: Arduino UNO + dupont wires would not fit attic → Lesson: scaled to 150x130, deck lowered inside walls

## 🙋 User Contribution (human-authored)
Supplied reference image of L-shaped room; specified roof as separate part, single storey; required Arduino inside roof with wire passage, roof that opens/closes, max 19x19 cm parts; asked for a door.

## 🙋 User Decisions (made by the human)
- **Roof separate from walls, single storey**
  - Reason: match reference image layout
  - Rejected: one-piece cottage, staircase/second floor
- **Arduino housed in roof space, roof must open and close, parts max 19x19 cm**
  - Reason: Arduino project and printer bed size

## Summary
Built parametric CSG generator in Python (manifold3d, pip-installed with trimesh). Outputs in scratchpad /tmp/claude-0/s/424965368191/scratchpad/casa/: 1_paredes.stl (162x132x88), 2_forro.stl (143x123x7.5), 3_telhado.stl (166x138x51), 4_porta.stl (23x53x4.3). Design: L plan main 150x90 + left wing 60x130, walls 80 tall/3.2 thick/2.5 floor with plank grooves; windows with mullions, glazed side door right wall, front door separate leaf on top/bottom pivot pins (lift 2mm to install; inward >100°, outward ~85° stop). Attic deck rests on 45° stepped corbel at z=60 — reason: ceiling cannot be printed bridged on walls; holds UNO via 4 M3 standoffs (USB facing -x), wire slots beside headers, 14mm cable hole, 5x 5mm LED holes, USB cable notch in left wall top. Roof: 45° L cross-gable with tile sawtooth, hollow, locating pocket over wall-top lip; hinged on right side, axis outside eave (x=158,z=84) so all roof material rotates upward — reason: axis inside eave made eave swing into wall; pin = 1.75mm filament through alternating knuckles; lip removed on hinge wall. Collisions verified 0 via boolean intersection (roof 0–100°, door -85..+100°, UNO ghost volume vs closed roof). Previews via render4.py z-buffer (preview_arduino.png, porta.png). Nothing committed to repo (scratch files only).

---
*A short hint surfaces on session start; full context loads only if your next prompt matches a keyword above, or via manual `/handoff-resume`. The same record is available as a sibling `.json` file for external tools.*