# Clutchwork

You have the file for a Technic model, and on screen it just sits there. Clutchwork reads that LDraw file,
works out what can move, and lets you run it. Turn the crank and watch the pistons. Drive the motor. Pick up a
lever and drag it.

It doesn't get every set right. The score against LEGO's own instruction books is below, under "Does it move like
the real set?", misses included.

Everything runs on your own computer: the app listens only on this computer, your models are never sent anywhere,
and there is no account.

## Install (Windows)

Download `Clutchwork-Setup.exe` from the Releases page and run it (no administrator needed). It adds Clutchwork to
the Start menu and the desktop, and opens .ldr, .mpd and Studio .io files on a double-click. The first time it starts without an
LDraw parts library it says what that is and asks before downloading it once (about 137 MB, from library.ldraw.org,
shared by the LDraw community under CC BY 4.0). It closes itself ten minutes after the last Clutchwork page is
closed. The sets that come with it are from the LDraw Official Model Repository, each keeping its author's credit
(`packaging/CREDITS.txt`).

## Run from source (Windows, macOS, Linux)

Needs Python 3.12 or newer and the LDraw parts library at `~/LDraw/ldraw` (or set `LDRAW_LIBRARY` to its folder;
get it from https://library.ldraw.org/library/updates/complete.zip).

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt        (macOS/Linux: .venv/bin/python)
    .venv\Scripts\python -m clutchwork.server models

then open http://127.0.0.1:8765/ . Pass any folders of your own models after `models`.

## Using it

The first screen offers a few models worth trying and the ones you opened before. Find a model by typing part of
its number or name. Pick what to drive from the **Mechanism** list (search it, open a group, or press the target
button on a row to light up where it is), then press **Start** in the bar under the view. That bar is always on
screen: Start and Stop, speed with presets (1 to 60 rpm), Forward or Reverse, the position box and slider for
turning it by hand, and Reset. To open your own file, press "Open a file" or drop it on the page; a copy is kept in
`~/.clutchwork/opened`, and **Reload saved copy** re-reads that copy, not the original, so open the file again to
pick up changes.

Grab any part that is not the frame and drag it: Clutchwork turns whichever joint moves that spot the way you drag
(a piston drives its crank, a blade turns its rotor), and it stays where you let go. **Copy link** makes a link that
reopens the model on this computer with the same drive, speed or position and view. **On the floor** (offered when
three or more tyres touch one lowest plane, or a walker's feet do) stands the model on a floor: turning its wheels
rolls it, steered wheels turn it, and the page says when the wheels fight each other.

The view bar has camera angles (keys 1 to 7), Fit all, Focus (the lit-up part), a flat view with no perspective,
and full screen. **Diagnostics** opens a side drawer with the numbers, loose parts, parts passing through each
other and joints. Under View: Normal, Mechanism (fades what stays still while it runs) or Isolate (hides what stays
still). **Stop at blocks** halts the mechanism where one solid part would run into another; turn the other way to
back out, or switch it off to drive through. **Show parts hitting each other** boxes parts that pass through each other while it runs;
switch it off to hide the boxes and skip that check, which makes big models run lighter. A model is drawn as soon as its parts are read, and can be turned and zoomed while the app works out how it
moves; Start switches on when that is done. While a model opens the page names the step the app is on and has a
Cancel button. If a heavy model turns slower than the speed you asked for, the bar says so.

## How it works
- In the viewer: drives are listed by what they are (turntables, actuators, chain wheels and gear shafts first), and
  only ones that can turn are offered. Speed, the buttons and the hand slider show what the mechanism is really doing.
  The still parts fade only once something moves (unless Show active mechanism holds it). Clicking a part says why it
  moves or not, offers drives to try, and can find, light up what it connects to, or show it alone.
  While a model is opening you can pick another or press Cancel, and the one being built is given up (`cancel.py`,
  `POST /api/cancel`; the stage names come from `State._load`). `names.py` writes
  the readable names; each joint keeps its part-number label for the tools.
- `ldraw.py` reads models (.ldr and multi-part .mpd) and the parts library: geometry, pin/axle holes, studs.
- `assemble.py` groups parts into rigid units and finds hinges, sliders and gear meshes. Parts are recognised from
  the library's own descriptions, not part-number lists, so parts nobody listed still work (the few exceptions, such as
  hose ends, are named in the code). Rules: a pin always turns (friction
  only resists), an axle grips cross holes and turns in round holes, several pins through one mount lock it, a part
  with no recognised link is fixed to whatever it touches. A whole group cut off from the frame rides on what it
  touches most, and the app lists it as a guess. Technic bricks with nothing but a gear shaft through them are one
  with the other bearings of that shaft, since a file often leaves out what ties a chassis together.
- Also recognised: ball joints, universal joints, turntables, steering sockets, pins moulded into a part, engine
  pistons sliding in cylinders with their connecting rods on the crankshaft, worm gears, custom parts a model file carries
  inside itself, and pre-assembled library shortcuts (split into their separate pieces).
- Rack and pinion: a gear whose pitch circle touches a rack's teeth drives it, measured against the unit holding the
  gear's axle; the rack stays on its teeth and steering-arm pins slide in their slots. These joints are named
  "Rack drive" in the Drive list. A worm can also drive a rack one tooth per turn. A rack that cannot run in a
  build is released so it does not jam the gears.
  Tyres stay on the wheel they are centred on.
- Knob wheels turn each other one to one, side by side (axles 2 studs apart) or at right angles. They engage only
  other knob wheels: no test set places one against a toothed gear or a rack.
- Crown gears: a straight, double bevel or single bevel gear lying across a crown meshes when their axles cross
  and its teeth dip into the crown's. The single bevel's tooth shape determines where it can mesh. A crown pair
  that cannot turn from either side in a build is released.
- Turntables and gear rings (`rings.py`): teeth are found from the part's shape (28, 56 and 60 tooth halves on the
  outside, quarter rings on the inside). A straight gear, a worm, or a 12 tooth bevel standing sideways on the rim
  swings the top at the tooth ratio ("Turntable" or "Gear ring" in the Drive list); a quarter ring stops at the end of its
  teeth. When the frame sits on top of a driven turntable, the bottom is held still instead, so the top swings.
- Differentials: the teeth round the outside (one ring or two) mesh like any gear, a separate ring gear or crown
  wheel is fixed to its casing, and left plus right speed always equals twice the housing speed, with or without the
  small gears inside. When nothing else decides, the three turn together. The side panel shows the three speeds, has
  "Drive it", and can hold either side.
- Wheel joints: a ball with driving pins (axle driver, constant velocity joint) passes its spin into the slotted
  joint half or wheel hub it sits in, at an angle, as two square hinges, and a driven hub turns in its bearing.
  Hubs a model file draws as its own unnamed part are not recognised.
- With Stop at blocks on, a drive or air cylinder halts where two rigid parts would cross deeper than the play
  measured in built models, and names them. Flexible parts and parts that already overlap as built never stop it.
  With it off, a drive carries on. Either way the view boxes in
  red every pair of parts passing through each other, naming them. Hoses and tracks, parts that only spin in place,
  gear teeth in mesh and the pieces of a universal joint are never boxed. A linkage that cannot close still stops a
  drive. When a model opens, a drive that moves without hitting anything is still preferred. After a sweep uses
  its first 15 seconds in either direction, the viewer shows the span checked so far and finishes the sweep in the
  background. The range updates when the full check finishes.
- Air cylinders (`pneumatics.py`): barrel and caps make one solid piece, piston and seal another, and the piston
  slides as far as the library's retracted and extended drawings of that cylinder show (a cylinder drawn only one way
  gets end stops estimated from the parts' shapes), carrying whatever is pinned to it. A hose end seated on a nipple is followed through tubes, T-pieces and hose connectors; a
  line that reaches another valve or a pump brings air in, any other line goes out, so a valve controls the cylinders
  its outgoing lines reach. A cylinder no hose joins to a valve gets its own In and Out buttons, and the panel says so.
  A pump turned by the mechanism slides with it; a hand pump stays solid. There is no air pressure: a cylinder moves
  until its end stop, until the linkage cannot follow or, with Stop at blocks on, until parts are in the way, then holds
  its place.
- Hoses are drawn but stay still and block nothing. Air lines and hose segments join nothing either.
- Shock absorbers and springs (`shocks.py`): each shock is two halves that slide on each other and rest where they
  were built, with travel read from the library's own extended and compressed drawings. Drag a sprung wheel or arm,
  or hold **Hold to press down**, and the shock shortens and its spring squashes; letting go returns exactly to the
  start. Springs a model file carries inside itself are drawn. A suspension arm is not picked as the default drive.
- Chains and treads (`chains.py`): links that sit in a closed loop crawl along the path through their own joints,
  driven by the sprockets or gears they run on, which then turn in step by tooth count (listed as "Chain wheel" in
  the Drive list). How far one tooth carries the chain comes from the spacing of the links. A link's place depends only on how far the loop has advanced, so it cannot drift. Parts pinned
  through a link travel with it, and a rubber tread drawn in segments bends to the path. A two-sprocket loop
  follows a swing when its sprockets stay parallel and the same distance apart. A loop that is not closed
  in the file, or that no wheel touches, stays still and the app says why.
- Gear shifting: a clutch gear (and any gear with only a round hole) turns freely on its axle. A driving ring turns
  with its ridged joiner or axle and slides half a stud to each side; where it reaches the clutch face of a gear, the
  app locks that gear to the shaft. **Gear shift** in the panel has one row of positions per ring, and turning the
  model's own changeover lever or rotary catch moves the ring too. A slip clutch drives its centre until something blocks the way,
  then lets the drive run on while everything past the clutch stands still.
- Linear actuators (the 4, 8 and 12 long ones): turning the screw's gear or axle slides the piston, and it stops
  at both ends of its travel. Pins in the barrel and the piston's eye carry whatever is attached, and the
  actuator tilts on its mounts. These joints are named "Linear actuator" in the Drive list. The ends come from the
  library's own contracted and extended assemblies (3, 5 and 8 studs of travel). Input turns for the whole travel
  are 19.75, 26.5 and 43.75: LEGO publishes no figure, so these are hobbyists' hand counts reported on the
  Eurobricks forum (4 and 12 long) and by TechnicBRICKs (8 long; RobotShop says 26). Which way of turning
  extends the piston assumes a right-hand thread. The real clutch that lets the input slip at an end is not
  modelled: the drive stops there instead. A set opens on an actuator input that can really travel, when it has
  one. A gearbox with every gear engaged at once
  locks the actuators behind it. Turning something else can still drag a piston, which the real screw would not
  allow.
- Planetary wheel bearings of the type in 42099 turn their wheel once per 5.4 input turns. The Drive
  list names the input and wheel hinges. Duplo axles grip compatible cross holes and turn in Duplo round bores.
- A run of pneumatic tube segments with two recognised seats bends as their mounts move. The tubes stay out of
  the collision check.
- `physics.py` solves the mechanism geometrically (Gauss-Newton on loop and gear constraints, MuJoCo as the
  geometry engine), so it cannot jam or drift. The viewer opens a set on the control of the first confirmed
  answer-key function the engine really works, else on a main input that visibly moves something
  (`first_pick.py`; models past 2000 unknowns keep the pick below). The answer key and corrections are found by a
  file's contents (`packaging/model-sha256.json`), so a copy of a shipped set under any name is that set, and the
  installed app carries both. Without a key, and in `diagnose`, it opens on a motor's own joint or an actuator that can
  travel, else the hinge that moves the most; if that one hits something early or swings much of the model round, it
  looks for one that turns gears, a chain or several pieces in place. It sweeps the drive to find its range, and swings back and forth if it is not a full turn.
- Each model reports its own check: slider travel, drive range, and how closely every pin closes.

## Does it move like the real set?

Checked against our own answer key (`data/functions/`), written from LEGO's own building instructions: what each
function is, which part a hand turns, what must move and what must stay still. Nothing in it comes from any other
project. LEGO publishes instructions for 129 of the 160 sets; the 31 without books have empty files that say so.
578 functions are listed; a row counts only once a second reader has checked it against the book page and the
model file, and 477 are confirmed.
`tools/trace_drive.py <model> <part index>` helps a reader follow axles and gears without using the engine.
`python -m clutchwork.functions models` works each confirmed control in the engine and scores it.

For a turned control, a required part counts if it moves by the first blocking contact in either direction.
The checker names parts that move only beyond that point. Diagnostics lets you show the first hit in each direction
and highlights the pair at the measured drive angle.

Measured on 2026-12-04 (`data/functions/results/2026-12-04-trace-wave.json`), 468 confirmed functions the checker can
work: **232 work, 47 partly, 189 no** (9 more name no part in the file a hand could turn). Earlier scores are not
comparable: they covered fewer rows.

| Kind | Work | Partly | No |
|---|---|---|---|
| Steering | 54 | 7 | 29 |
| Linear actuators | 32 | 3 | 23 |
| Gear trains | 25 | 4 | 22 |
| Piston engines | 14 | 3 | 27 |
| Shock absorbers | 27 | 9 | 4 |
| Linkages | 19 | 5 | 13 |
| Other | 14 | 1 | 11 |
| Winches | 8 | 6 | 11 |
| Gear shifts | 6 | 5 | 13 |
| Turntables | 7 | 0 | 12 |
| Air cylinders | 12 | 0 | 7 |
| Chains and tracks | 8 | 3 | 7 |
| Racks | 1 | 1 | 10 |
| Differentials | 5 | 0 | 0 |

Every "no" and "partly" says why in the results file. The two commonest: "nothing it should move moved" (84
rows) and "turning it moves nothing else" (65 rows). The checker itself was mutation-tested: on 2026-12-03, with every sliding joint
made rigid the same rows scored 58 work instead of 98, and the 40 that stopped were steering racks, actuators,
engines and gear shifts.

Pressing a car down on its suspension is judged the way the real set behaves: the tyres stay on the ground and the
body goes down. The engine holds the frame still and lifts the wheels instead, so the checker measures a press from
the first tyre the row names, and a shock counts only if it really shortened. Before this, every shock absorber
scored "no" or "partly" for the wrong reason. Mutation-tested: the 16 confirmed press
rows score 13 work; with shocks never counted as compressed, 0 work; judged the old way, 0 work; restored, 13 again.

Mistakes in the LDraw set files: `tools/find_corrections.py` looks for a pin or axle running 3 to 6 LDU off the
hole it belongs in (real parts cannot sit like that). It proposed 35; a second reader confirmed 2 (in 42066)
against the instructions, and only those are applied, never to the file, with a line in the diagnostics drawer.

## Diagnosing a model

- In the app: **Part you clicked** (click any part: role, recognised holes, whether it moves, why it may be stuck)
  and **Not connected** (each loose piece, what it touches, why nothing attached, with a Show button that lights it
  up).
- From the command line, check every model in one or more folders (units, joints, loose units, drive range, pin
  closure):

      .venv\Scripts\python -m clutchwork.diagnose models "C:\path\to\other\models"

Not yet: some stalled racks, and following chain paths when the sprocket spacing changes or more than two sprockets
carry the loop. A part drawn slightly wrong in a model file can block a mechanism that works on the real set;
switch off Stop at blocks to drive past it.

## Contributing

Bug reports with the model file attached are the most useful thing anyone can send: see CONTRIBUTING.md. The answer
key in `data/functions/` is also open to contributions (how: `data/functions/DRAFTING.md`).

## Licence and credits

The code is under the licence in `LICENSE`. The set files in `models/omr/` keep their own licence (CCAL 2.0, each
author named at the top of the file) and the LDraw parts library is CC BY 4.0. Full credits: `packaging/CREDITS.txt`.

LEGO and Technic are trademarks of the LEGO Group, which does not sponsor, authorise or endorse this project. LDraw
is a trademark of the Estate of James Jessiman.
