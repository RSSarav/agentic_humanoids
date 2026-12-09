# Scripted hand skill: grasp types for the Inspire hands

The hand closes on an object under script control, with a grasp type chosen for the object. The body does not move:
a motion step, or a person, brings the hand to the object or the object to the hand. The planning agent calls it as
two skills, `close_hand` and `open_hand`, so a plan can be "run a reach or pick motion, then close the hand"; it also
works alone when the body-motion pipeline (DreamControl reference tracked by SONIC) cannot be used.

| Part | File |
|---|---|
| Grasp library (every number) | `configs/real/hand_grasps.yaml` |
| Loader, selection, export | `src/agentic_humanoids/real/grasp_library.py` |
| Robot-side skill (standard library, Python 3.8+) | `scripts/real/robot/hand_skill.py`, next to `inspire_hand.py` |
| The two agent skills, the hand step, the schedule merge | `src/agentic_humanoids/real/hand_skill_plan.py` |

Nothing calls it yet: the agent, the executor and `g1_task.sh` are not wired to it. Hand bring-up, calibration and the
measurements this builds on: [inspire_hands.md](inspire_hands.md).

## Grasp types

Joints: pinky, ring, middle, index, thumb bend, thumb rotation; 1000 = open. `tried` = the staging has run on the real
hands; `guess` = no number in the row has been tried on a real hand.

| Type | Use it for | Hands | Pre-shape | Closes, in order | Held when contact on | Width (m) | Status |
|---|---|---|---|---|---|---|---|
| `power` | Handles and bars the fingers wrap around, thumb over them; blocks too big for a tripod | one | open | four fingers to 0; thumb rotation to 0; thumb bend to 0 | a finger and a thumb joint | 0.02-0.09 | tried |
| `hook` | Bars, straps and loops carried on the four fingers; the thumb stays out | one | open | four fingers to 0 | two fingers | 0.015-0.12 | guess |
| `pinch` | Small cubes up to 3 cm: thumb tip against index tip | one | open, thumb across the palm | index and thumb bend to 400 | index and thumb bend | 0.005-0.03 | guess |
| `tripod` | Cubes of 3 to 6 cm: thumb against index and middle | one | open, thumb across the palm | middle, index and thumb bend to 400 | index or middle, and thumb bend | 0.02-0.06 | guess |
| `clamp` | Flat or wide objects held between both hands; the arms squeeze | both | fingers at 900, thumbs out | nothing: waits up to 10 s for contact | two fingers, on each hand | 0.08-0.40 | guess |
| release | Letting go | any | | every joint to 1000 | | | open pose measured |

`power`, as tried: one run per hand on a 3D-printed T-handle, closing to fixed angles, not with the contact stop. Both
hands kept the handle; the pinky closed past it and the thumb wrap was partial. Every width range is a guess.

## Which type for which object

`select_grasp(class_name, extents_m, both_hands)` returns a type and the rule that chose it, or an error saying why
none fits (`NEEDS_BOTH_HANDS`, `NO_GRASP_FITS`, `BAD_EXTENTS`). With the extents sorted `s <= m <= l`:

1. Shape: the class's entry in `selection.class_shape` (handle, bar, rod: bar; strap, bag: loop; cube: block; tray,
   book: wide). Any other class: bar if `l` is at least 2.5 times `m`, else wide if `m >= 0.12` m, else block.
2. Grip width: one hand closes around `m` for a bar or loop and across `s` for a block; two hands press across `m`.
3. The first type in the shape's list whose width range holds the grip width wins:
   block `pinch, tripod, power, clamp`; bar `power, hook, clamp`; loop `hook`; wide `clamp`.

```bash
python -m agentic_humanoids.real.grasp_library select --class cube --extents 0.05 0.05 0.05
```
```
tripod (one hand): class 'cube' is a block; grip width 0.050 m (smallest extent); tripod is the first of [pinch, tripod, power, clamp] that fits
```

## Calling it

On the robot, in one folder: `inspire_hand.py`, `hand_skill.py` and the exported library. Export after every change to
the YAML:
```bash
python -m agentic_humanoids.real.grasp_library export --out hand_grasps.json
```
Zero the force sensors first with nothing in the hands (`scripts/real/hand_task.sh calibrate`). Then:
```bash
python3 hand_skill.py list
python3 hand_skill.py grasp --type pinch --hand right
python3 hand_skill.py grasp --type clamp --hand both
python3 hand_skill.py release --hand both
python3 hand_skill.py preshape --type pinch --hand right
```
* `grasp` opens the hand (skipped when it is already in the pre-shape), moves to the pre-shape, then closes stage by
  stage. Have the object in place before confirming.
* `--hand left|right|both` takes the addresses from `--config gripper.json`, else Unitree's Ethernet defaults;
  `--hand right=tcp:IP[:PORT]` (or `serial:PORT`, `rtu:PORT`) gives one directly.
* `--grasps FILE` (default `hand_grasps.json` beside the script), `--result FILE`, `--set KEY=VALUE` (one of the
  library's `defaults`, for example `--set contact_force=200`), `--wait S` (clamp), `--yes`.
* `grasp`, `release` and `preshape` ask for `yes` before moving; without a terminal they refuse unless `--yes`.
* Exit code 0: every hand asked for ended `HELD` (grasp), `OPEN` (release) or `PRESHAPED`. 1: it ran and one did
  not. 2: refused or failed (`error` in the result).

How a close stops:
* A closing joint is commanded to its measured angle when its fingertip force first reads `contact_force` (150). The
  hand's own force limit does not do this: at limit 500 a finger read 3505.
* A joint that stops moving short of its goal without that force (`blocked`), or is still moving after 4 s
  (`timeout`), is stopped the same way and is not a contact. So is a closing joint that reaches its goal.
* A contact counts when it is more than `tol` (30) short of the goal. The type's rule turns contacts into `HELD`.
* A joint about to close that already reads `idle_force_max` (100) stops the grasp: calibrate.
* A hand that is `NOT_HELD` stays as it closed; `release` opens it.
* `clamp` moves nothing after the pre-shape: it reads the fingertip forces while the arms press.

## As skills the agent calls

`hand_skills()` lists both, registry style: id, one-line description, aliases, parameters (a JSON-schema object) and
when to choose.

| Skill | Aliases | Parameters |
|---|---|---|
| `close_hand` | close, grip, grasp, squeeze, hold, clamp | `hand`, `grasp` |
| `open_hand` | open, release, let go, drop | `hand` |

* `hand`: `left`, `right` or `both`. Default: the arm the preceding motion step used, else right. A two-hand grasp
  type always uses both.
* `grasp`: a type from the table above. Default: `select_grasp` on the grounded object when the step names one, else
  `power`. If no type fits the object the step is an error with the reason; naming a type overrides the choice.
* Choose them when the hands are mounted and either the instruction asks for the hand action itself, or the step
  follows a motion step that brings the hand to the object.

`build_hand_step(skill_id, hand=, grasp=, when=, motion_arm=, object_class=, extents_m=, ...)` returns the hand step:
action, hands, grasp type and why, `tried_on_real_hand`, and one of two timings chosen by `when`:

* `when: "now"`, a standalone step: `command` is the robot command, for example
  `python3 ah_tools/hand_skill.py grasp --type pinch --hand right --grasps ah_tools/hand_grasps.json --config ah_tools/gripper.json --result ah_tools/hand_result.json`.
* `when: "at_contact"`, attached to the preceding motion step: no command. `add_to_schedule(schedule, step, t_s=,
  frame=)` returns that step's `hand_schedule.json` content with the action added at the contact time:
  ```json
  {"t_s": 3.2, "frame": 160, "hand": "right", "action": "grasp", "grasp": "pinch"}
  ```
  The action name stays `grasp` (or `release`); `"grasp"` names the type. A hand that is to grasp and has no `before`
  entry gets `{"hand", "action": "open"}`. `inspire_hand.py track --track` reads the result as it is. With
  `--grasps hand_grasps.json` it reads the `"grasp"` key and runs that type with the code of `hand_skill.py`; without
  it every grasp is its own fingers-then-thumb close (`docs/inspire_hands.md`, section 6).

## In a plan

With `gripper.enabled` and `gripper.hand_skills` (`configs/real/g1_real.yaml`) the real agent is offered both skills
next to the press, the pick and the walk (`real.hand_step`). A step needs an `object_id` like every other step.

| Plan | What the hand step becomes |
|---|---|
| `close_hand` alone | `now`: the hand closes where it is; the plan is ready without a reference motion |
| `pick_stand`, then `close_hand` | `at_contact`: the grasp replaces the pick's own in `step<k>/hand_schedule.json`, at the pick's grasp frame. `track --grasps` runs that type: the hand pre-shapes when the tool starts, travels pre-shaped and closes at the grasp frame; a two-hand type scheduled for both hands at that frame runs on both at once |
| `pick_stand`, then `open_hand` | `now`: the hand lets go once the motion has finished |
| `press_button_stand`, then `close_hand` | refused (`NO_GRASP_MOTION`): the press brings a closed fist to the box |
| `pick_stand`, then `close_hand` with the other hand | refused (`HAND_NOT_AT_OBJECT`) |

Hand and grasp type come from `hand=<left|right|both> grasp=<type>` in the agent step's `rationale` (the LLM agent is
told to write it there), else from "left hand" / "right hand" / "both hands" and a grasp type name in the instruction,
else from the arm of the motion step and `select_grasp` on the object.

`summary.json` gets `hand_steps`, one entry per hand step: `step`, `file` (`step<k>/hand.json`, the full record),
`when`, `skill_id`, `hands`, `grasp_type`, `why`, and either `command` (`now`: the `hand_skill.py` arguments, for
example `grasp --type tripod --hand right`) or `merged_into` and `contact_t_s` (`at_contact`).

The keyword agent plans one step, so "pick up the box" gives `pick_stand` alone, which closes with its own grasp.
The two-step plans need the LLM agent.

## Two-hand pick (`clamp` on both hands)

`pick_stand` plans a two-hand variant (`real.pick_bimanual`, plan key `"variant": "two_hand"`) when
`pick_bimanual.enabled` and the object is at least `pick_bimanual.min_width_m` (0.18 m) wide across the robot. It is a
variant, not a skill of its own: the agent does not know widths, and the step folder, `summary.json` and the sim gate
stay as for a one-hand pick. Narrower objects go to the one-hand pick as before, refusals included.

Both hands stay open as paddles, palms facing, fingers forward, thumbs above the box's top edge. The arms come up
beside the body in front of the table edge, go forward beside the box, close sideways onto its two side faces, hold
still (`dwell_s`), lift `lift_m`, hold, set the box back down where it stood, let go and return the way they came.
The motion must end in the stance it started in, and a box cannot be held between the hands there, so nothing is held
at the end. Legs, pelvis and waist do not move.

* **Squeeze**: SONIC tracks joint positions, there is no force control. The reference puts each pad plane
  `squeeze_depth_m` (0.04 m) inside the face it presses on. With every arm joint taken as a spring of the deploy's
  position gain (14.25 and 16.78 N m/rad) that is 1.4 to 6.8 N per hand over the sweep below (1.9 to 3.2 N for the
  sample plan), which holds 0.20 to 0.33 kg at a friction coefficient of 0.5. The plan records it under `squeeze`. It
  is an estimate from gains: the policy sets the joint targets itself, the sim gate allows 0.05 m of hand error (one
  press missed by 0.060 m), more than the squeeze depth, and nothing on the robot measures this force.
* **Refused**: narrower than `min_width_m` or wider than `max_width_m`, turned more than `max_yaw_deg`, too low
  (shorter than 0.09 m on the table: the hand must clear the table and keep `top_margin_m` of face above the pad
  point), out of reach (a frame misses its pose by more than `ik_pos_tol_m` / `ik_rot_tol_deg`), or any failed check.
  Too heavy cannot be known: nothing weighs the box.
* **Checks**: those of a pick with both hands' envelopes over the table, plus contact points, palm tilt, constant
  distance between the hands from the grasp to the set-down, the gap to the faces while the fingers come in, and the
  box's bottom above the table while it is lifted.
* **Schedule**: both hands `open` before the motion; `grasp` with `"grasp": "clamp"` on both at the contact;
  `release` on both when the box is down (`pick_bimanual.release`). `hand_actions: false` leaves the timed actions out.
  ```json
  {"version": 1, "motion": "pick_stand", "fps": 50, "frames": 1715, "duration_s": 34.3, "arm": "both",
   "before": [{"hand": "left", "action": "open"}, {"hand": "right", "action": "open"}],
   "actions": [{"t_s": 11.04, "frame": 552, "hand": "left", "action": "grasp", "grasp": "clamp"},
               {"t_s": 11.04, "frame": 552, "hand": "right", "action": "grasp", "grasp": "clamp"},
               {"t_s": 20.5, "frame": 1025, "hand": "left", "action": "release"},
               {"t_s": 20.5, "frame": 1025, "hand": "right", "action": "release"}]}
  ```
* **Where it plans** (`scripts/real/sweep_pick_bimanual.py`; table 0.90 m, box 0.15 m deep and 0.20 m tall, centre
  0.06 m right, in front, 0.06 m left): 69 of its 75 cases pass every check, joint speed at most 1.63 rad/s. Widths
  0.18 to 0.28 m plan with the near face 0.38 to 0.50 m ahead of the feet, 0.34 m to 0.48 m, 0.40 m to 0.46 m.
  Nearer than 0.38 m the fingers are under the table in the controller's default pose. A centred 0.28 m box also
  plans on tables at 0.70 m (near face 0.38 to 0.42 m), 0.80 m (0.38 to 0.50 m) and 1.00 m (0.42 to 0.46 m). A walk
  before the pick does not aim for this range.
* **Motion source**: DreamControl's released two-hand clips are one squat pick for a 0.50 m platform, lifted with the
  legs (`scripts/real/measure_dc_bimanual.py`), and its one-hand clips swing the waist, so the arms are solved here
  frame by frame. DreamControl tracks its clip with its own Bimanual_Pick policy, trained with the box in the loop;
  that policy, not SONIC, is the route to a pick that reacts to the box.

Not verified, in the order to try on the robot:
1. `inspire_hand.py track` runs every `grasp` as its staged power close and does not read `"grasp"`: with today's
   tool the fingers would curl against the faces. Until it reads the key, plan with `hand_actions: false`.
2. The sim gate has not been run on this motion, and it looks at the right arm only (`api1.arm`).
3. The arms alone, no box, no table: self-collision is not checked anywhere, and the raised pose puts the elbows
   behind the body.
4. The distance between the pads at the dwell against the plan's `separation_m`: the squeeze exists only if the
   hands end closer together than the box is wide.
5. An empty cardboard box, then weight added: the real force, the friction, and whether the box slips or tilts.
6. Whether the pads read any force at a few newtons (`clamp`'s held rule), and where the thumb sits against the top
   edge (`thumb_below_top_m` and the pad offsets come from the URDF).

## Result (`--result`)

```json
{"format": "hand_result/1", "cmd": "grasp", "grasp_type": "pinch", "stamp": "YYYYmmdd_HHMMSS", "ok": true,
 "error": null,
 "hands": {"right": {
   "spec": "tcp:127.0.0.1:6000", "verdict": "HELD", "reason": null,
   "contact": ["index", "thumb_bend"], "peak_force": 250,
   "joints": {"index": {"stage": "pinch", "goal": 400, "command": 700, "angle": 700, "force": 250,
                        "peak_force": 250, "stop": "contact", "contact": true, "contact_angle": 700,
                        "status": 2, "error": "-"}},
   "stages": [{"name": "open", "joints": ["pinky", "ring", "middle", "index", "thumb_bend", "thumb_rot"], "seconds": 0.0},
              {"name": "preshape", "joints": ["pinky", "ring", "middle", "index", "thumb_bend", "thumb_rot"], "seconds": 0.22},
              {"name": "pinch", "joints": ["index", "thumb_bend"], "seconds": 0.07}]}}}
```
(From the fake hand; `joints` has all six.) `verdict`: `HELD` / `NOT_HELD`, `OPEN` / `NOT_OPEN`, `PRESHAPED` /
`NOT_PRESHAPED`. `stop`: `goal`, `contact`, `blocked`, `timeout`. `reason` says why a hand failed. `error`:
`{"code", "message"}` with code `UNKNOWN_GRASP`, `BAD_REQUEST`, `LIBRARY_INVALID`, `NOT_CONFIRMED`, `HAND_ERROR` or
`INTERRUPTED`; then `hands` may be empty. The file is written whole and renamed into place.

## First trials on a real hand

1. `grasp --type pinch` and `--type tripod` on an empty hand must end `NOT_HELD`. If the index or middle meets the
   thumb first, the result gives the angle: set that stage's goals just above it in the YAML and export again.
2. `grasp --type power` on the T-handle: the first run of the contact stop on a real hand. Compare `peak_force` with
   the 524 to 3505 read when closing to fixed angles.
3. Then one object per type, with its width, and write the outcome into the YAML (`status`, `width_m`).

## Not verified

Run against the fake hand only (`tests/unit/test_hand_skill.py`, `tests/unit/test_grasp_library.py`):
* `hand_skill.py` has never commanded a real hand.
* The contact stop on a real hand: whether the force reads 150 in free motion, and the peak it reaches on an object.
* `hook`, `pinch`, `tripod`, `clamp`: every pose, goal and held rule.
* Where the index and middle meet the thumb with nothing between them. A pinch or tripod on an empty hand could read
  as `HELD` until the goals are set from trial 1.
* Whether an object pressed on a paddle (`clamp`) reads on the fingertip force sensors at all.
* Whether the thumb rotation joint reports a force when it meets an object.
* Every width range and every selection number; no object width has been measured in a hand.
* `idle_force_max` 100 and the `blocked` rule (five equal angle readings) on a real hand.
* A lift or carry with any grasp type.
* `hand_skill.py` under Python 3.8 (run with 3.11 and 3.14) and over the two RS-485 protocols.
* The agent calling `close_hand` / `open_hand`: no provider, validator or executor passes `hand` or `grasp` yet, and
  the agent's validator still requires an object for every step.
* A timed `grasp` with a type on a real hand: `track --grasps` has run them on the fake hand only
  (`tests/unit/test_inspire_hand.py`).
