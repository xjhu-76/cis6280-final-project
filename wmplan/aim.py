"""The project's planner layer on top of the sample-and-rank planner (project addition, Planning track).

With every option off (the default of the class itself) this is wmplan.batched.BatchedPlanner, which reproduces the
course baseline. The course agent's default, however, is the preset 'near' (PRESETS below; GoalPlanningAgent.FINAL in
assignment/training/planning/agent.py), and with it this layer does more than choose among the policy's samples. What
is executed then, by share of the 0.5 s blocks (150 validation episodes, ledger R078):

    63%  a plan sampled from the frozen policy and chosen with the frozen world model, unchanged;
     9%  such a plan with its wrist commands edited: the horizontal path shifted so that the fingers close at the box
         that the pictures show (and at a height that fits that box), or, at the tower, the sideways commands left out
         and the descent limited until the fingers have opened;
    28%  hand-written moves that use no plan: taking the open hand to the next box (when an episode begins, after every
         placement, after a grasp that held nothing), and, once the policy has carried a box to within 10 cm of the
         tower, lining the box up with the tower and lowering it to 1 cm above the tower's top.

The policy still decides when to descend, close, lift, carry, open and withdraw, and every finger command of a grasp
and of a release. Hand-written rules decide which box comes next, where exactly the hand closes, where the tower is
and how low a box is brought before the policy lets it go. Every rule is one option, described in AimPlanner's
docstring; notes/methods.md explains them in plain words with the evidence for each.

Inputs at test time: the camera picture of every 0.5 s (wmplan/see.py finds the boxes and the hand in it by colour),
the episode's first picture and its subgoal pictures (the tower's place is read from them), the agent's own executed
actions, and the plans drawn from the frozen policy. Nothing is read from the simulator, the sampler seed only seeds
the sampler, and the networks are untouched. Knowledge about the task that is written into the code, the same for
every scene: the robot's action law and limits, the hand's pose at the start of an episode, the two box heights, the
cameras' poses and the paints (wmplan/see.py), and six constants that describe how the policy's hand holds a box
(measured from the pictures and actions of 100 stored validation episodes, analysis/aim/calibrate.py). Some comments
quote statistics that were worked out offline to choose a threshold, a few of them with the simulator's records of
stored episodes; no such data is read at test time.

The oldest part of this layer, and the one the later rules build on, is the correction of a plan. The frozen policy
decides where the hand closes on a box and where it lets a box go from the camera picture alone, and all its samples
agree on that place to within a few millimetres, so choosing among samples cannot move it. When that place is a few
centimetres off, the grasp or the placement fails. The correction keeps the policy's plan (when to descend, close,
lift, lower, open; every finger command) and slides the wrist's horizontal path so that the hand closes or opens at a
better place:

    1. Keep track of the hand from the agent's OWN commands. An action is a change of the 25 position targets
       (3 wrist translations, 22 finger joints), so adding up the executed actions gives the targets exactly.
       "Closedness" c = how far the 22 finger targets are from their pose at the start of the episode (radians).
    2. After the usual choice of a candidate, read the chosen plan the same way: at which step do the fingers
       start to close (c rises above CLOSE) or to open (c falls below OPEN), and where is the wrist then?
    3. Ask where that event SHOULD happen (the "target"; see the options). If the plan's place is off by more than
       a threshold and less than a maximum, add the difference to the plan's wrist commands (spread over the next
       second, before the hand is low), and execute this one plan without replanning until the fingers have
       finished closing or opening. Replanning in between would let the policy steer back to its own place.


Targets (the options):
    aim_release='memory'   the wrist place where this episode's first carried box was let go. Later boxes belong
                           on top of it, so they should be let go at the same wrist place.
    aim_grasp='readout'    the place where the reference hand was when it took a box, decoded from the subgoal
                           pictures with a linear map from the frozen encoder's latent to the wrist target
                           (`readout=<file>`, see analysis/aim/fit_readout.py for how that file is made and what
                           data it uses). The nearest decoded place within `grasp_max` of the plan's own place counts.
    aim_grasp='see'        the box that the camera pictures show nearest to where the plan closes the fingers
                           (wmplan/see.py: colour blobs in the two views, lines of sight, a memory of the boxes
                           seen), plus GRASP_PLACE. The wrist's own place is put into the cameras' coordinates
                           once, from where the hand is seen in the episode's first picture.
    aim_release='see'      the highest box that the pictures have shown within `tower_radius` of where the plan
                           would put the carried box, minus how the carried box sits in the hand. With
                           `find_cargo` the latter is measured in the pictures during the carry (see.find_box);
                           before the first measurements, and without the option, it is the constant IN_HAND
                           corrected by how far off-centre the hand closed.
    grasp_far > 0          (with aim_grasp='see') a plan that closes the fingers where the pictures show no box within
                           `grasp_max` is carried over to a box that stands on the table (the nearest one that still
                           stands where it stood before the hand first closed, else the nearest): the hand is raised
                           to `far_height`, moved across to that box's grasp place with everything else held, lowered
                           again by as much, and then the plan is played from there with its sideways wrist commands
                           left out until the fingers close, so its descent and closing happen at that box.
    'log'                  find the events and write them to the log, but never change an action (dry run).
Subclasses (wmplan/oracle.py) replace the targets with privileged ones for ceiling tests.
"""
import sys
import traceback
from itertools import combinations

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from wmplan import see
from wmplan.batched import BatchedPlanner

# The robot, identical in every scene (cube_pick/sharpa.py: targets = clip(targets + clip(a, -1, 1)*SCALE, LOW, HIGH)).
SCALE = np.r_[np.full(3, .015), np.full(22, .15)]
_FLOW = [-10, -20, -30, -20, 0, -10, -20, 0, 0, -10, -20, 0, 0, -10, -20, 0, 0, 0, -10, -20, 0, 0]      # finger limits, degrees
_FHIGH = [110, 20, 80, 20, 100, 90, 20, 100, 80, 90, 20, 100, 80, 90, 20, 100, 80, 15, 90, 20, 100, 80]
LOW = np.r_[-.5, -.5, .03, np.radians(_FLOW)]
HIGH = np.r_[.5, .5, .75, np.radians(_FHIGH)]
# Targets at the start of every episode. The open hand's finger pose and the wrist's start height are the same in every
# scene (cube_pick/sharpa.py reset, assets/sharpa-size-grasps.json); the hand-written moves use them as absolute targets.
# The wrist's horizontal start place differs by up to about 1 cm between scenes (the task puts the hand beside the first
# box, whose place is jittered by 6 mm each way). The value here is the middle of that range and only a placeholder:
# `register` replaces it with the place read from the episode's first picture, and if the hand is not found there, every
# rule that needs a place stays off for that episode.
START = np.array([-0.285, -0.15, 0.205, 0.2574, -0.3491, 1.3963, 0.2126, 1.3959, -0.1745, -0.3491, 0.9732, 1.0601, -0.1641, 0.0,
                  0.5529, 1.3429, -0.1547, 0.0, 0.5873, 0.862, 0.2618, -0.1745, 0.3491, 0.921, 0.6511])

# The finger joints that bend a finger towards the palm (thumb MCP and IP; MCP flexion, PIP and DIP of the four fingers), as
# 0/1 over the 22 finger commands. The controller that made the demonstrations adds a small flexion margin on exactly these
# joints to keep heavy, low-friction boxes gripped (cube_pick/box_stacking.py, BoxStackController.select); `squeeze` does the same.
FLEX = np.array([0, 0, 1, 0, 1,  1, 0, 1, 1,  1, 0, 1, 1,  1, 0, 1, 1,  0, 1, 0, 1, 1], np.float64)
HOLD = 1.5          # closedness above this = the hand is closed (93.6% of the steps with a box in the air, 15.8% of free-hand steps;
#                     counted offline with the simulator's records of stored episodes, to choose this number)
CLOSE = 1.4         # a plan "closes the fingers" at the first step whose closedness stays above this ...
CLOSE_FROM = 1.3    # ... provided the hand is more open than this now
OPEN = 1.5          # a plan "opens the fingers" at the first step whose closedness stays below this ...
OPEN_FROM = 1.6     # ... provided the hand is more closed than this now
RELEASED = 1.2      # executed closedness below this = the hand has let go
STAY = 3            # "stays" = for this many control steps in a row
CARRY_BLOCKS = 6    # a closed hand counts as carrying after this many 0.5 s blocks ...
CARRY_TRAVEL = 0.15 # ... once the wrist has moved this far (m) from where the fingers closed
TOWER_BLOCKS = 24   # a release marks the tower only after a carry this long (0.5 s blocks) ...
TOWER_TRAVEL = 0.30 # ... and this far (m). In the stored baseline episodes this keeps every carry that ended at the
#                     goal and 9 of 326 other closed-hand spells (after a missed grasp the hand often stays closed
#                     and wanders for about 9 s and 24 cm with nothing in it).

# The constants below describe how the frozen policy's hand holds a box; they are the same for every scene. They are
# the output of analysis/aim/calibrate.py: medians over the grasps of 100 stored baseline episodes on validation
# scenes, measured from the camera pictures and the executed actions alone (no simulator state). Until 12/10 12:00
# UTC the code held values measured with the simulator's true places; they differed by 0.3 to 3.9 mm (notes/methods.md).
GRASP_PLACE = np.array([-.1202, .0014])  # wrist minus box centre when the fingers close, at grasps that held the box
#                                          (the published grasp profiles of the hand say .115 to .125 by box size)
IN_HAND = np.array([.1080, -.0031])      # box centre minus wrist while a box is carried
IN_HAND_FOLLOWS = np.array([.16, .65])   # share of a sideways error at the grasp that is still there during the carry
CARRY_BELOW = .053                       # wrist height minus the centre of a carried box (find_cargo's first guess, and
#                                          release_far's height at which a box clears the tower)
EMPTY_BOX = np.array([.07, .07, .10])   # the space in the hand that is looked at to tell whether it holds a box (m), and
EMPTY_PIXELS = 6                        # the number of box-coloured pixels (both views together) below which it does not:
#                                         in 6237 stored pictures of a hand carrying a box there were never fewer than 12
#                                         (which pictures show a carried box was taken from the simulator's records of those
#                                         stored episodes: offline, to choose this number)
BOX_HEIGHT = (.055, .085)               # the two heights of box (cube_pick/box_stacking.py; cube_pick/varied_boxes.py makes
#                                         their footprints 50, 55 or 60 mm square)
FIT = .006                              # rest: the seen centre of the tower's top box must fit a stack of whole boxes this well (m)
OVER = .04                              # rest: the carried box is "over" a box when their centres are this close sideways (m)
HERE = .03                              # as_start: the hand counts as being above a box already within this distance (m)
OPEN_STEPS = 5                          # as_start: the fingers take at least this many steps to return to their start pose
LOWER_END = 10                          # a plan whose closing height is fitted (lower_min) is at that height this many steps
#                                         before its fingers close and stays there, so that the hand has come to rest on the
#                                         box (the wrist follows its target with a delay; the policy's own grasps that hold
#                                         keep the height for about a second before the fingers close)
GRASP_ABOVE = .037                      # wrist height minus box centre when the fingers close, at grasps that held the box.
#                                         Used by grasp_far, leave_above and lower_min.
HANG = (.040, .075)                     # carry_fly: a measured wrist height minus box centre outside this range is not believed
LONG_WAY = .10                          # carry_fly: a carry longer than this (m) is made at the height of the other moves


# Named option sets. The course evaluator puts every option into the name of its report file, and a long list of
# options makes that name longer than the file system allows (the run then fails when it tries to write its report),
# so a configuration that is run through the course evaluator is given as preset=<name>. A preset that has been
# used for a recorded run is never changed; a new configuration gets a new name.
_STALL = dict(stall_after=32, stall_cost='far', select='coherent', top=4)
_SEE = dict(_STALL, aim_grasp='see', aim_release='see', grasp_min=.015, release_min=.015, release_max=.04)
_LEAVE = dict(_SEE, find_cargo=True, grasp_far=.5, leave_after=60)
_START = dict(_LEAVE, as_start=True, short_first=True, lower_min=.005, no_rise=True)
_FIRST = dict(_START, goal_tower=True, first_fly=True)
PRESETS = {
    'stall': _STALL,                                  # ledger R042, R050
    'see': _SEE,                                      # ledger R053
    'see-fit': dict(_SEE, find_cargo=True),           # ledger R054
    'far': dict(_SEE, find_cargo=True, grasp_far=.5),                                              # ledger R055
    'leave': _LEAVE,                                                                               # ledger R056, R058
    'start': _START,                                                                               # ledger R059
    'first': _FIRST,                                  # the options of ledger R066, R068, R069, R073 under one name
    'carry': dict(_FIRST, carry_fly=True),            # the options of ledger R070, R071 under one name
    'near': dict(_FIRST, carry_fly=True, carry_near=.10),
    'align': dict(_FIRST, carry_fly=True, carry_near=.10, carry_lower=False),
}


def integrate(targets, raw):
    """Targets after every step of a raw action sequence: targets (25,), raw (n, 25) -> (n+1, 25)."""
    out = np.empty((len(raw)+1, 25)); out[0] = targets
    for i, a in enumerate(raw):
        out[i+1] = np.clip(out[i]+a*SCALE, LOW, HIGH)
    return out


def closedness(targets, grip=0.):
    """How far the finger targets are from the pose in which every episode starts; `grip` is the margin that `squeeze`
    has added to them (22,), which is left out: the thresholds are about the policy's own finger commands."""
    return np.linalg.norm(targets[..., 3:]-grip-START[3:], axis=-1)


def first_stay(mask):
    """Index of the first True that is followed by STAY-1 more, or -1."""
    run = mask[:len(mask)-STAY+1].copy()
    for k in range(1, STAY):
        run &= mask[k:len(mask)-STAY+1+k]
    return int(run.argmax()) if run.any() else -1


def slide(raw, delta, steps):
    """Add a wrist displacement delta (metres; (2,) horizontal, or (3,) with the height) to a raw plan (n, 25), in equal
    shares over the first `steps` steps; what the [-1, 1] action limit cuts off is passed on to the following steps."""
    out = raw.copy(); need = np.asarray(delta, np.float64)/SCALE[0]; d = len(need)
    for i in range(len(out)):
        if i >= steps and np.abs(need).max() < 1e-9:
            break
        new = np.clip(out[i, :d]+need/max(steps-i, 1), -1, 1)
        need = need-(new-out[i, :d]); out[i, :d] = new
    return out


def stack_top(z):
    """The height of the top face of a box whose centre is seen at height z, if z fits a stack of whole boxes (the task
    has two boxes 55 mm high and two 85 mm high); else None."""
    best = (FIT, None)
    for low in range(3):                                  # 55 mm boxes in the stack, the top one included
        for tall in range(3):
            for kind, n in ((0, low), (1, tall)):         # the kind of the top box
                total = low*BOX_HEIGHT[0]+tall*BOX_HEIGHT[1]
                if n and low+tall <= 3 and abs(total-BOX_HEIGHT[kind]/2-z) <= best[0]:
                    best = (abs(total-BOX_HEIGHT[kind]/2-z), total)
    return best[1]


def transit(delta, lift, speed, drop=None, rise=1., fall=.5):
    """Raw actions (n, 25) that carry the wrist `delta` (2,) metres across with the fingers held: straight up by `lift`
    metres, across at `speed`, and down by `drop` metres (default: by `lift`, back to the height it started from).
    `speed`, `rise` and `fall` are shares of the largest step the robot accepts (1.5 cm per 0.1 s)."""
    need = np.asarray(delta, np.float64)/SCALE[0]; drop = lift if drop is None else max(drop, 0.)
    up = int(np.ceil(lift/SCALE[2]/rise-1e-9)); down = int(np.ceil(drop/SCALE[2]/fall-1e-9)); across = int(np.ceil(np.abs(need).max()/speed-1e-9))
    out = np.zeros((up+across+down, 25))
    if up:
        out[:up, 2] = lift/SCALE[2]/up
    if down:
        out[up+across:, 2] = -drop/SCALE[2]/down
    if across:
        out[up:up+across, :2] = need/across
    return out


def clear(start, delta, points, margin):
    """True if the straight way from `start` to `start+delta` comes no nearer to any of `points` than `margin`, or than
    it is at the start if that is less (all in the horizontal plane, metres)."""
    length = float(np.linalg.norm(delta))
    for p in points:
        along = np.clip(np.dot(p-start, delta)/max(length**2, 1e-12), 0, 1)
        if np.linalg.norm(start+along*delta-p) < min(margin, np.linalg.norm(start-p))-1e-9:
            return False
    return True


class AimPlanner(BatchedPlanner):
    """BatchedPlanner plus aim correction. With aim_release='off' and aim_grasp='off' it is BatchedPlanner.

    Options (all lengths in metres, all times in 0.1 s control steps):
    aim_release='off' | 'memory' | 'see' | 'log', aim_grasp='off' | 'readout' | 'see' | 'log'     see the module text.
    release_min=0.01, release_max=0.06   act only if the plan's release place is off by at least / at most this.
    grasp_min=0.025, grasp_max=0.08      the same for the place where the fingers close.
    release_lead=35, grasp_lead=40       act only once the event is at most this many steps ahead in the plan.
    grasp_height=0.08, release_height=0.03
                                         act only while the wrist is still at least this far above the height at which
                                         the plan closes / opens the fingers (no sideways move next to a box or the tower).
    grasp_keep=0.05, release_keep=0.015  the sideways move must be over before the wrist is closer than this to that height.
    slide_steps=10                       the correction is spread over at most this many steps.
    after=10                             steps of the plan executed after the event before replanning resumes.
    readout=None                         file with the linear read-out (aim_grasp='readout').
    tower_radius=0.06                    aim_release='see': how far from the plan's own place the tower may be.
    placed_radius=0.05                   aim_grasp='see': a box this close to where the agent has put a box down is part
                                         of the tower and is never a grasp target.
    find_cargo=False                     with 'see': locate the box in the hand in the pictures while it is carried.
    register='hand'                      with 'see': how the wrist's place is put into the cameras' coordinates at the start,
                                         'hand' (constant measured offline) or 'box' (see.wrist_at_start).
    grasp_far=0.                         with aim_grasp='see': if > 0, a closing where no box is within grasp_max is carried
                                         over to the nearest box on the table whose grasp place is at most this far away.
    far_height=0.25, far_speed=0.8       wrist height for that move, and its speed as a share of the largest step (1.5 cm).
    far_clear=0.16                       the move is not made if it would bring the hand this near to a box of the tower.
    far_rise=0.10                        if the move starts next to the tower, the hand first rises at least this much.
    leave_after=0                        with aim_grasp='see': if > 0, after a carried box has been let go the hand is taken
                                         to a box on the table (as with grasp_far, but it stays at the height of the move
                                         and the policy goes on from there) as soon as the policy has raised it by
                                         `leave_rise`, or this many steps after the fingers let go, whichever comes first.
    leave_rise=0.08
    leave_above=0.                       if > 0, that move ends with a descent to this far above the height at which the
                                         fingers would close on that box.
    recover=0                            with 'see': if > 0, a closed and raised hand in which this many pictures in a row show
                                         no box is opened (finger targets back to the pose at the start of the episode) and
                                         taken to a box on the table as with leave_after; what it then lets go is not counted
                                         as a placement.
    lower_min=0.                         with aim_grasp='see': if > 0, the height at which the fingers close is fitted to the box:
                                         a plan that would close them more than this far above the height at which the
                                         policy's own grasps hold (GRASP_ABOVE over the centre of a box of that kind
                                         standing on the table) is lowered to that height, like the sideways move and
                                         together with it; and a plan that is carried over to a box (grasp_far) closes
                                         them at exactly that height.
    as_start=False                       the moves that take the hand to a box (grasp_far, leave_after, recover) re-create the
                                         state in which every episode starts: on the way across the fingers go back to their
                                         pose at the start of an episode (the open hand), and the move ends at the height at
                                         which an episode starts, above the box. The policy goes on from there; grasp_far then
                                         no longer plays the rest of the plan, unless the hand is already above that box.
    short_first=False                    when the hand is taken to a box (grasp_far, leave_after, recover), the 55 mm boxes
                                         are chosen before the 85 mm boxes: the order of the demonstrations the policy was
                                         trained on, which the subgoal pictures show (two low boxes at the bottom).
    no_rise=False                        the steps of a plan that are executed after its fingers have closed (`after`) do
                                         not raise the wrist; the policy lifts the box when replanning resumes.
    rest=0.                              with aim_release='see' and find_cargo: if > 0, a carried box is not pressed into the
                                         tower. While it is over a box that the pictures show (the top of the tower), the
                                         wrist target is not lowered more than this far (m) below the height at which the
                                         carried box rests on that box: the height of the tower's top face (the seen centre
                                         of its top box, fitted to a stack of whole boxes) plus how far the bottom of the
                                         carried box hangs below the wrist (measured in the pictures during the carry). A
                                         target that is already lower is raised to that height. The policy cannot see how
                                         hard it pushes (the pictures do not change once the box rests), so nothing it sees
                                         changes; when and how the fingers open stays its own decision.
    release_far=0.                       with aim_release='see': if > 0, a release that the plain sideways move cannot fix
                                         (it is announced only when the hand is already low, or it is off by more than
                                         release_max, up to this much) is fixed by raising the box until it clears the top
                                         of the tower, moving it across at `carry_speed`, lowering it again and then playing
                                         the plan without its sideways wrist commands until the fingers open. The tower is
                                         then also looked for up to this far from the plan's place, but only where the agent
                                         has put a box down before.
    carry_speed=0.4
    goal_tower=False                     with 'see': the tower is where the subgoal pictures show the finished tower
                                         (see.tower_place). A carried box that is let go more than `goal_radius` from that
                                         place has not been placed: where it fell is not part of the tower, so the boxes near
                                         it, and that box itself, can still be fetched. And a move that takes the hand to a
                                         box is no longer given up when its straight way passes the tower: the hand then
                                         goes over it (it first rises until the wrist is `far_over` above the highest
                                         point at which it has let a box go at the tower, or above the tower's boxes in the
                                         pictures). Without it, every place where a carried box was let go counts as tower.
    goal_radius=0.10, far_over=0.13
    squeeze=0.                           if > 0, a grip margin: while the hand is closed, the targets of the joints that bend
                                         the fingers (FLEX) are held this many radians beyond what the policy commands. It
                                         is added in the first steps after the fingers have closed and taken out again when
                                         the policy starts to open them. The finger motors are position servos without a
                                         force limit, so the margin is extra grip force; the controller that made the
                                         demonstrations adds 0.1 rad (0.2 for the purple boxes) in the same way.
    leave_open=False                     with as_start and leave_after: the move that follows a placement first returns the
                                         fingers to their start pose where the hand is, and only then rises (without it the
                                         hand rises with the fingers as the policy left them and opens them on the way).
    first_fly=False                      with as_start: an episode begins with the same move as every later box: the hand is
                                         taken to above a 55 mm box that is not the one it starts above (the nearest such
                                         box in the first picture). Left to itself the policy opens an episode by half
                                         closing the fingers and travelling to a box of its own choice; grasps made that way
                                         hold the 60 mm wide boxes badly, and one episode in eight starts with an 85 mm box.
    carry_fly=False                      with 'see', find_cargo and goal_tower: the agent takes a grasped box to the tower
                                         itself. Left to itself the policy carries a box for about 20 s at 2 cm/s, lets one
                                         in ten go beside the tower, and boxes creep out of the closed hand on the way.
                                         Once the policy has closed the fingers on a box that the pictures had shown and
                                         has raised it by `carry_rise`, and the pictures show a box in the hand: (1) the
                                         wrist rises until the box clears the tower by `carry_clear` (on a long way also to
                                         `far_height`) and goes straight across until the box is above the tower's top box
                                         (above the tower's place in the subgoal pictures if no box stands there), fingers
                                         held, at `carry_speed`; (2) the place is corrected with how the box sits in the
                                         hand as measured in the pictures on the way, and the box is lowered until it is
                                         `carry_above` over the tower's top; (3) from there the policy's plans are played
                                         without their sideways wrist commands; until a plan's fingers have let go, its
                                         wrist commands do not raise the hand either, and lower it no further than to
                                         where the box touches the tower's top by the agent's estimate (no limit if that
                                         estimate is only an upper bound). Lowering the box the last bit, opening the
                                         fingers and leaving remain the policy's. A plan that opens the fingers within
                                         `release_lead` steps is played through without replanning. If two pictures in a
                                         row show no box in the hand, the move is given up. It is not begun when the
                                         policy's plan is about to open the fingers.
                                         The height of the tower's top comes from the pictures taken when the carry begins
                                         (later the box in the hand hides the tower). The tower is read as a column of
                                         this episode's own boxes (which colours are 55 and which 85 mm high is read from
                                         the pictures before the first grasp; the box in the hand is not in the tower):
                                         the seen centre of the top box must be where some of those boxes, of the colours
                                         seen in the column, would put it (two boxes of one colour on each other show as
                                         one blob). If that cannot be told, an upper bound is used; if the four boxes
                                         were not all seen before the first grasp, the move is not made. On the
                                         way across the box also clears the highest place at which the agent has let a
                                         box go at the tower.
    carry_rise=0.08, carry_clear=0.03, carry_above=0.01
    carry_up=0.4, carry_down=0.3         speeds of the rise and of the descent in (1) and (2), as shares of the largest
                                         step (the policy's own carries: 0.40 up, 0.33 across, 0.13 down at the median).
    carry_near=0.                        with carry_fly: above 0, the policy carries the box towards the tower itself, and
                                         the agent begins (1) only once the box is within this distance (m, sideways) of
                                         the tower's top box. The tower is still read when the carry begins. In the stored
                                         runs the policy brings 99% of the boxes within 10 cm of the tower in the first
                                         half of a carry, about 10 cm above the tower's top, and almost every failed carry
                                         fails after that (analysis/aim/near.py).
    carry_lower=True                     with carry_fly: False leaves out the descent in (2). The agent then only puts the
                                         box above the tower's top box; the policy's plans lower it from there, played as
                                         in (3).
    preset=None                          a named option set from PRESETS; options given next to it take precedence.
    held_prior='measured'                with 'see': what is assumed about how a box sits in the hand before it has been
                                         measured in the pictures. 'measured': the constants IN_HAND and IN_HAND_FOLLOWS
                                         (measured offline). 'grasp': the box is where it was relative to the wrist when the
                                         fingers closed (no measured constant).
    """
    OPTIONS = dict(BatchedPlanner.OPTIONS, aim_release='off', aim_grasp='off', release_min=0.01, release_max=0.06,
                   grasp_min=0.025, grasp_max=0.08, release_lead=35, grasp_lead=40, grasp_height=0.08, release_height=0.03,
                   grasp_keep=0.05, release_keep=0.015, slide_steps=10, after=10, readout=None, tower_radius=0.06,
                   placed_radius=0.05, find_cargo=False, register='hand', held_prior='measured', grasp_far=0.,
                   far_height=0.25, far_speed=0.8, far_clear=0.16, far_rise=0.10, leave_after=0, leave_rise=0.08,
                   leave_above=0., release_far=0., carry_speed=0.4, recover=0, lower_min=0., no_rise=False, short_first=False, as_start=False, rest=0.,
                   goal_tower=False, goal_radius=0.10, far_over=0.13, squeeze=0., leave_open=False, first_fly=False,
                   carry_fly=False, carry_rise=0.08, carry_clear=0.03, carry_above=0.01, carry_up=0.4, carry_down=0.3,
                   carry_near=0., carry_lower=True)
    RELEASE_MODES, GRASP_MODES = ('off', 'memory', 'see', 'log'), ('off', 'readout', 'see', 'log')

    def __init__(self, *args, preset=None, **kwargs):
        if preset is not None:                  # a named option set; options given next to it take precedence
            kwargs = dict(PRESETS[preset], **kwargs)
        super().__init__(*args, **kwargs)
        if self.opt.aim_release not in self.RELEASE_MODES or self.opt.aim_grasp not in self.GRASP_MODES:
            raise ValueError(f'aim_release must be one of {self.RELEASE_MODES}, aim_grasp one of {self.GRASP_MODES}')
        self.aiming = self.opt.aim_release != 'off' or self.opt.aim_grasp != 'off'
        self.errors = 0                         # errors raised in this layer and caught (see guard)
        self.seeing = 'see' in (self.opt.aim_release, self.opt.aim_grasp)
        if self.opt.register not in ('hand', 'box') or self.opt.held_prior not in ('measured', 'grasp'):
            raise ValueError("register must be 'hand' or 'box', held_prior 'measured' or 'grasp'")
        self.prior = IN_HAND if self.opt.held_prior == 'measured' else -GRASP_PLACE     # box centre minus wrist, before any measurement
        if self.aiming and (self.execute != 1 or self.generate*STRIDE < 40):
            raise ValueError('aim correction needs execute == 1 and plans of at least 4 s')
        self.readout = None
        if self.opt.aim_grasp == 'readout':
            if not self.opt.readout:
                raise ValueError("aim_grasp='readout' needs readout=<file>")
            with np.load(self.opt.readout) as f:
                self.readout = (f['mean'].astype(np.float64), f['scale'].astype(np.float64), f['weights'].astype(np.float64))

    # ------------------------------------------------------------------ bookkeeping from the agent's own actions
    def reset_slot(self, slot, goal_frames, init_frame, seed):
        s = super().reset_slot(slot, goal_frames, init_frame, seed)
        s.tg = START.copy()         # the 25 position targets, from the executed actions
        s.closed_at = None          # (block, wrist xy) at which the fingers closed, while they are closed
        s.travel = 0.               # farthest the wrist has been from that place since
        s.opening = None            # wrist xy at which the fingers started to open, while they are opening
        s.tower = None              # wrist xy at which the first carried box was let go
        s.releases = 0              # carried boxes let go so far
        s.event = None              # what the last replan found and did (for the log)
        s.aimlog = []
        s.fingerlog = []            # the 22 finger targets after every block (with record)
        s.ref = None                # reference hand places decoded from the subgoal pictures, (J, 3)
        s.closed_z = 0.             # wrist height when the fingers closed
        s.scene = None              # the boxes seen in the pictures (aim_...='see')
        s.held = None               # how the box in the hand sits: box centre minus wrist (m), estimated at the grasp
        s.placed = []               # where carried boxes were put down (box centre xy)
        s.cargo = None              # (colour, height) of the box the hand closed on, if the pictures had shown one there
        s.inhand = []               # this carry's measurements of box centre minus wrist (find_cargo)
        s.hang = []                 # this carry's measurements of wrist height minus box centre, away from the tower (rest)
        s.unseen = 0                # pictures of this carry in which the box was looked for and not found
        s.origin = []               # where boxes stood on the table before the hand first closed (xy), from the pictures
        s.closings = 0              # times the hand has closed
        s.left = None               # (block, wrist height) at which the last carried box was let go, until the hand has left
        s.top = None                # the top box of the tower (xyz) that the last release target was taken from
        s.empty = 0                 # pictures in a row in which the closed, raised hand showed no box
        s.gave_up = False           # the hand was found empty and opened by `recover` during this closed spell
        s.aimed = None              # the box (xyz) that the last grasp target was taken from
        s.sunk = 0.                 # how far the last replan lowered the plan's closing height (for the log)
        s.floor = 0.                # the resting height that the last block was held to (rest), for the log
        s.dead = False              # an error was raised in this layer during this episode: it is off until the next reset
        s.grip = np.zeros(22)       # the grip margin that the finger targets carry at present (squeeze), rad
        s.begun = False             # the first plan of the episode has been looked at (first_fly)
        s.goal = None               # where the finished tower stands in the subgoal pictures (xy), with goal_tower
        s.high = 0.                 # the highest wrist target at which a carried box was let go at the tower
        s.opening_z = 0.            # wrist height at which the fingers started to open
        s.let = 0.                  # the highest wrist target at which the fingers started to open on a carried box at the tower
        s.haul = 0                  # carry_fly, during one closed spell: 0 not begun, 1 on the way to the tower, 2 at the tower
        #                             (the place is held until the fingers have let go), -1 given up
        s.roof = None               # carry_fly: the tower as seen when the carry began (see roof())
        s.lowest = -np.inf          # carry_fly: the wrist height at which the box in the hand touches the tower's top
        s.kinds = None              # carry_fly: {colour: heights of the episode's boxes of that colour}, once the pictures taken
        #                             before the first grasp have shown all four standing on the table
        if self.seeing:
            self.guard(s, 'the first picture', self.register, s, init_frame, goal_frames)
        if self.readout is not None:
            mean, scale, weights = self.readout
            g = s.goals.double().cpu().numpy()
            s.ref = np.c_[(g-mean)/scale, np.ones(len(g))] @ weights
        return s

    def register(self, s, init_frame, goal_frames):
        wrist = see.wrist_at_start(np.asarray(init_frame), self.opt.register)
        if wrist is not None:       # from here on the wrist's place is in the cameras' coordinates
            s.tg[:2] = wrist
            s.scene = see.Scene()
            if self.opt.goal_tower:
                s.goal = see.tower_place(goal_frames)

    def resting(self, s):
        """The wrist height at which the carried box rests on the box below it, or None if that is not known: no box is
        carried, it has not been measured in the hand, no remembered box is below it, or that box's seen height does not
        fit a stack of whole boxes."""
        if not self.carrying(s) or s.scene is None:
            return None
        top = s.scene.top_near(s.tg[:2]+(self.prior if s.held is None else s.held), OVER)
        if top is None:
            return None
        face = stack_top(top[2])
        if s.cargo is None or len(s.hang) < 3 or face is None:        # over a box, but not known: say why in the log
            s.floor = -1. if s.cargo is None else -2. if len(s.hang) < 3 else -3.
            return None
        return face+s.cargo[1]/2+float(np.median(s.hang[-8:]))

    def rest(self, s):
        """Keep the next block of actions from lowering the wrist target past the resting height (option `rest`)."""
        if self.opt.rest <= 0 or not s.queue:
            return
        floor = self.resting(s)
        if floor is None:
            return
        s.floor = floor                                       # for the log
        block = np.asarray(s.queue[0], np.float64).copy(); z = s.tg[2]; floor -= self.opt.rest; changed = False
        for a in block:
            want = max(float(np.clip(z+a[2]*SCALE[2], LOW[2], HIGH[2])), floor)        # the plan's height, but not below the floor
            new = float(np.clip((want-z)/SCALE[2], -1, 1))
            changed |= abs(new-a[2]) > 1e-9
            a[2] = new; z = float(np.clip(z+new*SCALE[2], LOW[2], HIGH[2]))
        if changed:
            s.queue[0] = block.astype(np.float32)

    def touch(self, s):
        """The rules that act on the block of actions that is executed next, whoever decided it."""
        self.rest(s)
        self.squeeze(s)

    def squeeze(self, s):
        """Put the grip margin into the next block of actions, or take it out (option `squeeze`). s.grip is the margin
        that the finger targets carry: the targets as they are, minus what the policy's own commands alone would have
        made them (both inside the joint limits)."""
        if self.opt.squeeze <= 0 or not s.queue:
            return
        closed = s.closed_at is not None and s.opening is None and not s.gave_up       # closed, and not being opened
        want = self.opt.squeeze*FLEX if closed else np.zeros(22)
        if np.abs(want-s.grip).max() < 1e-9:
            return
        block = np.asarray(s.queue[0], np.float64).copy()
        real = s.tg[3:].copy(); own = real-s.grip             # the targets, and the policy's own
        for a in block:                                       # as much as the action limit leaves room for, step by step
            new = np.clip(a[3:]+(want-(real-own))/SCALE[3:], -1, 1)
            own = np.clip(own+a[3:]*SCALE[3:], LOW[3:], HIGH[3:]); real = np.clip(real+new*SCALE[3:], LOW[3:], HIGH[3:])
            a[3:] = new
        s.grip = real-own
        s.queue[0] = block.astype(np.float32)

    def carrying(self, s):
        return s.closed_at is not None and s.t-s.closed_at[0] >= CARRY_BLOCKS and s.travel >= CARRY_TRAVEL

    def advance(self, s, block):
        """Account for one executed block (5, 25) of raw actions. Called after the block has been handed out."""
        carried = self.carrying(s)
        for a in np.asarray(block, np.float64):
            s.tg = np.clip(s.tg+a*SCALE, LOW, HIGH)
        c = float(closedness(s.tg, s.grip))
        if s.closed_at is None:
            if c > HOLD:
                s.closed_at, s.travel, s.opening = (s.t, s.tg[:2].copy()), 0., None
                s.closings += 1; s.left = None; s.empty = 0; s.gave_up = False
                s.held, s.cargo, s.inhand, s.unseen, s.closed_z, s.hang = None, None, [], 0, float(s.tg[2]), []
                s.haul, s.roof = 0, None
                if s.scene is not None:                       # which box did the hand close on, and how far off-centre?
                    near = [(np.linalg.norm(xyz[:2]-s.tg[:2]+GRASP_PLACE), colour, xyz) for colour, xyz in s.scene.known()
                            if see.TABLE_LEVEL[0] <= xyz[2] <= see.TABLE_LEVEL[1]]
                    if near and min(near, key=lambda x: x[0])[0] <= .03:
                        _, colour, xyz = min(near, key=lambda x: x[0])
                        s.held = xyz[:2]-s.tg[:2] if self.opt.held_prior == 'grasp' else IN_HAND+(xyz[:2]-s.tg[:2]+GRASP_PLACE)*IN_HAND_FOLLOWS
                        s.cargo = (colour, .055 if xyz[2] < .035 else .085)       # boxes are 55 or 85 mm high
        else:
            s.travel = max(s.travel, float(np.linalg.norm(s.tg[:2]-s.closed_at[1])))
            if c >= OPEN:
                s.opening = None
            elif s.opening is None:
                s.opening = s.tg[:2].copy(); s.opening_z = float(s.tg[2])
            if c < RELEASED:
                if carried and not s.gave_up:                 # a carried box was let go here
                    place = s.opening+(self.prior if s.held is None else s.held)
                    s.releases += 1
                    s.left = (s.t, float(s.tg[2]))
                    if s.goal is None or np.linalg.norm(place-s.goal) <= self.opt.goal_radius:      # ... at the tower
                        s.placed.append(place)
                        s.high = max(s.high, float(s.tg[2]))
                        s.let = max(s.let, s.opening_z)
                    if s.tower is None and s.t-s.closed_at[0] >= TOWER_BLOCKS and s.travel >= TOWER_TRAVEL:
                        s.tower = s.opening.copy()
                s.closed_at, s.opening, s.cargo = None, None, None
        if self.opt.record:
            e = s.event or (0, -1, np.nan, np.nan, np.nan, np.nan, 0)
            held = s.held if s.held is not None and s.closed_at is not None else (np.nan, np.nan)
            s.fingerlog.append(s.tg[3:].astype(np.float32))
            s.aimlog.append((c, *s.tg[:3], *e, float(self.carrying(s)), len(s.queue), held[0], held[1], len(s.inhand), s.sunk, s.floor,
                             float(np.abs(s.grip).max()), s.roof[1] if s.roof is not None else np.nan,
                             (s.haul if s.haul <= 0 or s.roof is None or s.roof[2] else s.haul+10) if s.closed_at is not None else 0.))
        s.event, s.sunk, s.floor = None, 0., 0.

    def pop_log(self, slot):
        out = super().pop_log(slot)
        if self.aiming:
            log, self.slots[slot].aimlog = self.slots[slot].aimlog, []
            out['aim'] = np.array(log, np.float32).reshape(-1, 21)
            fingers, self.slots[slot].fingerlog = self.slots[slot].fingerlog, []
            out['fingers'] = np.array(fingers, np.float32).reshape(-1, 22)         # the finger targets after every block
            # columns: closedness, wrist target x y z, event kind (0 none, 1 grasp, 2 release), steps until the event in
            # the chosen plan, its place x y in the plan, target x y, acted (1 = plan slid and committed, 2 = hand carried
            # over to a box first: grasp_far, the steps then include that move; kind 3 = taken to a box after a
            # placement: leave_after, place = where the wrist was, steps = length of the move; kind 4 = the same after
            # the closed hand was found empty: recover; kind 5 = the move that begins an episode: first_fly), carrying, blocks
            # queued, how the box sits in the hand x y (box centre minus wrist, as believed), measurements of it in this carry,
            # how far the plan's closing height was lowered (lower_min), the resting height of the carried box if it was
            # known for this block (rest; the block's descent stops `rest` below it), or why it was not known although the
            # box was over another one: -1 the box in the hand was not recognised at the grasp, -2 it was measured in the
            # hand in fewer than 3 pictures, -3 the seen height of the box below does not fit a stack of whole boxes;
            # the grip margin that the finger targets carry (squeeze); carry_fly: the height of the tower's top as taken when
            # the carry began (nan: no carry begun), and the stage of the carry (0, 1, 2, -1; plus 10 if that height is an
            # upper bound). Event kind 6 = a leg of that carry (acted = 1 the way across, 2 the descent); kind 2 with
            # acted = 3 = the policy's plan played without its sideways commands at the tower.
        return out

    def watch_empty(self, s):
        """Count the pictures in a row in which the closed, raised hand shows no box where a carried box would be."""
        if s.closed_at is None or s.opening is not None or s.tg[2]-s.closed_z < .03:
            s.empty = 0
            return
        seen = sum(see.box_pixels(s.scene.views, np.r_[s.tg[:2]+IN_HAND, s.tg[2]-CARRY_BELOW], EMPTY_BOX))
        s.empty = s.empty+1 if seen < EMPTY_PIXELS else 0

    def watch_cargo(self, s):
        """While a box is carried: measure in the latest picture how it sits in the hand (box centre minus wrist)."""
        if s.closed_at is None or s.opening is not None or s.cargo is None or s.tg[2]-s.closed_z < .03:
            return                                            # hand open or opening, nothing known in it, or not lifted yet
        colour, height = s.cargo
        held = self.prior if s.held is None else s.held
        guess = np.r_[s.tg[:2]+held, s.tg[2]-CARRY_BELOW]
        if any(t['colour'] == colour and np.linalg.norm(t['xyz'][:2]-guess[:2]) <= .10 for t in s.scene.boxes):
            return                                            # another box of this colour is too close to tell them apart
        found = see.find_box(s.scene.views, colour, guess, np.array([.055, .055, height]))
        if found is None or found[1] < .5 or np.linalg.norm(found[0][:2]-s.tg[:2]-self.prior) > .035:
            s.unseen += 1
            return
        s.inhand.append(found[0][:2]-s.tg[:2])
        if len(s.inhand) >= 3:
            s.held = np.median(s.inhand[-8:], axis=0)
        if s.scene.top_near(found[0][:2], 2*OVER) is None:    # nothing below it that it could be resting on
            s.hang.append(s.tg[2]-found[0][2])

    # ------------------------------------------------------------------ targets (overridden by the privileged ceiling tests)
    def release_target(self, s, place):
        """Where the box in the hand should be let go (wrist xy), or None. `place` is where the plan lets it go."""
        if self.opt.aim_release == 'see':
            if s.scene is None:
                return None
            if self.opt.find_cargo and s.cargo is not None and not s.inhand and s.unseen >= 4:
                return None                                   # the box was looked for in the hand and never seen: nothing to place
            if s.empty >= 2:
                return None                                   # the pictures show nothing in the hand
            held = self.prior if s.held is None else s.held
            top = s.scene.top_near(place+held, self.opt.tower_radius)
            if top is None and self.opt.release_far > 0:      # farther away: only a tower that the agent has built itself
                top = s.scene.top_near(place+held, self.opt.release_far)
                if top is not None and not any(np.linalg.norm(top[:2]-p) <= self.opt.tower_radius for p in s.placed):
                    top = None
            s.top = top
            return None if top is None else top[:2]-held
        return s.tower if self.opt.aim_release == 'memory' else None

    def grasp_target(self, s, place):
        """Where the hand should close (wrist xy), or None. `place` is where the plan closes it."""
        if self.opt.aim_grasp == 'see':
            boxes = [] if s.scene is None else [xyz for xyz in s.scene.on_table()
                                                 if all(np.linalg.norm(xyz[:2]-p) > self.opt.placed_radius for p in s.placed)]
            spots = [b[:2]+GRASP_PLACE for b in boxes]
            gap = [np.linalg.norm(p-place) for p in spots]
            if gap and min(gap) <= self.opt.grasp_max:
                s.aimed = boxes[int(np.argmin(gap))]
                return spots[int(np.argmin(gap))]
            return None
        if s.ref is None:
            return None
        gap = np.linalg.norm(s.ref[:, :2]-place, axis=1)
        return s.ref[gap.argmin(), :2] if gap.min() <= self.opt.grasp_max else None

    def far_target(self, s, place, reach):
        """The box to take the hand to when the plan closes the fingers at `place` and no box is there (its centre xyz),
        or None: a box that stands on the table away from the tower with its grasp place within `reach` of `place`, if
        the straight way there stays clear of the tower. Boxes that still stand where they stood before the hand first
        closed come first, then the nearest; with `short_first` the 55 mm boxes come before the 85 mm boxes."""
        if s.scene is None:
            return None
        tower = self.tower(s)
        boxes = [xyz for xyz in s.scene.on_table() if all(np.linalg.norm(xyz[:2]-p) > self.opt.far_clear for p in tower)]
        if self.opt.as_start:                                 # the hand has been taken to one of them already: that one
            for b in boxes:
                if np.linalg.norm(b[:2]+GRASP_PLACE-s.tg[:2]) <= HERE:
                    return b
        still = [any(np.linalg.norm(b[:2]-q) <= .01 for q in s.origin) for b in boxes]
        last = [self.opt.short_first and b[2] >= .035 for b in boxes]         # the 85 mm boxes, if they are to come last
        for b in sorted(range(len(boxes)), key=lambda i: (last[i], not still[i], np.linalg.norm(boxes[i][:2]+GRASP_PLACE-place))):
            spot = boxes[b][:2]+GRASP_PLACE
            if np.linalg.norm(spot-place) <= reach and (s.goal is not None or self.way_clear(s, boxes[b], tower)):
                return boxes[b]                               # (with goal_tower the hand goes over the tower: see fly)
        return None

    def first_box(self, s):
        """The box to begin an episode with (its centre xyz), or None: a 55 mm box on the table that the hand does not
        start above; the nearest. It is read from the latest picture alone, in which the hand, as seen by one camera,
        touches the boxes on the far side: their places are then good to about a centimetre (on the validation scenes:
        median 4 mm, at most 14 mm), which is enough to hover above them, and no box's height is misjudged."""
        low = [b['xyz'] for b in s.scene.sightings if see.TABLE_LEVEL[0] <= b['xyz'][2] < .035
               and np.linalg.norm(b['xyz'][:2]+GRASP_PLACE-s.tg[:2]) > HERE]
        return min(low, key=lambda xyz: np.linalg.norm(xyz[:2]+GRASP_PLACE-s.tg[:2])) if low else None

    def way_clear(self, s, box, tower):
        """True if the straight way of the middle of the hand to above the grasp place of `box` stays clear of the tower."""
        return clear(s.tg[:2]-GRASP_PLACE/2, box[:2]+GRASP_PLACE-s.tg[:2], tower, self.opt.far_clear)

    def tower(self, s):
        """Places (xy) that belong to the tower: where carried boxes were put down, and boxes seen above the table. With
        goal_tower: the tower's place in the subgoal pictures, the boxes put down there, and boxes seen above the table
        near it."""
        up = [xyz[:2] for _, xyz in s.scene.known() if xyz[2] > see.TABLE_LEVEL[1]]
        if s.goal is None:
            return list(s.placed)+up
        return [s.goal]+list(s.placed)+[p for p in up if np.linalg.norm(p-s.goal) <= self.opt.far_clear]

    def pool(self, s):
        """carry_fly: the boxes that can stand at the tower, a list of (colour, height): the episode's four boxes without
        the one in the hand. None if the four were not all seen before the first grasp, or the box in the hand is not
        one of them."""
        if not s.kinds or s.cargo is None or s.cargo[1] not in s.kinds.get(s.cargo[0], ()):
            return None
        rest = [(colour, height) for colour, heights in s.kinds.items() for height in heights]
        rest.remove(tuple(s.cargo))
        return rest

    def column(self, pool, top, below):
        """carry_fly: the height of the top face of a column of remembered boxes, `top` being the highest of them and
        `below` the ones under it; None if it cannot be told. The column is taken to be made of some of the boxes in
        `pool`: at least one of every colour remembered in it and none of another colour. Of the seen heights only
        top's is used (a box under another one shows no top face, so the centre of its blob is too low, and a remembered
        box may be an old sighting): the column's height minus half the height of its top box must be where top's
        centre is seen, to within FIT, and no choice of boxes with another total height may come within FIT of fitting
        as well. Two boxes of one colour standing on each other show as one blob with its centre in the middle of the
        pair; that reading of `top` is tried too."""
        colours = {t['colour'] for t in below} | {top['colour']}
        found = []
        for n in range(1, len(pool)+1):
            for some in combinations(pool, n):
                if {colour for colour, _ in some} != colours:
                    continue
                total = sum(height for _, height in some)
                own = [height for colour, height in some if colour == top['colour']]
                for unit in set(own) | ({sum(own)} if len(own) == 2 else set()):
                    found.append((abs(total-unit/2-top['xyz'][2]), total))
        found.sort()
        if not found or found[0][0] > FIT or any(off < found[0][0]+FIT and abs(face-found[0][1]) > 1e-9 for off, face in found[1:]):
            return None
        return found[0][1]

    def roof(self, s, pool):
        """carry_fly: the tower at the goal as the pictures show it now: (xy of its top box, height of its top face,
        exact?, a height that nothing there exceeds). No box there: the tower's place in the subgoal pictures and 0.
        The box that the hand has just taken is left out, and so is anything of a colour that no box in `pool` has.
        The tower is the highest remembered box there whose column column() can read; its height is exact unless
        something is remembered above it (within Scene.BELOW sideways) that could not be read. Then, and when no
        column can be read at all, the height is an upper bound: the seen centre of the highest such box plus half of
        the tallest thing that a blob of its colour can be (one box, or the two boxes of its colour on each other)
        plus 1.5 cm. The last value is that bound taken over everything remembered there, and it also covers the
        highest place at which the agent has let a box go there: the way across clears it."""
        o = self.opt
        taken = s.closed_at[1]-GRASP_PLACE                    # where the box in the hand stood
        colours = {colour for colour, _ in pool}
        boxes = [t for t in s.scene.boxes if t['colour'] in colours and np.linalg.norm(t['xyz'][:2]-s.goal) <= o.goal_radius
                 and not (t['xyz'][2] <= see.TABLE_LEVEL[1] and np.linalg.norm(t['xyz'][:2]-taken) <= HERE)]
        let_go = s.let-CARRY_BELOW+BOX_HEIGHT[1]/2 if s.let > 0 else 0.       # no box let go there reaches higher than this
        if not boxes:
            return s.goal.copy(), 0., True, let_go

        def over(t):                                          # the thing seen as t does not reach higher than this
            own = [height for colour, height in pool if colour == t['colour']]
            return t['xyz'][2]+(sum(own) if len(own) == 2 else own[0])/2+.015

        def near(t, u):
            return u is not t and np.linalg.norm(u['xyz'][:2]-t['xyz'][:2]) <= see.Scene.BELOW

        ceiling = max(let_go, max(over(t) for t in boxes))
        boxes.sort(key=lambda t: -t['xyz'][2])
        for top in boxes:
            face = self.column(pool, top, [t for t in boxes if near(top, t) and t['xyz'][2] < top['xyz'][2]])
            if face is not None:
                above = [over(t) for t in boxes if near(top, t) and t['xyz'][2] > top['xyz'][2]]
                return (top['xyz'][:2].copy(), max(above), False, ceiling) if above else (top['xyz'][:2].copy(), face, True, ceiling)
        return boxes[0]['xyz'][:2].copy(), over(boxes[0]), False, ceiling

    def haul(self, s, raw, c):
        """carry_fly (see the options): decide the next blocks of a carry. True if it has done so."""
        o = self.opt
        if s.haul == 0:
            late = 0 < first_stay(c < OPEN) <= o.release_lead         # the policy is about to let go: too late to begin
            if s.roof is None:                                # the carry begins: read the tower now
                if s.cargo is None or c[0] <= OPEN_FROM or s.tg[2]-s.closed_z < o.carry_rise or s.empty or late:
                    return False
                pool = self.pool(s)
                if pool is None:
                    return False
                s.roof = self.roof(s, pool)
            if o.carry_near > 0:                              # the policy carries; the agent takes over near the tower
                held = self.prior if s.held is None else s.held
                if np.linalg.norm(s.roof[0]-held-s.tg[:2]) > o.carry_near or c[0] <= OPEN_FROM or s.empty or late:
                    return False
        held = self.prior if s.held is None else s.held
        target = s.roof[0]-held
        while s.haul < 2:
            hang = float(np.clip(np.median(s.hang[-8:]), *HANG)) if len(s.hang) >= 3 else CARRY_BELOW
            over = s.roof[1]+s.cargo[1]/2+hang                # the wrist height at which the box would touch the tower's top
            delta = target-s.tg[:2]; way = float(np.linalg.norm(delta))
            if s.haul == 0:
                up = max(s.roof[3]+s.cargo[1]/2+hang+o.carry_clear, o.far_height if way > LONG_WAY else 0.)-s.tg[2]
                move = transit(delta, max(up, 0.), o.carry_speed, drop=0., rise=o.carry_up) if way > .005 else np.zeros((0, 25))
            else:
                drop = s.tg[2]-over-o.carry_above if o.carry_lower else 0.
                move = transit(delta, 0., o.carry_speed, drop=drop, fall=o.carry_down)
                s.lowest = over if s.roof[2] else -np.inf     # (a tower whose height is only bounded: the policy lowers by sight)
            s.haul += 1
            if len(move):
                move = np.concatenate([move, np.zeros((-len(move) % STRIDE, RAW_ACTION_DIM))])
                s.queue = list(move.astype(np.float32).reshape(-1, STRIDE, RAW_ACTION_DIM))
                s.age = len(s.queue)
                s.event = (6, len(move), s.tg[0], s.tg[1], target[0], target[1], s.haul)
                return True
        new = raw.copy(); new[:, :2] = 0.                     # at the tower: the policy's plan, played where the hand is.
        gone = first_stay(c < RELEASED)                       # Until its fingers have let go, its wrist commands do not
        gone = len(new) if gone < 0 else gone                 # raise the hand, and lower it only until the box touches
        z = s.tg[2]                                           # the tower's top (by the agent's own estimate of its height)
        for a in new[:gone]:
            a[2] = (min(max(z+a[2]*SCALE[2], min(z, s.lowest)), z)-z)/SCALE[2]
            z += a[2]*SCALE[2]
        step = first_stay(c < OPEN) if c[0] > OPEN_FROM else 0
        count = min(-(-(step+o.after)//STRIDE), len(new)//STRIDE) if 0 < step <= o.release_lead else 1
        s.queue = list(new[:count*STRIDE].astype(np.float32).reshape(count, STRIDE, RAW_ACTION_DIM))
        s.age = count
        s.event = (2, step, s.tg[0], s.tg[1], target[0], target[1], 3)
        return True

    def fly(self, s, box, fingers=True, plain=False, first=False):
        """The move that takes the open hand to above the grasp place of `box` (raw actions), its rise, and the height at
        which it ends. Without `as_start`, or with plain=True: up, across, no descent, fingers held. With `as_start`:
        the fingers go back to their pose at the start of an episode while the hand moves across (not with
        fingers=False: they are there already; with first=True they do so before the hand moves at all), and the move
        ends with a descent to the height at which an episode starts."""
        o = self.opt; tower = self.tower(s)
        near = any(np.linalg.norm(s.tg[:2]-GRASP_PLACE/2-p) < o.far_clear for p in tower)
        lift = max(0., o.far_height-s.tg[2], o.far_rise if near else 0.)
        if s.goal is not None and not self.way_clear(s, box, tower):          # the way passes the tower: go over it
            top = max([s.high]+[t['xyz'][2]+BOX_HEIGHT[1]/2+.02 for t in s.scene.boxes
                                if t['count'] >= 2 and np.linalg.norm(t['xyz'][:2]-s.goal) <= o.far_clear])
            lift = max(lift, top+o.far_over-s.tg[2])
        if plain or not o.as_start:
            return transit(box[:2]+GRASP_PLACE-s.tg[:2], lift, o.far_speed, drop=0.), lift, s.tg[2]+lift
        drop = max(s.tg[2]+lift-START[2], 0.)
        move = transit(box[:2]+GRASP_PLACE-s.tg[:2], lift, o.far_speed, drop=drop)
        if fingers:
            turn = (START[3:]-s.tg[3:])/SCALE[3:]; n = max(int(np.ceil(np.abs(turn).max()-1e-9)), OPEN_STEPS)
            if first:                                         # open the hand where it is, then go
                up, move = 0, np.concatenate([np.zeros((n, RAW_ACTION_DIM)), move])
            else:
                up = int(np.ceil(lift/SCALE[2]-1e-9))         # the fingers open once the hand has risen
                move = np.concatenate([move, np.zeros((max(up+n-len(move), 0), RAW_ACTION_DIM))])
            move[up:up+n, 3:] = turn/n
            s.grip = np.zeros(22)                             # the finger targets end at the start pose itself
        return move, lift, s.tg[2]+lift-drop

    # ------------------------------------------------------------------ the correction
    def refine(self, states, blocks, best, pred):
        if not self.aiming:
            return
        for i, s in enumerate(states):
            if s.dead:
                continue
            raw = np.clip(blocks[i, best[i]].float().cpu().numpy().astype(np.float64)*self.a_std+self.a_mean, -1, 1)
            chosen = (list(s.queue), s.age)                   # what the planner itself decided
            if not self.guard(s, 'the correction', self._refine, s, raw.reshape(-1, RAW_ACTION_DIM)):
                s.queue, s.age = chosen
            elif not self.guard(s, 'the next block', self.touch, s):
                s.queue, s.age = chosen

    def guard(self, s, part, fn, *args):
        """Run one part of this layer for one episode. If it raises an error, say so on stderr, switch the layer off for
        the rest of that episode (what the planner itself chooses is then executed unchanged) and return False: an
        error in the added code must not stop an evaluation."""
        try:
            fn(*args)
            return True
        except Exception:
            self.errors += 1; s.dead = True
            if self.errors <= 5:
                print(f'[aim] error {self.errors} in {part} at block {s.t}: the rest of this episode runs without the aim layer\n'
                      f'{traceback.format_exc()}', file=sys.stderr, flush=True)
            return False

    def _refine(self, s, raw):
        """One episode's part of refine(): raw (n, 25) is the chosen plan as raw actions."""
        o = self.opt
        plan = integrate(s.tg, raw); c = closedness(plan, s.grip)
        kind = step = 0; target = far = s.aimed = None
        if o.recover > 0 and s.closed_at is not None and s.empty >= o.recover and o.aim_grasp == 'see':
            fingers = (START[3:]-s.tg[3:])/SCALE[3:]      # the closed hand holds nothing: open it, and go to a box
            s.grip = np.zeros(22)
            n = max(int(np.ceil(np.abs(fingers).max()-1e-9)), 1)
            move = np.zeros((n, RAW_ACTION_DIM)); move[:, 3:] = fingers/n
            box = self.far_target(s, s.tg[:2], 1.)
            if box is not None:
                move = np.concatenate([move, self.fly(s, box, fingers=False)[0]])
            move = np.concatenate([move, np.zeros((-len(move) % STRIDE, RAW_ACTION_DIM))])
            s.queue = list(move.astype(np.float32).reshape(-1, STRIDE, RAW_ACTION_DIM))
            s.age, s.gave_up, s.empty = len(s.queue), True, 0
            t = box[:2]+GRASP_PLACE if box is not None else (np.nan, np.nan)
            s.event = (4, len(move), s.tg[0], s.tg[1], t[0], t[1], 4)
            return
        if o.first_fly and not s.begun:
            s.begun = True
            box = self.first_box(s) if o.as_start and s.scene is not None and not s.closings and s.closed_at is None else None
            if box is not None:                           # begin as every later box is begun: from above it, hand open
                move = self.fly(s, box, fingers=False)[0]
                move = np.concatenate([move, np.zeros((-len(move) % STRIDE, RAW_ACTION_DIM))])
                s.queue = list(move.astype(np.float32).reshape(-1, STRIDE, RAW_ACTION_DIM))
                s.age = len(s.queue)
                s.event = (5, len(move), s.tg[0], s.tg[1], box[0]+GRASP_PLACE[0], box[1]+GRASP_PLACE[1], 5)
                return
        if o.leave_after > 0 and s.left is not None and s.closed_at is None:           # a box has just been put down
            if s.tg[2]-s.left[1] >= o.leave_rise or (s.t-s.left[0])*STRIDE >= o.leave_after:
                s.left = None
                box = self.far_target(s, s.tg[:2], 1.) if o.aim_grasp == 'see' else None
                if box is not None:                       # go to the next box; the policy goes on from above it
                    move, lift, end = self.fly(s, box, first=o.leave_open)
                    drop = end-(box[2]+GRASP_ABOVE+o.leave_above)
                    if o.leave_above > 0 and drop > 0:    # come down to just above the height of a grasp
                        move = np.concatenate([move, transit(np.zeros(2), 0., 1., drop=drop)])
                    move = np.concatenate([move, np.zeros((-len(move) % STRIDE, RAW_ACTION_DIM))])
                    s.queue = list(move.astype(np.float32).reshape(-1, STRIDE, RAW_ACTION_DIM))
                    s.age = len(s.queue)
                    s.event = (3, len(move), s.tg[0], s.tg[1], box[0]+GRASP_PLACE[0], box[1]+GRASP_PLACE[1], 3)
                    return
        if o.carry_fly and s.haul >= 0 and s.closed_at is not None and s.goal is not None and not s.gave_up \
                and o.aim_release == 'see' and self.haul(s, raw, c):
            return
        if o.aim_release != 'off' and self.carrying(s) and c[0] > OPEN_FROM:
            step = first_stay(c < OPEN)
            above = s.tg[2]-plan[step, 2] >= o.release_height if step > 0 else False
            if 0 < step <= o.release_lead and (above or o.release_far > 0):
                kind, lo, hi, keep = 2, o.release_min, o.release_max, o.release_keep
                s.top = None
                target = self.release_target(s, plan[step, :2])
                if not above:
                    hi = -1.                              # too low for the plain sideways move
        elif o.aim_grasp != 'off' and s.closed_at is None and c[0] < CLOSE_FROM:
            step = first_stay(c > CLOSE)
            above = s.tg[2]-plan[step, 2] >= o.grasp_height if step > 0 else False
            if 0 < step <= o.grasp_lead and (above or o.grasp_far > 0):
                kind, lo, hi, keep = 1, o.grasp_min, o.grasp_max, o.grasp_keep
                target = self.grasp_target(s, plan[step, :2])
                if target is None and o.grasp_far > 0 and o.aim_grasp == 'see':
                    far = self.far_target(s, plan[step, :2], o.grasp_far)
                if not above:
                    hi = -1.                              # too low for a sideways move (the log still gets the target)
        if not kind:
            return
        place = plan[step, :2]; acted = 0; fit = None
        box = far if far is not None else s.aimed
        if o.lower_min > 0 and kind == 1 and box is not None:                 # the height at which the fingers should close
            fit = BOX_HEIGHT[int(box[2] >= .035)]/2+GRASP_ABOVE               # the box stands on the table
        if far is not None and o.as_start and np.linalg.norm(far[:2]+GRASP_PLACE-s.tg[:2]) > HERE:
            move = self.fly(s, far)[0]                    # nothing where the plan closes the hand: start again above a box
            move = np.concatenate([move, np.zeros((-len(move) % STRIDE, RAW_ACTION_DIM))])
            s.queue = list(move.astype(np.float32).reshape(-1, STRIDE, RAW_ACTION_DIM))
            s.age, acted, target, step = len(s.queue), 2, far[:2]+GRASP_PLACE, len(move)
            s.left = None                                 # the hand is taken away from the tower here: leave_after has nothing left to do
        elif far is not None:                             # nothing where the plan closes the hand: go to a box, then play the plan
            move, lift, _ = self.fly(s, far, plain=True)
            rest = raw.copy(); rest[:step, :2] = 0.       # ... straight down: until the closing only its height and finger commands
            drop, wait = lift, 0                          # come down again; and if the plan would close the fingers at a
            if fit is not None:                           # height that does not fit this box, by as much as it takes:
                still = max(step-LOWER_END, 0)            # at the fitting height LOWER_END steps before the fingers close,
                drop = lift+plan[still, 2]-fit            # and at rest from then on
                rest[still:step, 2] = 0.; wait = max(LOWER_END-step, 0)
            elif abs(plan[step, 2]-far[2]-GRASP_ABOVE) > .02:
                drop = lift+plan[step, 2]-far[2]-GRASP_ABOVE
            down = transit(np.zeros(2), 0., 1., drop=drop) if drop >= 0 else transit(np.zeros(2), -drop, 1., drop=0.)
            detour = np.concatenate([move, down, np.zeros((wait, RAW_ACTION_DIM))]); new = np.concatenate([detour, rest])
            count = min(-(-(len(detour)+step+o.after)//STRIDE), len(new)//STRIDE)
            if o.no_rise:
                new[len(detour)+step:, 2] = np.minimum(new[len(detour)+step:, 2], 0.)
            s.queue = list(new[:count*STRIDE].astype(np.float32).reshape(count, STRIDE, RAW_ACTION_DIM))
            s.age, acted, target, step = count, 2, far[:2]+GRASP_PLACE, step+len(detour)
        elif target is not None and (o.aim_release if kind == 2 else o.aim_grasp) != 'log':
            gap = float(np.linalg.norm(target-place))
            high = int(np.argmax(plan[:step+1, 2]-plan[step, 2] < keep))      # steps before the wrist gets that low
            shift = lo <= gap <= hi and high*SCALE[0]*0.8 >= gap              # enough steps left to cover the distance
            sink = plan[step, 2]-fit if fit is not None and step >= LOWER_END+3 else 0.     # the plan closes this much too high
            if shift or (gap < lo and sink > o.lower_min):
                new = slide(raw, target-place, min(o.slide_steps, high)) if shift else raw.copy()
                if sink > o.lower_min:                    # at the fitting height LOWER_END steps before the closing, then at rest
                    still = step-LOWER_END
                    new = slide(new, (0., 0., fit-plan[still, 2]), min(o.slide_steps, still))
                    new[still:step, 2] = 0.; s.sunk = float(sink)
                count = min(-(-(step+o.after)//STRIDE), len(new)//STRIDE)
                if o.no_rise and kind == 1:
                    new[step:, 2] = np.minimum(new[step:, 2], 0.)
                s.queue = list(new[:count*STRIDE].astype(np.float32).reshape(count, STRIDE, RAW_ACTION_DIM))
                s.age, acted = count, 1
            elif kind == 2 and lo <= gap <= o.release_far and s.top is not None:
                half = (s.cargo[1] if s.cargo is not None else .085)/2            # raise the box until it clears the top box
                lift = max(0., s.top[2]+.0425+half+CARRY_BELOW+.025-s.tg[2])
                detour = transit(target-s.tg[:2], lift, o.carry_speed)            # up, across, down again by as much
                rest = raw.copy(); rest[:step, :2] = 0.                           # then the plan, straight down
                new = np.concatenate([detour, rest])
                count = min(-(-(len(detour)+step+o.after)//STRIDE), len(new)//STRIDE)
                s.queue = list(new[:count*STRIDE].astype(np.float32).reshape(count, STRIDE, RAW_ACTION_DIM))
                s.age, acted, step = count, 2, step+len(detour)
        t = target if target is not None else (np.nan, np.nan)
        s.event = (kind, step, place[0], place[1], t[0], t[1], acted)

    def watch(self, s, frame):
        """Take in one camera picture."""
        s.scene.update(frame)
        if not s.closings:                                    # nothing has been moved yet: where the boxes stand
            s.origin = [xyz[:2].copy() for xyz in s.scene.on_table()]
            if self.opt.carry_fly:                            # ... and which colours are 55 and which 85 mm high
                four = [(colour, xyz) for colour, xyz in s.scene.known() if see.TABLE_LEVEL[0] <= xyz[2] <= see.TABLE_LEVEL[1]]
                if len(four) == 4:
                    s.kinds = {}
                    for colour, xyz in four:
                        s.kinds.setdefault(colour, []).append(BOX_HEIGHT[int(xyz[2] >= .035)])
        if self.opt.find_cargo:
            self.watch_cargo(s)
        if self.opt.recover > 0 or self.opt.carry_fly:
            self.watch_empty(s)
        if s.haul > 0 and s.empty >= 2:                       # carry_fly: the box is no longer in the hand
            s.queue, s.haul = [], -1

    def step(self, slots, frames):
        """One block for the listed slots (BatchedPlanner.step with this layer around it), made safe to hand out.

        The course evaluator runs all the episodes of a sampler seed in one pool and writes its report only when every
        one of them has finished, so an error raised in a single episode would lose them all; and the simulator raises
        one for an action that is not finite or lies outside [-1, 1]. As a last resort, therefore: if the planner raises
        an error or produces an action that is not finite, the episodes of this call stand still for the block (zero
        actions), go on without the added layer and plan afresh at the next block, and the error is printed on stderr;
        and whatever is handed out is clipped to [-1, 1]. For a block that is finite and within range, which is every
        block of every recorded run (the simulator would have stopped the run otherwise), the clipping changes nothing."""
        before = {slot: len(self.slots[slot].executed) for slot in slots if slot in self.slots}
        try:
            out = self._step(slots, frames)
            if not np.isfinite(out).all():
                raise FloatingPointError('the planner produced an action that is not finite')
        except Exception:
            self.errors += 1
            if self.errors <= 5:
                print(f'[aim] error {self.errors} in the planner: the episodes of this call stand still for one block and go on '
                      f'without the aim layer\n{traceback.format_exc()}', file=sys.stderr, flush=True)
            out = np.zeros((len(slots), STRIDE, RAW_ACTION_DIM), np.float32)
            still = torch.from_numpy((out[0].reshape(-1)-self.a_mean)/self.a_std).to(self.device)
            for slot in slots:
                s = self.slots[slot]
                s.queue, s.dead = [], True
                if len(s.executed) > before[slot]:            # what was booked for this block is not what is handed out
                    s.executed[-1] = still
                else:
                    s.executed.append(still); s.t += 1
        return np.clip(out, -1., 1.)

    def _step(self, slots, frames):
        if self.seeing:
            for slot, frame in zip(slots, np.asarray(frames)):
                s = self.slots[slot]
                if s.scene is not None and not s.dead:
                    if self.guard(s, 'the pictures', self.watch, s, frame) and s.queue:      # a block decided earlier is next
                        queued = list(s.queue)
                        if not self.guard(s, 'the next block', self.touch, s):
                            s.queue = queued
        out = super().step(slots, frames)
        if self.aiming:
            for i, slot in enumerate(slots):
                s = self.slots[slot]
                if not s.dead:
                    self.guard(s, 'the bookkeeping', self.advance, s, out[i])
        return out
