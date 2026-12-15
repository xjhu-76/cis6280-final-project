"""Where are the boxes and the hand? Hand-written image processing for the aim correction (project addition).

Input: the camera picture the agent receives every 0.5 s (two 128 x 128 views side by side). Nothing is read
from the simulator. The method:

    1. Colour. Every box is painted in one of three fixed colours and the hand is white; a pixel's hue and
       saturation change little with the lighting (how much, and what the ranges allow for, is said at HUES
       below), so a threshold on them finds the pixels of each colour.
    2. Blobs. Connected pixels of one colour form a blob; its centre of mass is taken as the picture of the
       box's centre.
    3. Two views. Each camera gives a line of sight through the blob's centre. Where the lines of the two
       cameras (nearly) meet is the box's place in the room. How far the lines miss each other ("gap") says
       how much the pair can be trusted.
    4. Memory. `Scene` keeps the boxes seen so far in an episode, so that a box hidden behind the hand is still
       known, and forgets a box once the cameras see its place empty.
    5. A box in the hand (`find_box`). The hand hides part of it, so the centre of the visible pixels is off by more
       than a centimetre. Instead the outline that a box of this size would have at a guessed place is drawn into
       each view and slid until it covers the visible pixels of the box's colour without covering background
       (pixels of the hand count neither way); the two views' shifts correct the guess.

Constants. They are the same in every scene and say nothing about where anything is in a particular scene:
    - the two cameras' positions, directions and opening angle (cube_pick/sharpa.py, cube_pick/mixed_stacking.py);
    - the three box colours (cube_pick/mixed_stacking.py, MATERIALS) and the white of the hand;
    - HAND_AT_START, measured once offline (analysis/aim/calibrate.py, from the first pictures of 100 stored
      episodes and the task's rule that the hand starts over a box): how far the centre of the white blob is from
      the wrist while the hand is in the pose in which every episode starts.

Checked against the simulator's true box places on stored episodes (analysis only, analysis/aim/check_see.py).
"""
from itertools import permutations

import numpy as np
from scipy import ndimage
from scipy.signal import correlate2d

RES = 128
FOCAL = RES/2/np.tan(np.radians(58)/2)          # pixels; the cameras' vertical opening angle is 58 degrees
CENTRE = (RES-1)/2


def _camera(pos, xyaxes):
    x, y = np.array(xyaxes[:3], float), np.array(xyaxes[3:], float)
    x /= np.linalg.norm(x); y -= x*(x @ y); y /= np.linalg.norm(y)
    return np.array(pos, float), np.stack([x, y, np.cross(x, y)])       # position; rows = right, up, backward


CAMERAS = (_camera((.48, -.65, .58), (.804, .594, 0, -.330, .447, .831)),         # 'front', left half of the picture
           _camera((-.50, -.55, .52), (.740, -.673, 0, .363, .399, .842)))        # 'side', right half
# colour: (lowest hue, highest hue in degrees, lowest saturation). Box paints are (.20 .55 .90), (.95 .48 .12), (.64 .30 .80).
# The hue range of each box colour, read off the histogram of the hues of strongly coloured pixels in stored pictures of
# baseline episodes (pictures alone, no simulator state). A face in full light is so bright that one colour channel
# saturates, which shifts its hue: orange towards yellow (up to 45), blue towards cyan (down to 186), purple towards
# magenta (up to 301). The ranges include those tails; with narrower ones the top face of a tall box in full light was
# not seen and the box was measured 8 mm too low. Other things in the picture: the table, whose colour differs from
# scene to scene (any hue; in the first pictures of the 300 validation scenes its saturation stayed below .44, under the
# thresholds here, and its brightness below .45, under the hand's), and the goal zone (hue 153-160).
HUES = dict(blue=(186, 222, .6), orange=(16, 46, .7), purple=(268, 302, .5))
COLOURS = tuple(HUES)
MIN_VALUE = .35                                 # darker pixels are not classified
HAND = (.2, .55)                                # the hand: saturation below, brightness above
MIN_AREA, MIN_HAND_AREA = 8, 40                 # pixels
SPECK = 6                                       # a hand-coloured patch of fewer pixels than this is not the hand: on the edge of a
#                                                 purple box the box colour and the background mix into one or two pale pixels.
#                                                 In the first pictures of the 300 validation scenes such patches have 1 to 4
#                                                 pixels and the smallest piece of the hand has 18 (pictures alone).
MAX_GAP, CLEAN_GAP = .010, .004                 # metres: lines of sight that miss by more are not paired / not trusted
HEIGHTS = (.005, .40)                           # a box centre lower or higher than this is not believed
TABLE_LEVEL = (.019, .051)                      # a box standing on the table has its centre between these heights (boxes are 55 or 85 mm high)
START_OVER_BOX = np.array([.115, 0.])            # box centre minus wrist at the start of every episode (the reset of
#                                                  cube_pick/sharpa.py with the grasp centre of cube_pick/whole_hand.py)
HAND_AT_START = np.array([.0790, .0101, -.0104])   # analysis/aim/calibrate.py (pictures and actions only)
S8 = np.ones((3, 3), bool)


def project(camera, point):
    """World point(s) (..., 3) -> pixel (..., 2) = (column, row)."""
    p = (np.asarray(point, float)-camera[0]) @ camera[1].T
    return np.stack([CENTRE+FOCAL*p[..., 0]/-p[..., 2], CENTRE-FOCAL*p[..., 1]/-p[..., 2]], -1)


def sight(camera, pixel):
    """The line of sight through a pixel (column, row): (start, unit direction)."""
    d = np.array([(pixel[0]-CENTRE)/FOCAL, -(pixel[1]-CENTRE)/FOCAL, -1.]) @ camera[1]
    return camera[0], d/np.linalg.norm(d)


def meet(a, b):
    """The point half-way between two lines of sight where they are closest, and how far they miss each other."""
    (p, d), (q, e) = a, b
    s = np.linalg.lstsq(np.stack([d, -e], 1), q-p, rcond=None)[0]
    x, y = p+s[0]*d, q+s[1]*e
    return (x+y)/2, float(np.linalg.norm(x-y))


def classify(frame):
    """Picture (128, 256, 3) uint8 -> label image (128, 256): 0 nothing, 1..3 the box colours, 4 the hand."""
    a = np.asarray(frame, np.float32)/255
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    high, low = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    spread = high-low
    safe = np.maximum(spread, 1e-6)
    hue = np.where(high == r, ((g-b)/safe) % 6, np.where(high == g, (b-r)/safe+2, (r-g)/safe+4))*60
    sat = spread/np.maximum(high, 1e-6)
    out = np.zeros(high.shape, np.uint8)
    for k, name in enumerate(COLOURS):
        lo, hi, smin = HUES[name]
        out[(hue >= lo) & (hue <= hi) & (sat >= smin) & (high > MIN_VALUE)] = k+1
    out[(sat < HAND[0]) & (high > HAND[1])] = 4
    for view in (out[:, :RES], out[:, RES:]):               # hand-coloured specks are not the hand
        parts, n = ndimage.label(view == 4, structure=S8)
        if n > 1:
            small = np.flatnonzero(ndimage.sum(view == 4, parts, np.arange(1, n+1)) < SPECK)+1
            if len(small):
                view[np.isin(parts, small)] = 0
    return out


def _blobs(labels, k, min_area, convex=False):
    """Blobs of class k in one view: list of (centre (column, row), area, next to the hand or the border, next to
    another box colour). convex=True: the centre is that of the blob's convex hull. The picture of a box is convex,
    so this puts back the pixels that a shadow on the box (the hand's, mostly on its top face) left unclassified;
    without it the centre of such a box comes out up to 12 mm too low."""
    mask = labels == k
    if not mask.any():
        return []
    parts, n = ndimage.label(mask, structure=S8)
    out = []
    for i, where in enumerate(ndimage.find_objects(parts)):
        m = parts[where] == i+1
        area = int(m.sum())
        if area < min_area:
            continue
        rows, cols = np.nonzero(m)
        if convex:
            poly = _hull(np.stack([cols, rows], 1))
            if len(poly) >= 3:
                grid_rows, grid_cols = np.mgrid[0:m.shape[0], 0:m.shape[1]]
                inside = np.ones(m.shape, bool)
                for a, b in zip(poly, np.roll(poly, -1, 0)):
                    inside &= (b[0]-a[0])*(grid_rows-a[1])-(b[1]-a[1])*(grid_cols-a[0]) >= 0
                if inside.sum() >= area:
                    rows, cols = np.nonzero(inside)
        centre = np.array([cols.mean()+where[1].start, rows.mean()+where[0].start])
        r0, r1, c0, c1 = where[0].start, where[0].stop, where[1].start, where[1].stop
        border = r0 == 0 or c0 == 0 or r1 == RES or c1 == RES
        wide = (slice(max(r0-1, 0), min(r1+1, RES)), slice(max(c0-1, 0), min(c1+1, RES)))      # the blob and one pixel around it
        around = ndimage.binary_dilation(parts[wide] == i+1, structure=S8)
        near = labels[wide][around]
        out.append((centre, area, border or bool((near == 4).any()), bool(((near > 0) & (near < 4) & (near != k)).any())))
    return out


def look(frame):
    """One picture -> (boxes, hand, labels).

    boxes: list of dict(colour, xyz, gap, clean, free). `free`: no hand pixel next to the blob in either view and
    the blob does not touch the picture's border. `clean`: free, no blob of another colour next to it, and the two
    lines of sight miss by less than CLEAN_GAP. hand: xyz of the centre of the white blob, or None.
    labels: the two views' label images (for `Scene`).
    """
    labels = classify(frame)
    views = [labels[:, :RES], labels[:, RES:]]
    boxes = []
    for k, name in enumerate(COLOURS):
        found = [[(centre, taken, other) for centre, _, taken, other in _blobs(v, k+1, MIN_AREA, convex=True)] for v in views]
        if not found[0] or not found[1]:
            continue
        pairs = {}
        for i, a in enumerate(found[0]):
            for j, b in enumerate(found[1]):
                xyz, gap = meet(sight(CAMERAS[0], a[0]), sight(CAMERAS[1], b[0]))
                believable = gap <= MAX_GAP and HEIGHTS[0] <= xyz[2] <= HEIGHTS[1]
                pairs[i, j] = (xyz, gap, believable)
        # two boxes of one colour: take the pairing of blobs across the views with the most believable pairs, then the smallest gaps
        n0, n1 = len(found[0]), len(found[1])
        best = None
        if n0 <= 4 and n1 <= 4:
            few, many, swap = (range(n0), range(n1), False) if n0 <= n1 else (range(n1), range(n0), True)
            for chosen in permutations(many, len(few)):
                match = [(j, i) if swap else (i, j) for i, j in zip(few, chosen)]
                score = (-sum(pairs[m][2] for m in match), sum(pairs[m][1] for m in match if pairs[m][2]))
                if best is None or score < best[0]:
                    best = (score, match)
        for i, j in (best[1] if best else []):
            xyz, gap, believable = pairs[i, j]
            if believable:
                a, b = found[0][i], found[1][j]
                free = not (a[1] or b[1])
                boxes.append(dict(colour=name, xyz=xyz, gap=gap, free=free, clean=free and not (a[2] or b[2]) and gap <= CLEAN_GAP))
    hand = None
    parts = [max(_blobs(v, 4, MIN_HAND_AREA), key=lambda x: x[1], default=None) for v in views]
    if parts[0] is not None and parts[1] is not None:
        xyz, gap = meet(sight(CAMERAS[0], parts[0][0]), sight(CAMERAS[1], parts[1][0]))
        if gap <= 3*MAX_GAP:
            hand = xyz
    return boxes, hand, views


_CORNERS = np.array([(a, b, c) for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)])


def _hull(points):
    """Convex hull of a few 2-D points, counter-clockwise in (column, row)."""
    pts = sorted(map(tuple, points))

    def half(seq):
        out = []
        for q in seq:
            while len(out) >= 2 and (out[-1][0]-out[-2][0])*(q[1]-out[-2][1])-(out[-1][1]-out[-2][1])*(q[0]-out[-2][0]) <= 0:
                out.pop()
            out.append(q)
        return out
    return np.array(half(pts)[:-1]+half(pts[::-1])[:-1])


def outline(camera, centre, size, window):
    """Mask of the picture of an upright box (centre xyz, size = its three edge lengths) in the pixel window
    (first row, last row + 1, first column, last column + 1)."""
    poly = _hull(project(camera, centre+_CORNERS*size))
    rows, cols = np.mgrid[window[0]:window[1], window[2]:window[3]]
    inside = np.ones(rows.shape, bool)
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        inside &= (b[0]-a[0])*(rows-a[1])-(b[1]-a[1])*(cols-a[0]) >= 0
    return inside


def box_pixels(views, centre, size):
    """How many pixels of a box colour (any of the three) each view shows inside the outline of an upright box with
    these edge lengths at `centre`: [front, side]. Near zero in both views = there is no box there."""
    out = []
    for camera, view in zip(CAMERAS, views):
        px = project(camera, centre+_CORNERS*size)
        r0, r1 = int(max(np.floor(px[:, 1].min()), 0)), int(min(np.ceil(px[:, 1].max())+1, RES))
        c0, c1 = int(max(np.floor(px[:, 0].min()), 0)), int(min(np.ceil(px[:, 0].max())+1, RES))
        if r0 >= r1 or c0 >= c1:
            out.append(0); continue
        crop = view[r0:r1, c0:c1]
        out.append(int((outline(camera, centre, size, (r0, r1, c0, c1)) & (crop >= 1) & (crop <= len(COLOURS))).sum()))
    return out


def find_box(views, colour, guess, size, reach=6, rounds=2):
    """Place (xyz) of a box of this colour and size that the hand may partly hide, near `guess`; or None.

    views: the two label images from `look`. In each view the outline of the box at the current guess is shifted by
    up to `reach` pixels each way; a shift scores +1 for every pixel of the box's colour it covers, -1 for every
    such pixel it leaves out and -1 for every background pixel it covers. The best shifts of the two views (four
    numbers) give the correction of the three coordinates by least squares. Returns (xyz, quality); quality is the
    score as a share of the box-coloured pixels, 1 = perfect.
    """
    k, p, quality = COLOURS.index(colour)+1, np.array(guess, float), 0.
    for _ in range(rounds):
        shifts, jac, quality = [], [], 0.
        for camera, view in zip(CAMERAS, views):
            col, row = np.rint(project(camera, p)).astype(int)
            half = 14+reach
            r0, r1, c0, c1 = max(row-half, 0), min(row+half, RES), max(col-half, 0), min(col+half, RES)
            if r1-r0 < 2*reach+8 or c1-c0 < 2*reach+8:
                return None
            shape = outline(camera, p, size, (r0, r1, c0, c1))
            window = view[r0:r1, c0:c1]
            own = window == k
            total = int(own.sum())
            if total < 6 or not shape.any():
                return None
            weight = 2.*own-((window != k) & (window != 4))
            rows, cols = np.nonzero(shape)
            a, b, c, d = rows.min(), rows.max()+1, cols.min(), cols.max()+1          # the outline's own box inside the window
            score = correlate2d(weight, shape[a:b, c:d].astype(float), mode='valid')-total    # [i, j]: outline moved to row i, column j
            lo_r, hi_r, lo_c, hi_c = max(a-reach, 0), min(a+reach, score.shape[0]-1), max(c-reach, 0), min(c+reach, score.shape[1]-1)
            part = score[lo_r:hi_r+1, lo_c:hi_c+1]
            i, j = np.unravel_index(part.argmax(), part.shape)
            i, j = i+lo_r, j+lo_c
            quality += score[i, j]/total/2

            def peak(x, y, z):                                   # where a parabola through three scores has its top
                bend = x-2*y+z
                return 0. if bend >= 0 else float(np.clip(.5*(x-z)/bend, -.5, .5))
            di = peak(score[i-1, j], score[i, j], score[i+1, j]) if lo_r < i < hi_r else 0.
            dj = peak(score[i, j-1], score[i, j], score[i, j+1]) if lo_c < j < hi_c else 0.
            shifts += [j-c+dj, i-a+di]
            base = project(camera, p)
            jac.append(np.stack([(project(camera, p+step)-base)/1e-4 for step in np.eye(3)*1e-4], 1))    # (2, 3)
        p = p+np.linalg.lstsq(np.concatenate(jac), np.array(shifts), rcond=None)[0]
    return p, quality


def tower_place(goal_frames):
    """Where the finished tower stands (xy, metres), read from the episode's subgoal pictures; or None.

    A box whose centre is above table level stands on another box or is in the hand. With no hand pixel next to its
    blob in either view (`free`) it is not in the hand, so it is part of the tower that the reference episode builds.
    The median place of all such sightings over the subgoal pictures is taken as the tower's place.
    """
    seen = [b['xyz'][:2] for frame in np.asarray(goal_frames) for b in look(frame)[0] if b['free'] and b['xyz'][2] > TABLE_LEVEL[1]]
    return np.median(np.array(seen), axis=0) if seen else None


def wrist_at_start(frame, how='hand'):
    """Where the wrist is in the first picture of an episode (xy, metres), or None if it cannot be told.

    how='hand': the centre of the white blob minus HAND_AT_START (the median of how='box' over 100 stored episodes,
                analysis/aim/calibrate.py; less noisy than how='box' on a single picture).
    how='box':  every episode starts with the hand placed over a box, the wrist START_OVER_BOX behind the box's centre
                (cube_pick/sharpa.py, cube_pick/whole_hand.py). The box nearest to the white blob is that box. No
                measured constant.
    """
    boxes, hand, _ = look(frame)
    if hand is None:
        return None
    if how == 'hand':
        return hand[:2]-HAND_AT_START[:2]
    under = [b['xyz'] for b in boxes if TABLE_LEVEL[0] <= b['xyz'][2] <= TABLE_LEVEL[1] and b['gap'] <= CLEAN_GAP
             and np.linalg.norm(b['xyz'][:2]-hand[:2]) <= .08]
    if not under:
        return None
    return min(under, key=lambda x: np.linalg.norm(x[:2]-hand[:2]))[:2]-START_OVER_BOX


class Scene:
    """The boxes one episode has shown so far.

    A box enters the memory when it is seen `free` (see `look`) with lines of sight that miss by less than FREE_GAP.
    Its place is the average of its `clean` sightings; if it has none (a box standing on or under another one is
    never clean, because the blobs touch), the average of its free sightings. A remembered box is dropped when a
    camera looks at its place and sees neither its colour nor the hand (the box has been taken or pushed away).
    A box hidden by the hand stays in the memory. Two remembered boxes of one colour whose places overlap are one
    box (a box half in the shadow of the hand is first measured too low, and later, in full view, 1 to 2 cm from
    there): only the one seen last is kept.
    """
    SAME = .015             # a sighting this close (m) to a remembered box of its colour is that box
    MOVED = .004            # ... and if it is farther than this from the remembered place, the box has moved: start again
    AVERAGE = 6             # the place is the running average of about this many sightings
    GONE = 2                # dropped after this many pictures in a row that show its place empty
    FREE_GAP = .006
    BELOW = .035            # a box "stands on" a lower box whose centre is within this distance horizontally
    OVERLAP = (.03, .04)    # two boxes cannot be nearer than this horizontally and at the same time vertically (they are
    #                         50 to 60 mm wide and at least 55 mm high)

    def __init__(self):
        self.boxes = []     # dict(colour, xyz, count, clean, missing): count / clean = number of free / clean sightings
        self.frames = 0
        self.views = None   # the label images of the latest picture
        self.sightings = [] # what `look` found in the latest picture (free or not)

    def update(self, frame):
        boxes, hand, views = look(frame)
        self.frames += 1
        self.views = views
        self.sightings = boxes
        seen = set()
        for b in boxes:
            if not b['free'] or b['gap'] > self.FREE_GAP:
                continue
            near = [t for t in self.boxes if t['colour'] == b['colour'] and np.linalg.norm(t['xyz']-b['xyz']) <= self.SAME]
            if not near:
                self.boxes.append(dict(colour=b['colour'], xyz=b['xyz'].copy(), count=1, clean=int(b['clean']), missing=0,
                                       last=self.frames))
                seen.add(id(self.boxes[-1]))
                continue
            t = min(near, key=lambda t: np.linalg.norm(t['xyz']-b['xyz']))
            if np.linalg.norm(t['xyz']-b['xyz']) > self.MOVED and (b['clean'] or not t['clean']):
                t.update(xyz=b['xyz'].copy(), count=0, clean=0)
            t['count'] += 1
            if b['clean']:
                t['clean'] += 1
                t['xyz'] = b['xyz'].copy() if t['clean'] == 1 else t['xyz']+(b['xyz']-t['xyz'])/min(t['clean'], self.AVERAGE)
            elif not t['clean']:
                t['xyz'] = t['xyz']+(b['xyz']-t['xyz'])/min(t['count'], self.AVERAGE)
            t['missing'], t['last'] = 0, self.frames
            seen.add(id(t))
        keep = []
        for t in self.boxes:
            if id(t) not in seen:
                k, empty, hidden = COLOURS.index(t['colour'])+1, False, False
                for camera, view in zip(CAMERAS, views):
                    col, row = np.rint(project(camera, t['xyz'])).astype(int)
                    if not (3 <= col < RES-3 and 3 <= row < RES-3):
                        continue
                    if (view[row-3:row+4, col-3:col+4] == 4).any():
                        hidden = True
                    elif not (view[row-1:row+2, col-1:col+2] == k).any():
                        empty = True
                t['missing'] = t['missing']+1 if empty and not hidden else 0
            if t['missing'] < self.GONE:
                keep.append(t)
        self.boxes = [t for t in keep if not any(
            u is not t and u['colour'] == t['colour'] and u['last'] > t['last'] and abs(u['xyz'][2]-t['xyz'][2]) < self.OVERLAP[1]
            and np.linalg.norm(u['xyz'][:2]-t['xyz'][:2]) < self.OVERLAP[0] for u in keep)]
        return boxes, hand

    def known(self, sightings=2):
        """Remembered boxes that were seen clean at least `sightings` times: list of (colour, xyz)."""
        return [(t['colour'], t['xyz']) for t in self.boxes if t['clean'] >= sightings]

    def top_near(self, xy, radius, sightings=2):
        """xyz of the highest remembered box within `radius` (m, horizontally) of xy that stands on something, or None.

        "Stands on something": its centre is at table level, or another remembered box is below it. Two lines of
        sight that belong to two different boxes of one colour can meet in mid-air; such a box has nothing below it.
        """
        seen = [t['xyz'] for t in self.boxes if t['count'] >= sightings]
        near = sorted((x for x in seen if np.linalg.norm(x[:2]-xy) <= radius), key=lambda x: -x[2])
        for x in near:
            if x[2] <= TABLE_LEVEL[1] or any(y[2] < x[2]-.02 and np.linalg.norm(y[:2]-x[:2]) <= self.BELOW for y in seen):
                return x
        return None

    def on_table(self, sightings=2):
        """Places (xyz) of the remembered boxes that stand on the table and were seen clean."""
        return [xyz for _, xyz in self.known(sightings) if TABLE_LEVEL[0] <= xyz[2] <= TABLE_LEVEL[1]]
