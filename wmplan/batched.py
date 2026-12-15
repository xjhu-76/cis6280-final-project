"""The course planner, written so that ONE GPU process can plan for many episodes at the same time.

`BatchedPlanner` does, for every episode it is given, exactly what the course baseline
`assignment.training.planning.agent.GoalPlanningAgent` does every 0.5 s:

    encode the camera frame -> move on to the next subgoal picture if the scene is close enough to the current one
    -> draw `candidates` action chunks from the frozen policy -> let the frozen world model imagine each chunk
    -> keep the chunk whose imagined ending looks most like the subgoal -> execute its first block.

The difference is only bookkeeping: each running episode lives in a "slot" with its own random generator
and its own memory, and the three expensive network calls (encoder, policy, world model) are made once
for all slots together instead of once per episode. With one slot and default options the returned
actions are bit-for-bit those of GoalPlanningAgent (checked by `python -m wmplan.test_batched --tests T1`).
With several slots the numbers can differ in the last binary digits, because the GPU adds things up in a
different order for a bigger batch.

The work is split into four small methods, so that a new planner is a subclass that overrides one of them
(or a new option):

    track(state, z)                       -> which subgoal is active for this episode
    propose(pctx, generators)             -> candidate chunks from the policy, for all slots at once
    score(pred, blocks, states)           -> one cost per candidate (low = good)
    select(cost, blocks, pred, states)    -> which candidate each slot executes

Nothing here changes the frozen world model or policy weights, and in this class no action is produced by
anything but the policy's own sampler. The subclass wmplan.aim.AimPlanner, which the course agent uses by
default, edits chosen plans and adds hand-written moves through the `refine` hook; its docstring says what.
"""
import contextlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.jepa import amp_dtype, load_model
from assignment.training.training.policy import load_policy

CHOICES = dict(cost=('final', 'mean', 'min', 's', 'next', 'ordered', 'progress'), metric=('l2', 'zscore'),
               select=('argmin', 'medoid', 'coherent', 'far', 'branch'), stall_cost=('first', 'window', 'all', 'far'))


class BatchedPlanner:
    """Sample-and-rank planner for many independent episodes ("slots") at once.

    Usage:
        planner = BatchedPlanner(policy_path, world_model_path, candidates=16)
        planner.reset_slot(slot, goal_frames, init_frame, seed)     # at the start of each episode
        blocks = planner.step([slot, ...], frames)                  # every 0.5 s; (len(slots), 5, 25) raw actions

    Arguments with the same meaning as in GoalPlanningAgent: candidates (chunks drawn per replan), tau
    (how close to a subgoal counts as "reached"), generate (blocks per chunk, default the policy's 16),
    execute (blocks executed before replanning), n_steps and lag (denoising schedule of the sampler).

    Options. Every default reproduces the baseline; anything not listed here raises an error.

    temperature=1.0
        The policy's sampler starts from random noise. This multiplies that noise: below 1 the candidates
        are more alike and closer to the policy's "typical" behaviour, above 1 they are more varied.
    cost='final'
        How an imagined trajectory is compared with the active subgoal picture (always: squared distance
        between latents, smaller is better).
        'final' (baseline): only the last imagined step, `generate` blocks ahead, counts.
        'mean': the average over all imagined steps.
        'min': the closest approach at any imagined step.
        's': the average of step 8 and step 16 (0.5*(d8+d16)); needs generate == 16.
        'next': the last imagined step is compared with the subgoal AFTER the active one (the last subgoal
        stays its own successor). The tracker is unchanged; only the picture the score aims at moves on.
        'ordered': the middle imagined step should look like the active subgoal AND the last imagined step
        like the one after it (sum of the two squared distances): pass the current picture, end at the next.
        'progress': how much closer the last imagined step is than the current frame to a subgoal, as a
        fraction of that subgoal's distance from the one before it; the best value over the active subgoal
        and the `ahead` after it counts. It asks "towards which of the next few pictures does this plan
        advance most" instead of "how close to the active picture does it end", so standing still earns
        nothing and a tracker that lags behind matters less. Always uses raw latents.
    ahead=4
        See cost='progress'.
    metric='l2'
        'l2' (baseline) compares raw latents. 'zscore' first divides every latent dimension by its
        standard deviation over the training data (the policy checkpoint's z_std), so that no dimension
        dominates just because its numbers are larger. Subgoal tracking always uses the raw baseline rule.
    select='argmin'
        'argmin' (baseline) takes the cheapest candidate. 'medoid' looks at the `top` cheapest candidates
        and takes the one whose FIRST block is closest to the average first block of that group: a vote
        among the good candidates about what to do in the next 0.5 s.
        'coherent' looks at the `top` cheapest candidates and takes the one whose imagined future agrees
        best with the future imagined for the plan chosen at the previous replan. Only the later half of
        the overlapping time span is compared, so the next few seconds stay free to react. The first
        replan of an episode has no previous plan and uses argmin.
        'far' looks at the `top` cheapest candidates and takes the one whose imagined ending differs most
        from the current frame: among plans that score about equally, prefer the one that does something.
        'branch' asks what a first block is worth if the rest of the plan is drawn again: it keeps the
        `branch_top` cheapest candidates, lets the world model predict the frame after each one's first
        block, has the policy continue from that predicted frame `branch_samples` times, scores every
        continuation with the same `cost`, and executes the first block whose continuations have the
        lowest median cost. (Port of the 'branch' mode of run_planner_trials.py; cost='s' gives 'branch-s'.)
    top=8
        Group size for select='medoid', 'coherent' and 'far'.
    branch_top=4, branch_samples=3
        See select='branch'.
    stall_after=0
        0 (baseline) = off. Otherwise an episode counts as stalled once the active subgoal has not changed
        for this many 0.5 s blocks, and while stalled the candidates are scored with `stall_cost` instead
        of `cost`. The count restarts whenever the tracker moves on. Uses nothing but the tracker's index.
    stall_execute=0
        0 (baseline) = while stalled, replan after `execute` blocks like at any other time. Otherwise a plan
        chosen while stalled is followed for this many 0.5 s blocks before the next replan: commit to one
        sample long enough for it to change the situation.
    flip_after=0
        0 (baseline) = off. Otherwise, when the active subgoal has not changed for this many 0.5 s blocks,
        the tracker is moved on by one subgoal anyway ("turn the page") and the count restarts. Scoring
        stays as it is. Uses nothing but the tracker's own index.
    stall_cost='first'
        'first': no ranking at all, execute the policy's first sample (what the agent without planning does).
        'window': distance of the last imagined step to the NEAREST subgoal among the `window` before and
        after the active one. 'all': the same over every subgoal. 'far': prefer the candidate whose last
        imagined step is farthest (in latent distance) from the current frame.
    window=2
        See stall_cost='window'.
    imagine_clipped=False
        The simulator clips actions to [-1, 1], but the baseline shows the world model the unclipped
        candidates. If True, the world model sees the clipped actions, i.e. what would really be executed.
        The executed actions themselves are the same either way.
    prefix=0, prefix_noise=0.0
        The baseline draws every plan from scratch, so the policy never knows what it planned 0.5 s ago.
        With prefix=N > 0, the first N blocks of every new candidate are taken from the plan chosen at the
        previous replan (the part of it that has not been executed yet), and the policy only generates the
        blocks after them. This policy was trained with a separate noise level per block and each block
        only looks at the blocks before it, so "these blocks are already decided, continue from them" is
        something it was trained to do. Every action still comes out of the frozen policy.
        prefix_noise=0 keeps those N blocks exactly: the agent then acts on blocks it decided N steps
        earlier (it reacts N*0.5 s later, but each block was generated knowing the blocks before it).
        prefix_noise=s in (0, 1] mixes them with noise up to level s and lets the policy denoise them again:
        the old plan is a starting point that the policy may adjust to the new frame (1 = the baseline).
    record=False
        Keep a small log per slot (active subgoal, chosen candidate, lowest / median / highest cost at each
        step), returned by pop_log(slot). Logging never changes an action.

    Per-slot state (`self.slots[slot]`, a plain namespace; subclasses may add fields in reset_slot):
        generator  the slot's own random generator, seeded with the episode seed
        frames     the last <= 3 frame latents (world-model context)
        history    the last policy-context frame latents, z-scored
        executed   every executed block so far, in the policy's normalised units
        queue      blocks decided but not yet executed (non-empty only if execute > 1)
        goals, gap subgoal latents, and each one's squared distance to the previous one
        index      the active subgoal
        t          how many blocks this episode has executed (0 while the first step() is running)
        prev       imagined latents (H, 192) of the plan chosen at the last replan (select='coherent' only)
        since      how many blocks the active subgoal has stayed the same
        stalled    how many blocks of this episode were decided by the stall rule (0 if the rule is off)
        flips      how many times flip_after moved the tracker on
        age        how many blocks the plan chosen at the last replan is followed for
        carry      the plan chosen at the last replan, (H, 125) normalised action blocks (prefix > 0 only)
    """

    OPTIONS = dict(temperature=1.0, cost='final', metric='l2', select='argmin', top=8, imagine_clipped=False,
                   record=False, branch_top=4, branch_samples=3, stall_after=0, stall_cost='first', stall_execute=0, flip_after=0, window=2,
                   ahead=4, prefix=0, prefix_noise=0.0)

    def __init__(self, policy_path, world_model=None, device='cuda', candidates=16, tau=.25, generate=None,
                 execute=1, n_steps=10, lag=0, **options):
        unknown = sorted(set(options)-set(self.OPTIONS))
        if unknown:
            raise ValueError(f'{type(self).__name__}: unknown option(s) {unknown}; known: {sorted(self.OPTIONS)}')
        self.opt = SimpleNamespace(**{**self.OPTIONS, **options})
        for name, allowed in CHOICES.items():
            if getattr(self.opt, name) not in allowed:
                raise ValueError(f'{name} must be one of {allowed}, got {getattr(self.opt, name)!r}')
        self.policy, info = load_policy(policy_path, device)
        wm_path = Path(world_model or info['encoder'])
        if not wm_path.exists():
            raise FileNotFoundError(f"World-model checkpoint not found at '{wm_path}'.")
        self.encoder, _ = load_model(wm_path, device)
        self.device, self.info = str(device), info
        self._device_type = torch.device(device).type
        self._amp_dtype = amp_dtype()
        self.generate = generate or self.policy.cfg.horizon
        self.execute, self.n_steps, self.lag = execute, n_steps, lag
        if not 1 <= execute <= self.generate <= self.policy.cfg.horizon:
            raise ValueError('need 1 <= execute <= generate <= horizon')
        if self.opt.cost == 's' and self.generate != 16:
            raise ValueError("cost='s' needs generate == 16")
        if not (0 <= self.opt.prefix < self.generate and 0 <= self.opt.prefix_noise <= 1):
            raise ValueError('need 0 <= prefix < generate and 0 <= prefix_noise <= 1')
        self.candidates, self.tau = candidates, tau
        self.z_mean = torch.tensor(info['z_mean'], device=device)
        self.z_std = torch.tensor(info['z_std'], device=device)
        self.a_mean = np.asarray(info['action_mean'], np.float32)
        self.a_std = np.asarray(info['action_std'], np.float32)
        self.slots = {}

    def _autocast(self):
        if self._device_type == 'cuda':
            return torch.autocast('cuda', self._amp_dtype)
        return contextlib.nullcontext()

    @torch.no_grad()
    def _encode(self, frames):
        """uint8 frames (N, 128, 256, 3) -> latents (N, 192)."""
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    # ------------------------------------------------------------------ episodes
    def reset_slot(self, slot, goal_frames, init_frame, seed):
        """Start a new episode in `slot` (same state as GoalPlanningAgent.reset(goal_frames, init_frame, seed))."""
        s = SimpleNamespace(generator=torch.Generator(self.device).manual_seed(int(seed)),
                            frames=[], history=[], executed=[], queue=[], index=0, t=0, log=[], plan=None,
                            prev=None, since=0, stalled=0, flips=0, age=self.execute, carry=None)
        s.goals = self._encode(np.asarray(goal_frames))
        prev = torch.cat([self._encode(np.asarray(init_frame)[None]), s.goals[:-1]])
        s.gap = (s.goals-prev).square().sum(-1)
        self.slots[slot] = s
        return s

    def pop_log(self, slot):
        """The record=True log of this slot's episode so far, as arrays with one entry per step(); clears it.

        chosen is -1 at steps that did not replan; the cost columns are NaN there and when candidates == 1.
        """
        log, self.slots[slot].log = self.slots[slot].log, []
        cols = list(zip(*log)) or [[]]*5
        return dict(goal_index=np.array(cols[0], np.int32), chosen=np.array(cols[1], np.int32),
                    cost_min=np.array(cols[2], np.float32), cost_median=np.array(cols[3], np.float32),
                    cost_max=np.array(cols[4], np.float32))

    # ------------------------------------------------------------------ the four hooks
    def track(self, s, z):
        """Which subgoal is active. Baseline: move on while ||z-g_m||^2 < tau*||g_m-g_{m-1}||^2; never go back."""
        index = s.index
        while index < len(s.goals)-1 and (z-s.goals[index]).square().sum() < self.tau*s.gap[index]:
            index += 1
        return index

    def propose(self, pctx, generators, count=None, prefix=None):
        """Candidate chunks from the policy for S slots: pctx (S, context, 192) -> (S, K, H, 125), normalised.

        With `count`, pctx is (S, count, context, 192): every sequence has its own context frame(s) and
        `count` chunks are drawn per slot (used by select='branch').

        This is DFPolicy.sample written out for S*K sequences at once. Each slot's starting noise comes from
        its own generator with the same call the baseline makes, so a slot uses up exactly the random numbers
        it would use if it ran alone. Like the baseline, the policy runs in full precision (no autocast).

        `prefix` (see the option): per slot None or (m, 125) blocks that start every candidate of that slot.
        Their noise level is capped at prefix_noise, so with 0 they are never changed.
        """
        k, h = count or self.candidates, self.generate
        z = (pctx if count else pctx[:, None].expand(-1, k, -1, -1)).flatten(0, 1)
        x = torch.cat([torch.randn(k, h, self.policy.cfg.action_dim, device=z.device, generator=g)
                       for g in generators])
        if self.opt.temperature != 1:
            x = x*self.opt.temperature
        offset = torch.arange(h, device=z.device)*self.lag
        cap = None
        if prefix is not None and any(p is not None and len(p) for p in prefix):
            level = self.opt.prefix_noise
            x, cap = x.view(len(generators), k, h, -1), torch.ones(len(generators), k, h, device=z.device)
            for i, p in enumerate(prefix):
                if p is not None and len(p):
                    x[i, :, :len(p)] = (1-level)*p.to(x.dtype)+level*x[i, :, :len(p)]     # same mix as in training
                    cap[i, :, :len(p)] = level
            x, cap = x.flatten(0, 1), cap.flatten(0, 1)
        for step in range(self.n_steps+(h-1)*self.lag):
            t_now = (1-(step-offset)/self.n_steps).clamp(0, 1)
            t_next = (1-(step+1-offset)/self.n_steps).clamp(0, 1)
            if cap is not None:                      # carried-over blocks wait at their level until the rest gets there
                t_now, t_next = torch.minimum(t_now, cap), torch.minimum(t_next, cap)
                if not (t_now > t_next).any():
                    continue
                x = x+(t_next-t_now)[..., None]*self.policy(z, x, t_now).float()
                continue
            if not (t_now > t_next).any():
                continue
            v = self.policy(z, x, t_now.expand(len(z), h)).float()
            x = x+(t_next-t_now)[None, :, None]*v
        return x.view(len(generators), k, h, -1)

    def score(self, pred, blocks, states):
        """Cost of every candidate: pred (S, K, H, 192) imagined latents -> (S, K). See `cost` and `stall_cost`."""
        cost = self.goal_cost(pred, states)
        if self.opt.stall_after > 0:
            for i, s in enumerate(states):
                if s.since >= self.opt.stall_after:
                    cost[i] = self.stalled_cost(pred[i], s).to(cost.dtype)
        return cost

    def stalled_cost(self, pred, s):
        """Cost used instead of the goal cost while a slot is stalled: pred (K, H, 192) -> (K,)."""
        if self.opt.stall_cost == 'first':
            return torch.arange(pred.size(0), device=pred.device, dtype=torch.float32)
        end = pred[:, -1].float()
        if self.opt.stall_cost == 'far':
            return -(end-s.frames[-1].float()).square().sum(-1)
        lo, hi = 0, len(s.goals)
        if self.opt.stall_cost == 'window':
            lo, hi = max(0, s.index-self.opt.window), min(len(s.goals), s.index+self.opt.window+1)
        return (end[:, None]-s.goals[lo:hi][None]).square().sum(-1).min(-1).values

    def goal_cost(self, pred, states):
        """The `cost` option: pred (S, K, H, 192) -> (S, K)."""
        if self.opt.cost == 'progress':
            out = []
            for i, s in enumerate(states):
                lo, hi = s.index, min(len(s.goals), s.index+self.opt.ahead+1)
                now = (s.frames[-1].float()-s.goals[lo:hi]).square().sum(-1)                     # (n,)
                end = (pred[i, :, -1].float()[:, None]-s.goals[lo:hi][None]).square().sum(-1)   # (K, n)
                out.append(((end-now)/s.gap[lo:hi]).min(-1).values)
            return torch.stack(out)
        goal = torch.stack([s.goals[s.index] for s in states])
        if self.opt.cost in ('next', 'ordered'):
            after = torch.stack([s.goals[min(s.index+1, len(s.goals)-1)] for s in states])
            scale = self.z_std if self.opt.metric == 'zscore' else 1.
            end = ((pred[:, :, -1].float()-after[:, None])/scale).square().sum(-1)
            if self.opt.cost == 'next':
                return end
            middle = pred[:, :, pred.size(2)//2-1].float()
            return ((middle-goal[:, None])/scale).square().sum(-1)+end
        steps = pred[:, :, -1:] if self.opt.cost == 'final' else pred
        diff = steps.float()-goal[:, None, None]
        if self.opt.metric == 'zscore':
            diff = diff/self.z_std
        d = diff.square().sum(-1)                                    # (S, K, steps)
        if self.opt.cost == 'final':
            return d[..., -1]
        if self.opt.cost == 'mean':
            return d.mean(-1)
        if self.opt.cost == 'min':
            return d.min(-1).values
        return .5*(d[..., 7]+d[..., 15])

    def select(self, cost, blocks, pred, states):
        """Which candidate each slot executes: cost (S, K) -> (S,) indices. See the `select` option."""
        if self.opt.select == 'argmin':
            return cost.argmin(-1)
        if self.opt.select == 'branch':
            return self.branch(cost, blocks, pred, states)
        top = cost.topk(min(self.opt.top, cost.size(1)), largest=False).indices          # (S, top)
        if self.opt.select == 'far':
            best = top[:, 0].clone()
            for i, s in enumerate(states):
                moved = (pred[i, top[i], -1].float()-s.frames[-1].float()).square().sum(-1)
                best[i] = top[i, moved.argmax()]
            return best
        if self.opt.select == 'coherent':
            best = top[:, 0].clone()
            h = pred.size(2)
            for i, s in enumerate(states):
                e = s.age                       # blocks executed since the previous plan was made
                start = (h-e)//2                # imagined step j of the new plan is the same moment as step j+e of the old
                if s.prev is not None and h-e-start > 0:
                    gap = (pred[i, top[i], start:h-e].float()-s.prev[start+e:h]).square().sum(-1).mean(-1)
                    best[i] = top[i, gap.argmin()]
                s.prev = pred[i, best[i]].float().clone()
            return best
        first = blocks[:, :, 0].gather(1, top[..., None].expand(-1, -1, blocks.size(-1)))  # their first blocks
        gap = (first-first.mean(1, keepdim=True)).square().sum(-1)
        return top.gather(1, gap.argmin(-1, keepdim=True))[:, 0]

    def branch(self, cost, blocks, pred, states):
        """select='branch': value each elite first block by the median cost of freshly drawn continuations."""
        if self.execute != 1 or self.policy.cfg.context != 1:
            raise ValueError("select='branch' needs execute == 1 and a policy with a one-frame context")
        n, r, h = min(self.opt.branch_top, cost.size(1)), self.opt.branch_samples, blocks.size(2)
        elite = cost.argsort(dim=-1, stable=True)[:, :n]                                     # (S, n)
        parents = elite.repeat_interleave(r, dim=1)                                     # (S, n*r)
        rows = torch.arange(len(states), device=cost.device)[:, None]
        after_first = pred[rows, parents, 0].float()                                    # predicted frame after the first block
        context = ((after_first-self.z_mean)/self.z_std)[:, :, None]                    # (S, n*r, 1, 192)
        fresh = self.propose(context, [s.generator for s in states], count=n*r)
        plans = torch.cat([blocks[rows, parents, :1], fresh[:, :, :h-1]], 2)             # kept first block + new rest
        value = self.score(self.imagine(states, plans), plans, states).view(len(states), n, r).median(-1).values
        best = elite.gather(1, value.argmin(-1, keepdim=True))[:, 0]
        for i, s in enumerate(states):                                                   # while stalled, stall_cost decides alone
            if self.opt.stall_after > 0 and s.since >= self.opt.stall_after:
                best[i] = cost[i].argmin()
        return best

    def refine(self, states, blocks, best, pred):
        """Called at the end of every replan, after each slot's queue has been filled with its chosen blocks.
        The baseline does nothing here. A subclass may replace a slot's queue (and set its `age` to the number of
        queued blocks), see wmplan/aim.py. blocks (S, K, H, 125) normalised, best (S,), pred (S, K, H, 192) or None."""

    # ------------------------------------------------------------------ world model
    def imagine(self, states, blocks):
        """Predicted latents for every candidate: blocks (S, K, H, 125) -> (S, K, H, 192).

        As in the baseline, the world model starts from the slot's last <= 3 real frames, paired with the
        blocks that were executed between them. Early in an episode slots have 1, 2 or 3 frames; slots with
        the same number are rolled out together.
        """
        k, h = blocks.shape[1:3]
        if self.opt.imagine_clipped:
            mean, std = torch.from_numpy(self.a_mean).to(blocks.device), torch.from_numpy(self.a_std).to(blocks.device)
            blocks = ((blocks*std+mean).clamp(-1, 1)-mean)/std
        groups = {}
        for i, s in enumerate(states):
            groups.setdefault(len(s.frames), []).append(i)
        pred = None
        for n, rows in groups.items():
            group = [states[i] for i in rows]
            emb = torch.stack([torch.stack(s.frames) for s in group])                     # (G, n, 192)
            acts = blocks if len(rows) == len(states) else blocks[rows]
            if n > 1:
                past = torch.stack([torch.stack(s.executed[len(s.executed)-n+1:]) for s in group])
                acts = torch.cat([past[:, None].expand(-1, k, -1, -1), acts], 2)
            with self._autocast():
                out = self.encoder.rollout(emb[:, None].expand(-1, k, -1, -1).flatten(0, 1),
                                           self.encoder.action_encoder(acts.flatten(0, 1)), h)
            out = out.view(len(rows), k, h, -1)
            if len(rows) == len(states):
                return out
            if pred is None:
                pred = out.new_empty((len(states), k, h, out.size(-1)))
            pred[rows] = out
        return pred

    # ------------------------------------------------------------------ main loop (same order of operations as the baseline)
    def replan(self, states):
        """Fill the queue of every given slot with the first `execute` blocks of its chosen candidate."""
        ctx = self.policy.cfg.context
        pctx = torch.stack([torch.stack([s.history[0]]*(ctx-len(s.history))+s.history) for s in states])
        prefix = None
        if self.opt.prefix > 0:                     # what is left of each slot's previous plan, from the block due now
            prefix = [None if s.carry is None else s.carry[s.age:s.age+self.opt.prefix] for s in states]
        blocks = self.propose(pctx, [s.generator for s in states], prefix=prefix)
        best = torch.zeros(len(states), dtype=torch.long, device=blocks.device)
        cost = None
        if self.candidates > 1:
            pred = self.imagine(states, blocks)
            cost = self.score(pred, blocks, states)
            best = self.select(cost, blocks, pred, states)
        if self.opt.prefix > 0:
            for i, s in enumerate(states):
                s.carry = blocks[i, best[i]].clone()
        longest = max(self.execute, self.opt.stall_execute)
        chosen = blocks[torch.arange(len(states), device=blocks.device), best, :longest].cpu().numpy()
        for i, s in enumerate(states):
            stalled = self.opt.stall_after > 0 and s.since >= self.opt.stall_after
            s.age = self.opt.stall_execute if stalled and self.opt.stall_execute > 0 else self.execute
            raw = np.clip(chosen[i, :s.age]*self.a_std+self.a_mean, -1, 1)
            s.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        self.refine(states, blocks, best, None if cost is None else pred)
        if self.opt.record:
            best = best.cpu().numpy()
            c = cost.float().cpu().numpy() if cost is not None else np.full((len(states), 1), np.nan, np.float32)
            for i, s in enumerate(states):
                s.plan = (int(best[i]), float(c[i].min()), float(np.median(c[i])), float(c[i].max()))

    @torch.no_grad()
    def step(self, slots, frames):
        """One 0.5 s block for the listed slots. frames: uint8 (len(slots), 128, 256, 3), in the same order.

        Returns float32 (len(slots), 5, 25): the raw actions for the next five control steps of each slot.
        """
        states = [self.slots[i] for i in slots]
        for s, z in zip(states, self._encode(np.asarray(frames))):
            s.frames = (s.frames+[z])[-self.encoder.cfg.context:]
            s.history = (s.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
            index = self.track(s, z)
            if self.opt.flip_after > 0 and index == s.index and s.since+1 >= self.opt.flip_after and index < len(s.goals)-1:
                index += 1                      # no progress on this subgoal for too long: turn the page
                s.flips += 1
            s.since = 0 if index != s.index else s.since+1
            s.index = index
            s.stalled += int(self.opt.stall_after > 0 and s.since >= self.opt.stall_after)
        waiting = [s for s in states if not s.queue]
        if waiting:
            self.replan(waiting)
        out = np.empty((len(states), STRIDE, RAW_ACTION_DIM), np.float32)
        for i, s in enumerate(states):
            block = s.queue.pop(0)
            s.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
            if self.opt.record:
                s.log.append((s.index,)+(s.plan or (-1, np.nan, np.nan, np.nan)))
                s.plan = None
            s.t += 1
            out[i] = block
        return out
