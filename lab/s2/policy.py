"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on waiting/running queue depth, accounting for starting workers and cold-start hysteresis."""
    current = obs.ready + obs.starting
    per_worker_interval = max(obs.capacity * DECIDE_EVERY, 1e-6)
    total_work = obs.waiting + obs.running

    # Estimate workers needed to drain current backlog within one decision interval,
    # plus 1 extra worker when queue is actively growing to absorb arrivals during cold start.
    if total_work == 0:
        desired = 1
    else:
        raw_needed = math.ceil(total_work / per_worker_interval)
        if obs.waiting > obs.ready * per_worker_interval:
            raw_needed += 1
        desired = max(MIN_WORKERS, min(MAX_WORKERS, raw_needed))

    # Moderate hysteresis window on scale-down to avoid paying cold start repeatedly
    # without holding idle workers too long.
    window = max(15.0, min(30.0, obs.cold_s))
    hist = mem.setdefault("q_recs", [])
    hist.append((obs.t, desired))
    mem["q_recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
