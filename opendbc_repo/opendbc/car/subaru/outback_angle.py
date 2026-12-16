"""Gentle steering hand-back for SUBARU_OUTBACK_2023.

Runs on the 50 Hz steering frames before apply_std_steer_angle_limits, so the
panda FIXED_ANGLE_LIMITS rate/angle envelope is unchanged and still applied last.
It only ever slows the command; steering strength and override thresholds are untouched.

After a driver override/handoff the command previously restarted at the panda
rate limit (up to 5 deg/frame = 250 deg/s at walking speed; logged up to 230 deg/s).
The command now starts slowly, accelerates (REENTRY_ACCEL) up to REENTRY_MAX_RATE,
then brakes into the target so the hand-back ends without a jolt.
"""
import math

import numpy as np

DT = 0.02  # carcontroller STEER_STEP = 2 at 100 Hz

REENTRY_ACCEL = 300.              # deg/s^2 rate ramp after re-engagement
REENTRY_MIN_RATE = 10.            # deg/s first-frame allowance
REENTRY_MAX_RATE_BP = [0., 5., 10.]
REENTRY_MAX_RATE_V = [150., 60., 40.]
REENTRY_DONE_ERROR = 1.0          # deg
REENTRY_MAX_TIME = 4.0            # s, then the cap keeps rising until REENTRY_END_RATE
REENTRY_END_RATE = 300.           # deg/s, above the panda limit at any speed


class OutbackHandback:
  def __init__(self):
    self.reentry_time = -1.  # <0: not ramping

  def update(self, target: float, apply_angle_last: float, v_ego: float, active: bool, was_active: bool) -> float:
    if not active:
      self.reentry_time = -1.
      return target

    # ramp relative to the last sent angle (the measured angle while inactive)
    if not was_active:
      self.reentry_time = 0.
    if self.reentry_time < 0.:
      return target

    self.reentry_time += DT
    max_rate = float(np.interp(v_ego, REENTRY_MAX_RATE_BP, REENTRY_MAX_RATE_V))
    ramp = REENTRY_ACCEL * self.reentry_time
    if self.reentry_time > REENTRY_MAX_TIME:
      # a target that keeps running away: keep accelerating smoothly toward the panda limit instead of jumping
      max_rate += REENTRY_ACCEL * (self.reentry_time - REENTRY_MAX_TIME)
    error = target - apply_angle_last
    if abs(error) <= REENTRY_DONE_ERROR or max_rate >= REENTRY_END_RATE:
      self.reentry_time = -1.
      return target
    # accelerate from rest, and brake into the target
    rate = max(REENTRY_MIN_RATE, min(max_rate, ramp, math.sqrt(2. * REENTRY_ACCEL * abs(error))))
    step = rate * DT
    return apply_angle_last + float(np.clip(error, -step, step))
