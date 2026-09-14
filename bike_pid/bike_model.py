"""Planar bicycle dynamics with immediate steering and Unity's yaw convention."""

from dataclasses import dataclass
import math


@dataclass
class BicycleState:
    x: float
    z: float
    yaw: float  # radians; forward = (sin(yaw), cos(yaw))
    speed: float


@dataclass(frozen=True)
class BicycleParams:
    x_speed_scale: float = 0.9
    z_speed_scale: float = 0.9
    steer_over_wheelbase: float = 1.395
    throttle_accel_gain: float = 14.7
    speed_drag_gain: float = -0.22
    accel_bias: float = -1.2
    steering_saturation: float = 0.4


class BicycleModel:
    def __init__(self, params=None):
        self.params = params or BicycleParams()

    def step(self, state, steer, throttle, dt):
        if dt <= 0:
            raise ValueError("dt must be positive")
        p = self.params
        #effective_steer = steer / (1.0 + p.steering_saturation * abs(steer)) #not sure if steer dampening makes sense
        effective_steer = steer
        acceleration = (
            p.throttle_accel_gain * throttle
            + p.speed_drag_gain * state.speed
            + p.accel_bias
        )
        return BicycleState(
            x=state.x + p.x_speed_scale * state.speed * math.sin(state.yaw) * dt,
            z=state.z + p.z_speed_scale * state.speed * math.cos(state.yaw) * dt,
            yaw=state.yaw + p.steer_over_wheelbase * state.speed * effective_steer * dt,
            speed=max(0.0, state.speed + acceleration * dt),
        )
