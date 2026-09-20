"""DonkeyCar PID equation and Unity CTE conversion, using simulation time."""


class PIDController:
    def __init__(self, p=0.0, i=0.0, d=0.0):
        self.Kp, self.Ki, self.Kd = p, i, d
        self.prev_err = 0.0
        self.totalError = 0.0

    def run(self, err, dt):
        if dt <= 0:
            raise ValueError("dt must be positive")
        # Preserve DonkeyCar's integral expression and update order.
        output = (
            -self.Kp * err
            - self.Ki * (self.totalError * dt)
            - self.Kd * ((err - self.prev_err) / dt)
        )
        self.prev_err = err
        self.totalError += err
        return output


class SimulatorCTEPID:
    def __init__(self, p=-8.0, i=0.0, d=-2.0, throttle=0.1):
        self.pid = PIDController(p=p, i=i, d=d)
        self.throttle = throttle

    def run(self, simulator_cte, dt):
        # Unity's raw CTE has opposite sign and eight times the telemetry scale.
        return self.pid.run(-float(simulator_cte) / 8.0, dt), self.throttle
