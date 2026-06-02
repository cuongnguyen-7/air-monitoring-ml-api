import time
import threading
from datetime import datetime
import math
import random

class MotorSim:

    def __init__(self, name: str):
        self.name = name
        self.mode = 1 # init auto
        self.start = False
        self.stop = False
        self.run_condition = False
        self.stop_condition = False
        self.run_feedback = False
        self.reset = False
        self.set_speed = 0.0
        self.speed_limit_error_min = -30
        self.speed_limit_error_max = 150
        self.cmd = False
        self.fault = False
        self.speed = 0.0
        self.angle = 0.0
        self.actual_runtime = 0
        self.accumulated_runtime = 0
        self.error_max = False
        self.error_min = False
        # Thong so
        self.Rs = 1.2
        self.Rr = 1.0
        self.Ls = 1.0
        self.Lr = 0.15
        self.Lm = 0.14
        self.J  = 0.5
        self.B  = 0.5
        self.p  = 2
        # Tham so suy ra
        self.Te = self.Ls / self.Rs
        self.Kt = 0.1 * self.p * (self.Lm ** 2 / self.Lr)
        # Tin hieu vao
        self.u = 0.0
        # Trang thai
        self.wr = 0.0       # omega_r
        self.wr_dot = 0.0   # d(omega_r)/dt

        # Thoi gian lay mau
        self.Ts = 0.01
        self.wref = 0
        self.Kp = 70
        self.Ki = 40
        self.Kd = 7
        self.e_k = 0.0
        self.e_k_1 = 0.0
        self.e_k_2 = 0.0
        self.u_k = 0.0
        self.u_k_1 = 0.0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _control(self):
        if self.mode == 0:  # manual
            self.cmd = (self.cmd or self.start) and not self.stop and not self.fault

        elif self.mode == 1:  # auto
            self.cmd = (self.cmd or self.run_condition) and not self.stop_condition and not self.fault

        if self.reset:
            self.fault = False
            self.error_min = False
            self.error_max = False

        self.run_feedback = self.cmd
        # SPEED FEEDBACK
        self.speed = self.wr

        if self.speed > self.speed_limit_error_max:
            self.error_max = True

        if self.speed < self.speed_limit_error_min:
            self.error_min = True

        if self.error_max or self.error_min:
            self.fault = True

        if self.run_feedback:
            self.wref = self.set_speed
            self.angle += self.speed * self.Ts
        else:
            self.wref = 0.0

    def _pid(self):
        self.e_k = self.wref - self.wr
        self.u_k = (
            self.u_k_1
            + self.Kp * (self.e_k - self.e_k_1)
            + self.Ki * self.Ts * (self.e_k + self.e_k_1) / 2.0
        )

    def _plant(self):
        if self.run_feedback:
            input_u = self.u_k
        else:
            input_u = 0.0

        wr_ddot = (
                (self.Kt * input_u - (self.J + self.B * self.Te) * self.wr_dot - self.B * self.wr)
                / (self.J * self.Te)
        )
        # Euler integration
        self.wr_dot += self.Ts * wr_ddot
        self.wr += self.Ts * self.wr_dot

    def _loop(self):
        while True:
            self._control()
            self._plant()
            self._pid()
            self.e_k_2 = self.e_k_1
            self.e_k_1 = self.e_k
            self.u_k_1 = self.u_k
            time.sleep(self.Ts)

    def write(self, tag: str, value):
        tag = tag.upper()

        if tag == "MODE":
            self.mode = int(value)

        elif tag == "START":
            self.stop = False
            self.start = True

        elif tag == "STOP":
            self.start = False
            self.stop = True

        elif tag == "RESET":
            self.reset = bool(int(value))
            self.start = False
            self.stop = False

        elif tag == "SET_SPEED":
            self.set_speed = float(value)


class NodeSim:
    def __init__(self, name: str):
        self.name = name
        self.Troom = 30.0
        self.Tout = 35.0
        self.t0 = time.time()

        self.t0 = time.time()

        # Thành phần sin chính
        self.Tout_base = 35.0
        self.Tout_amp = 3.0
        self.Tout_period = 300.0 #5phuts

        # Offset ngẫu nhiên
        self.Tout_random_offset = random.uniform(-0.5, 0.5)
        self.Tout_random_update_period = 30.0
        self.Tout_last_random_update = time.time()

        self.c = 1005.4
        self.M = 3062.5
        self.Req = 0.000025148
        self.Mdot = 700.0
        self.Tchiller = 10.0
        self.Theater = 50.0
        self.Ts = 0.1
        self.Tset = 24
        self.Kp = 2.0
        self.Ki = 0.01
        self.Kd = 0.0
        self.e_k = 0.0
        self.e_k_1 = 0.0
        self.e_k_2 = 0.0
        self.u = 0.0
        self.u_k = 0.0
        self.u_k_1 = 0.0
        self.chiller_fan = MotorSim(name="chiller_fan")
        self.heater_fan = MotorSim(name="heater_fan")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _pid(self):
        self.e_k = self.Tset - self.Troom
        self.u_k = (
            self.u_k_1
            + self.Kp * (self.e_k - self.e_k_1)
            + self.Ki * self.Ts * (self.e_k + self.e_k_1) / 2.0
        )
        self.u = max(-1.0, min(1.0, self.u_k))  # clamp

    def trapmf(self, x, a, b, c, d):
        if x <= a or x >= d:
            return 0.0
        elif x < b:
            return (x - a) / (b - a)
        elif x <= c:
            return 1.0
        else:
            return (d - x) / (d - c)

    def trimf(self, x, a, b, c):
        if x <= a or x >= c:
            return 0.0
        elif x < b:
            return (x - a) / (b - a)
        else:
            return (c - x) / (c - b)

    def fuzzy_inference(self, e, edot):
        # Input e
        e_NB = self.trapmf(e, -2, -1, -0.66, -0.33)
        e_NS = self.trimf(e, -0.66, -0.33, 0)
        e_ZE = self.trimf(e, -0.33, 0, 0.33)
        e_PS = self.trimf(e, 0, 0.33, 0.66)
        e_PB = self.trapmf(e, 0.33, 0.66, 1, 2)

        # Input edot
        ed_NB = self.trapmf(edot, -2, -1, -0.5, -0.2)
        ed_NS = self.trimf(edot, -0.5, -0.2, 0)
        ed_ZE = self.trimf(edot, -0.2, 0, 0.2)
        ed_PS = self.trimf(edot, 0, 0.2, 0.5)
        ed_PB = self.trapmf(edot, 0.2, 0.5, 1, 2)

        # Output
        y_NB = -1
        y_NM = -0.66
        y_NS = -0.3
        y_ZE = 0
        y_PS = 0.3
        y_PM = 0.66
        y_PB = 1

        # Rule (AND = min)

        beta1 = min(e_NB, ed_NB)
        y1 = y_NB
        beta2 = min(e_NS, ed_NB)
        y2 = y_NB
        beta3 = min(e_ZE, ed_NB)
        y3 = y_NM
        beta4 = min(e_PS, ed_NB)
        y4 = y_NS
        beta5 = min(e_PB, ed_NB)
        y5 = y_ZE

        beta6 = min(e_NB, ed_NS)
        y6 = y_NB
        beta7 = min(e_NS, ed_NS)
        y7 = y_NM
        beta8 = min(e_ZE, ed_NS)
        y8 = y_NS
        beta9 = min(e_PS, ed_NS)
        y9 = y_ZE
        beta10 = min(e_PB, ed_NS)
        y10 = y_PS

        beta11 = min(e_NB, ed_ZE)
        y11 = y_NM
        beta12 = min(e_NS, ed_ZE)
        y12 = y_NS
        beta13 = min(e_ZE, ed_ZE)
        y13 = y_ZE
        beta14 = min(e_PS, ed_ZE)
        y14 = y_PS
        beta15 = min(e_PB, ed_ZE)
        y15 = y_PM

        beta16 = min(e_NB, ed_PS)
        y16 = y_NS
        beta17 = min(e_NS, ed_PS)
        y17 = y_ZE
        beta18 = min(e_ZE, ed_PS)
        y18 = y_PS
        beta19 = min(e_PS, ed_PS)
        y19 = y_PM
        beta20 = min(e_PB, ed_PS)
        y20 = y_PB

        beta21 = min(e_NB, ed_PB)
        y21 = y_ZE
        beta22 = min(e_NS, ed_PB)
        y22 = y_PS
        beta23 = min(e_ZE, ed_PB)
        y23 = y_PM
        beta24 = min(e_PS, ed_PB)
        y24 = y_PB
        beta25 = min(e_PB, ed_PB)
        y25 = y_PB

        Num = (
                beta1 * y1 + beta2 * y2 + beta3 * y3 + beta4 * y4 + beta5 * y5 +
                beta6 * y6 + beta7 * y7 + beta8 * y8 + beta9 * y9 + beta10 * y10 +
                beta11 * y11 + beta12 * y12 + beta13 * y13 + beta14 * y14 + beta15 * y15 +
                beta16 * y16 + beta17 * y17 + beta18 * y18 + beta19 * y19 + beta20 * y20 +
                beta21 * y21 + beta22 * y22 + beta23 * y23 + beta24 * y24 + beta25 * y25
        )


        Den = (
                beta1 + beta2 + beta3 + beta4 + beta5 +
                beta6 + beta7 + beta8 + beta9 + beta10 +
                beta11 + beta12 + beta13 + beta14 + beta15 +
                beta16 + beta17 + beta18 + beta19 + beta20 +
                beta21 + beta22 + beta23 + beta24 + beta25
        )

        if Den == 0:
            return 0.0
        u_dot = Num / Den
        return u_dot

    def _fuzzy_ctrl(self):
        Ke = 1/20
        Kde = 1/10
        # error
        self.e_k = self.Tset - self.Troom
        # đạo hàm (backward diff)
        edot = (self.e_k - self.e_k_1) / self.Ts
        # normalize [-1,1]
        e_norm = self.e_k * Ke
        edot_norm = edot * Kde
        # clamp
        e_norm = max(-1.0, min(1.0, e_norm))
        edot_norm = max(-1.0, min(1.0, edot_norm))
        # fuzzy inference
        u_dot = self.fuzzy_inference(e_norm, edot_norm)
        # tích phân
        self.u = self.u + self.Ts * u_dot
        #  clamp output
        self.u = max(-1.0, min(1.0, self.u))

    def _plant(self):
        uh=max(self.u, 0)
        uc=max(-self.u, 0)
        Q_cool = self.Mdot * self.c * (self.Tchiller - self.Troom) * self.chiller_fan.speed / 100.0
        Q_heat = self.Mdot * self.c * (self.Theater - self.Troom) * self.heater_fan.speed / 100.0
        Q_loss = (self.Troom - self.Tout) / self.Req
        dTdt = (Q_cool + Q_heat - Q_loss) / (self.M * self.c)
        self.Troom += self.Ts * dTdt

    def _loop(self):
        while True:
            #self._pid()
            self._update_tout() #simulation
            self._fuzzy_ctrl()
            self._control()
            self._plant()
            self.e_k_2 = self.e_k_1
            self.e_k_1 = self.e_k
            self.u_k_1 = self.u_k
            time.sleep(self.Ts)

    def _update_tout(self):
        now = time.time()
        t = now - self.t0

        # Cứ mỗi 30s đổi offset ngẫu nhiên một lần
        if now - self.Tout_last_random_update >= self.Tout_random_update_period:
            self.Tout_random_offset = random.uniform(-0.5, 0.5)
            self.Tout_last_random_update = now

        sin_part = self.Tout_amp * math.sin(
            2.0 * math.pi * t / self.Tout_period
        )

        self.Tout = self.Tout_base + sin_part + self.Tout_random_offset

    def _control(self):
        uh = max(self.u, 0)
        uc = max(-self.u, 0)

        # CHILLER FAN
        if self.chiller_fan.mode == 1:  # chỉ control khi AUTO
            if uc > 0:
                self.chiller_fan.run_condition = True
                self.chiller_fan.stop_condition = False
                self.chiller_fan.set_speed = uc * 100
            else:
                self.chiller_fan.run_condition = False
                self.chiller_fan.stop_condition = True

        # HEATER FAN
        if self.heater_fan.mode == 1:  # chỉ control khi AUTO
            if uh > 0:
                self.heater_fan.run_condition = True
                self.heater_fan.stop_condition = False
                self.heater_fan.set_speed = uh * 100
            else:
                self.heater_fan.run_condition = False
                self.heater_fan.stop_condition = True

    def write(self, tag: str, value):
        tag = tag.upper()

        if tag == "TSET":
            self.Tset = float(value)

        elif tag == "TOUT":
            self.Tout = float(value)

        elif tag == "MDOT":
            self.Mdot = float(value)

        elif tag == "HEATER_FAN/MODE":
            self.heater_fan.write(tag="MODE", value=value)

        elif tag == "HEATER_FAN/START":
            self.heater_fan.write(tag="START", value=value)

        elif tag == "HEATER_FAN/STOP":
            self.heater_fan.write(tag="STOP", value=value)

        elif tag == "HEATER_FAN/RESET":
            self.heater_fan.write(tag="RESET", value=value)

        elif tag == "HEATER_FAN/SET_SPEED":
            self.heater_fan.write(tag="SET_SPEED", value=value)
    #--------------------------------------------------------------
        elif tag == "CHILLER_FAN/MODE":
            self.chiller_fan.write(tag="MODE", value=value)

        elif tag == "CHILLER_FAN/START":
            self.chiller_fan.write(tag="START", value=value)

        elif tag == "CHILLER_FAN/STOP":
            self.chiller_fan.write(tag="STOP", value=value)

        elif tag == "CHILLER_FAN/RESET":
            self.chiller_fan.write(tag="RESET", value=value)

        elif tag == "CHILLER_FAN/SET_SPEED":
            self.chiller_fan.write(tag="SET_SPEED", value=value)

    def to_dict(self):
        return {
            "type": "simulation",
            "name": self.name,
            "ts": time.time(),
            "ts_iso": datetime.now().isoformat(),

            "telemetry": {
                "temp": self.Troom,
                "tout": self.Tout,
                "tset": self.Tset,
            },

            "actuator": {
                "chiller": {
                    "mode": self.chiller_fan.mode,
                    "speed": self.chiller_fan.speed,
                    "set_speed": self.chiller_fan.set_speed,
                    "run": self.chiller_fan.run_feedback,
                    "fault": self.chiller_fan.fault,
                },
                "heater": {
                    "mode": self.heater_fan.mode,
                    "speed": self.heater_fan.speed,
                    "set_speed": self.heater_fan.set_speed,
                    "run": self.heater_fan.run_feedback,
                    "fault": self.heater_fan.fault,
                }
            },

            "meta": {
                "controller": "fuzzy pid",
            }
        }