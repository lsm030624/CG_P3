"""The player character and a dog that greets the player and plays fetch.

The dog is a small state machine (W13 Game Programming Patterns):

    WANDER --player within notice radius--> NOTICE --> APPROACH --close--> GREET --> FOLLOW
       ^                                                                             |
       +-------------------------- player farther than leave radius ------------------+

    ball thrown (from any state, if the player is near) --> CHASE --> RETURN --> DROP --> FOLLOW

Events use the observer pattern (W13): the dog calls on_greet when it starts a
greeting, the player calls on_throw when the ball leaves the hand. main.py
connects them: the player waves back, and the dog runs after the ball.

The three.js track (web/actors.js) implements the same states and numbers.
"""
import math
import random

import numpy as np

from physics import push_out


def turn_toward(heading, target, rate, dt):
    """Rotate heading (radians) toward target by at most rate*dt, the short way."""
    d = (target - heading + math.pi) % (2 * math.pi) - math.pi
    step = rate * dt
    return target if abs(d) <= step else heading + math.copysign(step, d)


def heading_of(v):
    """Heading whose forward (+Z of the model) points along v on the ground."""
    return math.atan2(v[0], v[2])


def forward(heading):
    return np.array([math.sin(heading), 0.0, math.cos(heading)])


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class PlatformMotion:
    JUMP_SPEED = 5.4
    STEP_TOLERANCE = 0.28

    def resolve_platform_sides(self):
        feet = self.pos[1]
        for lo, hi in self.platforms:
            if feet < hi[1] and feet + self.body_height > lo[1]:
                side = ("box", lo[[0, 2]], hi[[0, 2]], hi[1] - lo[1])
                push_out(self.pos, self.RADIUS, [side])

        for slope in self.slopes:
            slope.resolve_side(self.pos, self.body_height, self.RADIUS,
                               self.STEP_TOLERANCE if self.grounded else 0.0)

    def jump(self):
        if self.grounded:
            self.velocity_y = self.JUMP_SPEED
            self.grounded = False

    def update_vertical(self, dt):
        old_y = self.pos[1]
        gravity = 12.0
        new_y = old_y + self.velocity_y * dt - 0.5 * gravity * dt**2
        self.velocity_y -= gravity * dt

        x, _, z = self.pos
        landing_y = 0.0  # 기본 지면 높이

        ceiling_y = float("inf")
        for lo, hi in self.platforms:
            dx = max(lo[0] - x, 0.0, x - hi[0])
            dz = max(lo[2] - z, 0.0, z - hi[2])
            if dx * dx + dz * dz >= self.RADIUS ** 2 - 1e-9:
                continue
            if new_y <= hi[1] <= old_y:
                landing_y = max(landing_y, hi[1])
            if old_y + self.body_height <= lo[1] <= new_y + self.body_height:
                ceiling_y = min(ceiling_y, lo[1] - self.body_height)

        # 한 프레임 동안 걸어서 넘을 수 있는 경사 높이 차이.
        # 낮은 입구의 작은 턱도 허용한다.
        step_tolerance = self.STEP_TOLERANCE

        for slope in self.slopes:
            if new_y > old_y:
                underside = slope.underside_at(x, z)
                if underside is not None and old_y + self.body_height <= underside <= new_y + self.body_height:
                    ceiling_y = min(ceiling_y, underside - self.body_height)

            surface_y = slope.height_at(x, z)
            if surface_y is None:
                continue

            # 공중에서 내려오며 경사면을 통과한 경우
            landed = self.velocity_y <= 0.0 and new_y <= surface_y <= old_y

            # 이미 지면을 걷고 있고, 이동한 위치의 경사면이 발 가까이에 있는 경우
            walking = self.grounded and abs(surface_y - old_y) <= step_tolerance

            if landed or walking:
                landing_y = max(landing_y, surface_y)
                if walking:
                    new_y = min(new_y, surface_y)

        if new_y >= ceiling_y:
            self.pos[1] = ceiling_y
            self.velocity_y = 0.0
            self.grounded = False
            return

        if self.velocity_y <= 0.0 and new_y <= landing_y:
            self.pos[1] = landing_y
            self.velocity_y = 0.0
            self.grounded = True
        else:
            self.pos[1] = new_y
            self.grounded = False


class Player(PlatformMotion):
    WALK, SPRINT = 2.2, 5.0          # m/s
    TURN = 10.0                      # rad/s
    RADIUS = 0.35                    # m, for collision
    THROW_SPEED = (5.5, 3.5)         # m/s forward, up
    
    def __init__(self, inst, colliders=(), platforms=(), slopes=()):
        self.inst = inst
        self.anim = inst.animator
        self.anim.play("idle")
        self.colliders = colliders
        self.emote = 0.0             # seconds left in a one-shot emote
        self.look_at = None          # point to turn toward while standing still
        self.on_throw = []           # observers: f(player)
        self.on_step = []            # observers: f(player), once per footstep
        self._stride = 0.0
        self.platforms = platforms
        lo, hi = inst.aabb()
        self.body_height = float(hi[1] - lo[1])
        self.velocity_y = 0.0
        self.grounded = True
        self.slopes = slopes

    @property
    def pos(self):
        return self.inst.pos

    def _one_shot(self, clip, repeat=1):
        if self.anim.has(clip):
            self.anim.play(clip, fade=0.1, loop=False, restart=True)
            self.emote = self.anim.model.clips[clip].duration * repeat

    def wave(self, toward=None):
        self._one_shot("emote-yes", 2)
        self.look_at = None if toward is None else np.array(toward, float)

    def throw(self, ball, direction):
        """Turn to `direction` (ground vector) and throw the ball."""
        d = np.array(direction, float)
        d[1] = 0
        d /= np.linalg.norm(d)
        self.inst.heading = heading_of(d)
        self.look_at = None
        self._one_shot("interact-right", 2)
        start = self.pos + d * 0.4 + (0, 1.1, 0)
        ball.throw(start, d * self.THROW_SPEED[0] + (0, self.THROW_SPEED[1], 0))
        for f in self.on_throw:
            f(self)

    def update(self, dt, move, sprint):
        """move: desired direction on the ground (unit or zero vector)."""
        speed = 0.0
        if np.linalg.norm(move) > 1e-6:
            speed = self.SPRINT if sprint else self.WALK
            before = self.inst.pos.copy()
            self.inst.pos += move * speed * dt
            push_out(self.inst.pos, self.RADIUS, self.colliders)
            self.resolve_platform_sides()
            self._stride += float(np.linalg.norm((self.inst.pos - before)[[0, 2]]))
            if self._stride > (1.25 if sprint else 0.75):        # metres between footsteps
                self._stride = 0.0
                for f in self.on_step:
                    f(self)
            self.inst.heading = turn_toward(self.inst.heading, heading_of(move), self.TURN, dt)
            self.look_at = None
        elif self.look_at is not None:
            self.inst.heading = turn_toward(self.inst.heading, heading_of(self.look_at - self.pos),
                                            self.TURN * 0.5, dt)
        if self.emote > 0:
            self.emote -= dt
            if speed > 0:            # moving cancels the emote
                self.emote = 0
        if self.emote <= 0:
            self.anim.play("idle" if speed == 0 else "sprint" if sprint else "walk")
        self.anim.update(dt)
        self.update_vertical(dt)


class Pet(PlatformMotion):
    TRACK_PLATFORMS = False
    NOTICE_DELAY = 0.5
    GREET_HOPS = 3
    CALL_DURING_GREETING = True
    NOTICE_RADIUS = 6.0      # starts paying attention inside this distance
    GREET_DISTANCE = 1.5     # stops this close to the player and greets
    FOLLOW_DISTANCE = 2.4    # in FOLLOW, catches up when the player is farther than this
    LEAVE_RADIUS = 11.0      # gives up and goes home beyond this distance
    WALK, RUN = 1.0, 4.2     # m/s
    TURN = 7.0               # rad/s
    RADIUS = 0.3             # m, for collision
    HOP_TIME = 1.0           # greeting part 1: three happy hops
    SPIN_TIME = 1.2          # greeting part 2: dance and spin once
    GREET_TIME = 2.6         # whole greeting, then FOLLOW
    HOP_HEIGHT = 0.3         # m
    PICK_DISTANCE = 0.55     # mouth reaches the ball within this distance
    DROP_TIME = 1.0          # wag after dropping the ball
    MOUTH = (0.0, 0.42, 0.42)  # ball position in the dog's frame (right, up, forward), m

    def __init__(self, inst, home, wander_radius=4.0, colliders=(), seed=1, platforms=(), slopes=()):
        self.inst = inst
        self.anim = inst.animator
        self.platforms = platforms
        lo, hi = inst.aabb()
        self.body_height = float(hi[1] - lo[1])
        self.velocity_y = 0.0
        self.grounded = True
        self.home = np.array(home, float)
        self.wander_radius = wander_radius
        self.colliders = colliders
        self.rng = random.Random(seed)
        self.state = "WANDER"
        self.timer = 0.0
        self.goal = None
        self.hop = 0.0
        self.greeted = False         # greet once per visit, not every time it catches up
        self.rest_for = 2.0
        self.greet_heading = 0.0
        self.ball = None             # the ball being chased or carried
        self.on_greet = []           # observers: f(dog)
        self.on_call = []            # observers: f(dog)
        self.anim.play("idle")
        self.slopes = slopes

    @property
    def pos(self):
        return self.inst.pos

    def set_state(self, s):
        self.state, self.timer = s, 0.0
        if s in ("NOTICE", "DROP"):                  # a bark when it spots you and when it brings the ball
            self.vocalize()

    def vocalize(self):
        for f in self.on_call:
            f(self)

    def mouth(self):
        f = forward(self.inst.heading)
        r = np.array([f[2], 0, -f[0]])
        m = self.MOUTH
        return self.inst.pos + r * m[0] + np.array([0, m[1], 0]) + f * m[2]

    def _move_to(self, target, speed, dt, stop=0.05):
        if self.state in ("FOLLOW", "APPROACH", "RETURN") and self.needs_platform_follow(target):
            stop = 0.05
            speed = self.RUN
            support = self.support_at(target)
            if self.grounded and support is not None:
                lo, hi = support
                gap = np.maximum(np.maximum(lo[[0, 2]] - self.pos[[0, 2]],
                                            self.pos[[0, 2]] - hi[[0, 2]]), 0)
                rise = hi[1] - self.pos[1]
                if 0 <= rise <= 1.5 and np.linalg.norm(gap) <= self.RADIUS + 0.65:
                    self.jump()
        d = target - self.inst.pos
        d[1] = 0
        dist = float(np.linalg.norm(d))
        if dist <= stop + 0.05:          # small tolerance: the target may be moving
            return True
        self.inst.heading = turn_toward(self.inst.heading, heading_of(d), self.TURN, dt)
        # move mostly forward so the dog curves instead of sliding sideways
        fwd = forward(self.inst.heading)
        step = min(speed * dt, dist - stop)
        self.inst.pos += fwd * step * max(0.2, float(np.dot(fwd, d / dist)))
        push_out(self.inst.pos, self.RADIUS, self.colliders)
        self.resolve_platform_sides()
        return False

    def needs_platform_follow(self, target):
        if not self.TRACK_PLATFORMS:
            return False
        if self.grounded:
            for slope in self.slopes:
                pet_y = slope.height_at(self.pos[0], self.pos[2])
                target_y = slope.height_at(target[0], target[2])

                if pet_y is not None and target_y is not None:
                    if abs(self.pos[1] - pet_y) < 0.12 and abs(target[1] - target_y) < 0.12:
                        return False
        if not self.grounded or abs(target[1] - self.pos[1]) > 0.12:
            return True
        if target[1] > 0.12:
            return self.support_at(target) is not self.support_at(self.pos)
        return False

    def support_at(self, pos):
        for platform in self.platforms:
            lo, hi = platform
            if (abs(pos[1] - hi[1]) < 0.12 and lo[0] <= pos[0] <= hi[0]
                    and lo[2] <= pos[2] <= hi[2]):
                return platform
        return None

    def _face(self, target, dt):
        d = target - self.inst.pos
        self.inst.heading = turn_toward(self.inst.heading, heading_of(d), self.TURN, dt)

    def _start_greeting(self, player_pos):
        self.set_state("GREET")
        self.greet_heading = heading_of(player_pos - self.inst.pos)
        self.anim.play("gesture-positive", fade=0.1)
        if self.CALL_DURING_GREETING:
            self.vocalize()
        for f in self.on_greet:
            f(self)

    def ball_thrown(self, ball, player_pos):
        """Observer callback: the player threw the ball."""
        near = np.linalg.norm((player_pos - self.inst.pos)[[0, 2]]) < self.LEAVE_RADIUS
        if near and self.state not in ("CHASE", "RETURN"):
            self.ball = ball
            self.greeted = True              # playing counts as having said hello
            self.set_state("CHASE")

    def update(self, dt, player_pos):
        self.pos[1] -= self.hop
        self.timer += dt
        to_player = player_pos - self.inst.pos
        to_player[1] = 0
        dist = float(np.linalg.norm(to_player))
        self.hop = 0.0

        if self.state == "WANDER":
            if dist < self.NOTICE_RADIUS:
                self.set_state("NOTICE")
            elif self.goal is None and np.linalg.norm((self.inst.pos - self.home)[[0, 2]]) > self.wander_radius + 1:
                self.goal = self.home.copy()             # far from home: walk back first
            elif self.goal is None:                      # resting
                self.anim.play("idle")
                if self.timer > self.rest_for:
                    a = self.rng.uniform(0, 2 * math.pi)
                    r = self.wander_radius * math.sqrt(self.rng.random())
                    self.goal = self.home + np.array([math.cos(a) * r, 0, math.sin(a) * r])
                    self.timer = 0
                    self.rest_for = self.rng.uniform(1.5, 3.5)
            else:                                        # trotting to a random spot
                self.anim.play("walk")
                if self._move_to(self.goal, self.WALK, dt) or self.timer > 8:
                    self.goal, self.timer = None, 0

        elif self.state == "NOTICE":                     # stop, turn, look
            self.anim.play("idle", fade=0.1)
            self._face(player_pos, dt)
            if self.timer > self.NOTICE_DELAY:
                self.set_state("APPROACH")

        elif self.state == "APPROACH":
            self.anim.play("run")
            if dist > self.LEAVE_RADIUS:
                self.set_state("WANDER")
            elif self._move_to(player_pos, self.RUN, dt, stop=self.GREET_DISTANCE):
                if self.greeted:
                    self.set_state("FOLLOW")
                else:
                    self._start_greeting(player_pos)

        elif self.state == "GREET":
            t = self.timer
            if t < self.HOP_TIME:                        # three hops, wagging
                self.anim.play("gesture-positive", fade=0.1)
                self.hop = abs(math.sin(math.pi * self.GREET_HOPS * t / self.HOP_TIME)) * self.HOP_HEIGHT
                self.inst.heading = self.greet_heading
            elif t < self.HOP_TIME + self.SPIN_TIME:     # dance and spin once
                if self.CALL_DURING_GREETING and t - dt < self.HOP_TIME:
                    self.vocalize()                          # one more happy bark as the spin starts
                self.anim.play("dance", fade=0.15)
                a = smoothstep((t - self.HOP_TIME) / self.SPIN_TIME)
                self.inst.heading = self.greet_heading + 2 * math.pi * a
            else:                                        # sit still and look up
                self.anim.play("idle", fade=0.2)
                self.inst.heading = self.greet_heading
            if t > self.GREET_TIME:
                self.greeted = True
                self.set_state("FOLLOW")

        elif self.state == "FOLLOW":
            if dist > self.LEAVE_RADIUS:
                self.greeted = False                     # next visit gets a new greeting
                self.goal = None
                self.set_state("WANDER")
            elif dist > self.FOLLOW_DISTANCE or self.needs_platform_follow(player_pos):
                fast = dist > 2 * self.FOLLOW_DISTANCE
                self.anim.play("run" if fast else "walk")
                follow_speed = self.RUN if fast else self.WALK * 2.2
                self._move_to(player_pos, follow_speed * 1.5, dt,
                            stop=self.GREET_DISTANCE)
            else:
                self.anim.play("idle")
                self._face(player_pos, dt)

        elif self.state == "CHASE":                      # run to where the ball is now
            self.anim.play("run")
            b = self.ball
            d = float(np.linalg.norm((b.pos - self.inst.pos)[[0, 2]]))
            if b.resting and d < self.PICK_DISTANCE:
                self.set_state("RETURN")                 # got it
            else:                                        # slow down near the ball
                self._move_to(b.pos, self.RUN if d > 1.5 else self.RUN * 0.6, dt,
                              stop=self.PICK_DISTANCE - 0.15)
            if self.timer > 15:                          # ball out of reach: give up
                self.ball = None
                self.set_state("FOLLOW")

        elif self.state == "RETURN":                     # carry it back, tail up
            self.anim.play("run")
            if self._move_to(player_pos, self.RUN, dt, stop=self.GREET_DISTANCE):
                self.set_state("DROP")
                self.ball.drop_at(self.mouth())
                self.anim.play("gesture-positive", fade=0.1)

        elif self.state == "DROP":                       # proud wiggle, then follow
            self._face(player_pos, dt)
            self.hop = abs(math.sin(math.pi * 2 * self.timer / self.DROP_TIME)) * self.HOP_HEIGHT * 0.5
            if self.timer > self.DROP_TIME:
                self.ball = None
                self.set_state("FOLLOW")

        self.update_vertical(dt)
        self.pos[1] += self.hop
        if self.state == "RETURN":
            self.ball.hold_at(self.mouth())
        self.anim.update(dt)


    def continue_with(self, previous):
        """Carry the active companion's walk or fetch into this actor."""
        self.pos[:] = previous.pos
        self.inst.heading = previous.inst.heading
        self.state = previous.state
        self.timer = previous.timer
        self.goal = previous.goal
        self.velocity_y = previous.velocity_y
        self.grounded = previous.grounded
        self.hop = previous.hop
        self.greeted = previous.greeted
        self.rest_for = previous.rest_for
        self.greet_heading = previous.greet_heading
        self.ball = previous.ball
        self.rng.setstate(previous.rng.getstate())
        self.on_greet = previous.on_greet
        self.on_call = previous.on_call
        anim = previous.anim
        self.anim.play(anim.clip.name, fade=0, loop=anim.loop, restart=True)
        self.anim.time = anim.time
        self.anim.speed = anim.speed


class Dog(Pet):
    TRACK_PLATFORMS = True
    kind = "dog"
    SOUND_ROLE = "bark"


class Cat(Pet):
    kind = "cat"
    TRACK_PLATFORMS = True

    SOUND_ROLE = "meow"
    NOTICE_RADIUS = 4.5
    NOTICE_DELAY = 1.2
    FOLLOW_DISTANCE = 3.5
    WALK, RUN = 0.85, 3.6
    GREET_HOPS = 1
    HOP_HEIGHT = 0.12
    SPIN_TIME = 0.0
    GREET_TIME = 1.6
    CALL_DURING_GREETING = False
