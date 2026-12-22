"""Keeps planets on their orbits for hundreds of thousands of years, with a clever way of adding up
small steps.

The usual methods make a tiny mistake in every step, and all these mistakes point in the same
direction. After a while the planets spiral away from the Sun or into it. Here, the motion is split into
two parts that can each be solved exactly: the ellipse around the Sun, and the pull of the other
planets. Doing these two by turns is the exact motion of a system that is very close to the real
one. So the energy goes up and down a little, but it does not drift.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

G = 2.95912208286e-4  # in astronomical units, days and masses of the Sun
YEAR = 365.25


class System(NamedTuple):
    """The first body is the star. Positions and speeds have one row for each body."""

    mass: np.ndarray
    x: np.ndarray
    v: np.ndarray


def outer_planets() -> System:
    """The Sun with Jupiter, Saturn, Uranus, Neptune and Pluto on 5 September 1994, as listed in
    "Geometric Numerical Integration" by Hairer, Lubich and Wanner. The mass of the inner planets is
    added to the Sun."""
    mass = [1.00000597682, 0.000954786104043, 0.000285583733151, 0.0000437273164546, 0.0000517759138449, 1 / 1.3e8]  # fmt: skip
    x = [[0, 0, 0], [-3.5023653, -3.8169847, -1.5507963], [9.0755314, -3.0458353, -1.6483708], [8.3101420, -16.2901086, -7.2521278], [11.4707666, -25.7294829, -10.8169456], [-15.5387357, -25.2225594, -3.1902382]]  # fmt: skip
    v = [[0, 0, 0], [0.00565429, -0.00412490, -0.00190589], [0.00168318, 0.00483525, 0.00192462], [0.00354178, 0.00137102, 0.00055029], [0.00288930, 0.00114527, 0.00039677], [0.00276725, -0.00170702, -0.00136504]]  # fmt: skip
    return at_rest(System(np.array(mass), np.array(x), np.array(v)))


def at_rest(s: System) -> System:
    """The same system, seen from its center of mass."""
    share = s.mass / s.mass.sum()
    return System(s.mass, s.x - share @ s.x, s.v - share @ s.v)


def upright(s: System) -> System:
    """The same system, turned so that all of it together spins around the third axis."""
    up = spin(s) / np.linalg.norm(spin(s))
    side = np.cross([0.0, 0, 1], up)
    side = np.array([1.0, 0, 0]) if np.linalg.norm(side) < 1e-12 else side / np.linalg.norm(side)
    turn = np.array([side, np.cross(up, side), up]).T
    return System(s.mass, s.x @ turn, s.v @ turn)


def pull(mass: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The acceleration of every body."""
    apart = x[None] - x[:, None]
    square = np.einsum("ijk,ijk->ij", apart, apart)
    square.flat[:: len(x) + 1] = np.inf  # nobody pulls itself
    return G * np.einsum("ijk,ij,j->ik", apart, square**-1.5, mass)


def energy(s: System) -> float:
    apart = np.linalg.norm(s.x[None] - s.x[:, None], axis=2)[np.triu_indices(len(s.x), 1)]
    pairs = np.outer(s.mass, s.mass)[np.triu_indices(len(s.x), 1)]
    return float(s.mass @ (s.v**2).sum(1) / 2 - G * (pairs / apart).sum())


def spin(s: System) -> np.ndarray:
    """The angular momentum."""
    return s.mass @ np.cross(s.x, s.v)


def ellipse(x: np.ndarray, v: np.ndarray, gm: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Moves every body along its own ellipse around the origin. There is no error in this, however
    long the time is. Only Kepler's equation has to be solved, by guessing better and better."""
    r = np.sqrt(np.einsum("ij,ij->i", x, x))
    a = 1 / (2 / r - np.einsum("ij,ij->i", v, v) / gm)
    if a.min() <= 0:
        raise ValueError("a body flies away, but this only works for closed orbits")
    n = np.sqrt(gm / a) / a
    ec, es = 1 - r / a, np.einsum("ij,ij->i", x, v) / (n * a * a)
    m = np.remainder(n * time + np.pi, 2 * np.pi) - np.pi  # full rounds change nothing
    e = m + ec * np.sin(m)
    for _ in range(12):
        s, c = np.sin(e), np.cos(e)
        slope = 1 - ec * c + es * s
        step = (e - ec * s + es * (1 - c) - m) / slope
        e = e - step
        if np.abs(step).max() < 1e-9:  # The next step would be about the square of this.
            break
    else:
        low, high = m - 2, m + 2
        for _ in range(60):
            e = (low + high) / 2
            above = e - ec * np.sin(e) + es * (1 - np.cos(e)) > m
            low, high = np.where(above, low, e), np.where(above, e, high)
    s, less = np.sin(e), 2 * np.sin(e / 2) ** 2  # the second one is 1 - cos(e), without rounding
    new = a * (1 - ec * (1 - less) + es * s)
    f, g = 1 - a / r * less, (m - e + s) / n
    df, dg = -n * a * a * s / (r * new), 1 - a / new * less
    return f[:, None] * x + g[:, None] * v, df[:, None] * x + dg[:, None] * v


def run(s: System, step: float, count: int, kicks: int = 2, every: int | None = None) -> Iterator[System]:  # fmt: skip
    """Goes `count` steps of `step` days and returns the system after `every` steps.

    One step has `kicks` moments at which the planets pull each other. In between, they follow their
    ellipses. The moments and their weights are those of Gauss for adding up a curve. One kick is the
    method of Wisdom and Holman, more kicks are the methods of Laskar and Robutel."""
    # Every planet circles around the center of mass of everything further inside.
    inner = np.cumsum(s.mass)
    inside = np.tril(np.ones((len(s.mass), len(s.mass))), -1) * s.mass
    frame = np.eye(len(s.mass)) - inside / np.maximum(np.r_[1.0, inner[:-1]], 1e-300)[:, None]
    frame[0] = s.mass / inner[-1]
    back = np.linalg.inv(frame)
    gm = G * inner[1:]
    x, v = frame @ s.x, frame @ s.v

    nodes, weights = np.polynomial.legendre.leggauss(kicks)
    moments = np.r_[0, (nodes + 1) / 2, 1]
    drifts = np.diff(moments) * step

    def drift(time: float) -> None:
        x[0] += time * v[0]
        x[1:], v[1:] = ellipse(x[1:], v[1:], gm, time)

    def kick(time: float) -> None:
        r = np.sqrt(np.einsum("ij,ij->i", x[1:], x[1:]))
        # Everything except for the part that is already in the ellipses.
        v[1:] += time * ((frame @ pull(s.mass, back @ x))[1:] + (gm / r**3)[:, None] * x[1:])

    every = every or count
    for done in range(every, count + 1, every):
        drift(drifts[0])
        for i in range(every):
            for k in range(kicks):
                kick(weights[k] / 2 * step)
                last = k == kicks - 1
                # The end of a step and the start of the next one are done at once.
                drift(drifts[k + 1] + (drifts[0] if last and i < every - 1 else 0))
        yield System(s.mass, back @ x, back @ v)
        if done + every > count:
            return


class Orbit(NamedTuple):
    """One value for each planet, as seen from the star. Angles are in radians."""

    size: np.ndarray  # half of the long axis, in astronomical units
    roundness: np.ndarray  # the eccentricity, 0 is a circle
    tilt: np.ndarray
    node: np.ndarray  # where it crosses the reference plane upwards
    closest: np.ndarray  # longitude of the point next to the star
    longitude: np.ndarray  # of the planet, if it moved evenly


def orbits(s: System) -> Orbit:
    x, v, gm = s.x[1:] - s.x[0], s.v[1:] - s.v[0], G * (s.mass[0] + s.mass[1:])
    r = np.linalg.norm(x, axis=1)
    h = np.cross(x, v)
    a = 1 / (2 / r - (v**2).sum(1) / gm)
    to_closest = np.cross(v, h) / gm[:, None] - x / r[:, None]
    e = np.linalg.norm(to_closest, axis=1)
    tilt = np.arctan2(np.hypot(h[:, 0], h[:, 1]), h[:, 2])
    node = np.arctan2(h[:, 0], -h[:, 1])
    line = np.c_[np.cos(node), np.sin(node), np.zeros(len(r))]
    side = np.cross(h / np.linalg.norm(h, axis=1)[:, None], line)
    turn = lambda d: np.arctan2((d * side).sum(1), (d * line).sum(1))
    w, u = turn(to_closest), turn(x)
    half = np.arctan2(np.sqrt(1 - e) * np.sin((u - w) / 2), np.sqrt(1 + e) * np.cos((u - w) / 2))
    mean = 2 * half - e * np.sin(2 * half)
    return Orbit(a, e, tilt, node, (node + w) % (2 * np.pi), (node + w + mean) % (2 * np.pi))


def tone(signal: np.ndarray, spacing: float) -> float:
    """The strongest frequency in a complex signal, much finer than a Fourier transform shows it."""
    window = np.hanning(len(signal))
    time = np.arange(len(signal)) * spacing
    first = np.fft.fftfreq(8 * len(signal), spacing)[np.argmax(np.abs(np.fft.fft(signal * window, 8 * len(signal))))]  # fmt: skip
    width = 1 / (8 * len(signal) * spacing)
    low, high = first - width, first + width
    for _ in range(60):  # The peak has one top, so thirds are enough to close in on it.
        a, b = low + (high - low) / 3, high - (high - low) / 3
        strong = [abs(np.sum(signal * window * np.exp(-2j * np.pi * f * time))) for f in (a, b)]
        low, high = (a, high) if strong[0] < strong[1] else (low, b)
    return (low + high) / 2


def leapfrog(s: System, step: float, count: int) -> System:
    """The simplest method of this kind, without ellipses. For comparison."""
    x, v = s.x + step / 2 * s.v, s.v.copy()
    for i in range(count):
        v = v + step * pull(s.mass, x)
        x = x + (step if i < count - 1 else step / 2) * v
    return System(s.mass, x, v)


def runge_kutta(s: System, step: float, count: int) -> System:
    """The usual method of fourth order, for comparison. It needs four times the work for a step."""
    x, v = s.x, s.v
    for _ in range(count):
        a1 = pull(s.mass, x)
        x2, v2 = x + step / 2 * v, v + step / 2 * a1
        a2 = pull(s.mass, x2)
        x3, v3 = x + step / 2 * v2, v + step / 2 * a2
        a3 = pull(s.mass, x3)
        x4, v4 = x + step * v3, v + step * a3
        a4 = pull(s.mass, x4)
        x, v = x + step / 6 * (v + 2 * v2 + 2 * v3 + v4), v + step / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
    return System(s.mass, x, v)
