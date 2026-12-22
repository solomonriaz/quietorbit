"""Compares the methods with the same amount of work, and measures how the planets move over a
million years. Writes results.json."""

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from quietorbit import (
    YEAR,
    energy,
    leapfrog,
    orbits,
    outer_planets,
    run,
    runge_kutta,
    tone,
    upright,
)

METHODS = {
    "Leapfrog": (leapfrog, 1, 1),
    "Leapfrog, six times the work": (leapfrog, 1, 6),
    "Runge and Kutta": (runge_kutta, 4, 1),
    "Runge and Kutta, six times the work": (runge_kutta, 4, 6),
    "`quietorbit`, 1 kick": (1, 1, 1),
    "`quietorbit`, 2 kicks": (2, 2, 1),
    "`quietorbit`, 3 kicks": (3, 3, 1),
    "`quietorbit`, 4 kicks": (4, 4, 1),
}  # the method, how often it computes the pull in one step, and its share of work


def go(method, state, step, count, every):
    """The states after every `every` steps, up to `count`."""
    if not callable(method):
        yield from run(state, step, count, kicks=method, every=every)
        return
    for _ in range(count // every):
        state = method(state, step, every)
        if np.linalg.norm(state.x, axis=1).max() > 1000:
            return  # A planet was thrown out.
        yield state


def drift(name):
    """The largest error of the energy in a thousand years, at the start and after a long time. All methods
    compute the pull of the planets once in 250 days."""
    method, pulls, work = METHODS[name]
    step = 250 * pulls / work
    begin = time.perf_counter()
    count, every = round(100_000 * YEAR / step), round(5 * YEAR / step)
    right = energy(outer_planets())
    errors = [abs(energy(s) / right - 1) for s in go(method, outer_planets(), step, count, every)]
    size = round(1000 * YEAR / (every * step))
    parts = {"first": errors[:size], "last": errors[size * 99 :]}
    return {k: max(v) if len(v) > size / 2 else None for k, v in parts.items()} | {
        "seconds": round(time.perf_counter() - begin, 1)
    }


def distance(job):
    """How far Jupiter is from its right place after a thousand years."""
    name, days = job
    method, pulls, _ = METHODS[name]
    whole = round(1000 * YEAR / 100) * 100
    count = round(whole / (days * pulls))
    states = list(go(method, outer_planets(), whole / count, count, count))
    (right,) = go(4, outer_planets(), 40, whole // 40, whole // 40)
    return float(np.linalg.norm(states[0].x[1] - right.x[1])) if states else None


def million():
    """Slow turns of the orbits, in seconds of arc for each year."""
    years, step = 1_000_000, 500
    every = round(400 * YEAR / step)
    begin = time.perf_counter()
    states = list(
        run(upright(outer_planets()), step, round(years * YEAR / step), kicks=2, every=every)
    )
    seconds = time.perf_counter() - begin
    spacing = every * step / YEAR
    all_orbits = [orbits(s) for s in states]
    e, tilt, node, closest, longitude = (
        np.array([getattr(o, n) for o in all_orbits])
        for n in ("roundness", "tilt", "node", "closest", "longitude")
    )
    arc = 360 * 3600
    turns = {
        "Jupiter, closest point": tone(e[:, 0] * np.exp(1j * closest[:, 0]), spacing) * arc,
        "Saturn, closest point": tone(e[:, 1] * np.exp(1j * closest[:, 1]), spacing) * arc,
        "Saturn, tilt": tone(np.sin(tilt[:, 1] / 2) * np.exp(1j * node[:, 1]), spacing) * arc,
    }
    angle = np.degrees((3 * longitude[:, 4] - 2 * longitude[:, 3] - closest[:, 4]) % (2 * np.pi))
    swing = 1 / abs(tone((angle - angle.mean()).astype(complex), spacing))
    x = np.array([s.x for s in states])
    changes = [energy(s) / energy(states[0]) - 1 for s in states]
    return {
        "years": years,
        "seconds": round(seconds),
        "turns": {k: round(v, 3) for k, v in turns.items()},
        "Pluto's angle": [round(float(angle.min())), round(float(angle.max()))],
        "Pluto's angle swings in years": round(swing),
        "Pluto is inside Neptune's distance": round(
            float(
                (
                    np.linalg.norm(x[:, 5] - x[:, 0], axis=1)
                    < np.linalg.norm(x[:, 4] - x[:, 0], axis=1)
                ).mean()
            )
            * 100,
            1,
        ),
        "closest Pluto and Neptune": round(
            float(np.linalg.norm(x[:, 5] - x[:, 4], axis=1).min()), 1
        ),
        "largest change of energy": max(abs(c) for c in changes),
        "sizes": [
            [
                round(float(v), 2)
                for v in (min(o.size[i] for o in all_orbits), max(o.size[i] for o in all_orbits))
            ]
            for i in range(5)
        ],
        "roundness": [
            [round(float(v), 3) for v in (e[:, i].min(), e[:, i].max())] for i in range(5)
        ],
    }


if __name__ == "__main__":
    steps = [250, 100, 50, 25]
    same_work = [name for name, m in METHODS.items() if m[2] == 1]
    with ProcessPoolExecutor() as pool:
        long = pool.submit(million)
        drifts = dict(zip(METHODS, pool.map(drift, METHODS)))
        jobs = [(name, days) for name in same_work for days in steps]
        far = dict(zip(jobs, pool.map(distance, jobs)))
        results = {
            "energy": drifts,
            "steps": steps,
            "Jupiter is off": {name: [far[name, days] for days in steps] for name in same_work},
            "million": long.result(),
        }
    with open("results.json", "w") as file:
        json.dump(results, file, indent=1)
    print(json.dumps(results, indent=1))
