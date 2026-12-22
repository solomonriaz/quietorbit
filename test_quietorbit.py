import numpy as np
import pytest

from quietorbit import (
    YEAR,
    G,
    System,
    at_rest,
    ellipse,
    energy,
    leapfrog,
    orbits,
    outer_planets,
    pull,
    run,
    runge_kutta,
    spin,
    tone,
    upright,
)

PLANETS = outer_planets()


def last(states):
    for state in states:
        pass
    return state


def test_the_planets_are_where_they_should_be():
    """Size of the orbits from any textbook: 5.2, 9.6, 19.2, 30.1 and 39.5 times that of the Earth."""
    orbit = orbits(PLANETS)
    assert orbit.size == pytest.approx([5.2, 9.55, 19.2, 30.1, 39.5], rel=0.01)
    assert orbit.roundness == pytest.approx([0.048, 0.054, 0.047, 0.009, 0.249], abs=0.008)


def test_ellipses_against_many_small_steps():
    rng = np.random.default_rng(0)
    for _ in range(20):
        x, v = rng.normal(size=(1, 3)), rng.normal(size=(1, 3)) * 0.5
        gm = np.array([1.0])
        if (v**2).sum() / 2 - 1 / np.linalg.norm(x) > -0.1:
            continue
        time = rng.uniform(-9, 9)
        y, w = x.copy(), v.copy()
        steps = 40_000
        h = time / steps
        near = np.inf
        y += h / 2 * w
        for i in range(steps):
            r = np.linalg.norm(y)
            near = min(near, r)
            w = w - h * y / r**3
            y = y + (h if i < steps - 1 else h / 2) * w
        if near > 0.2:
            assert np.allclose(ellipse(x, v, gm, time), (y, w), atol=1e-4)


def test_ellipses_there_and_back():
    rng = np.random.default_rng(1)
    x, v = rng.normal(size=(500, 3)), rng.normal(size=(500, 3)) * 0.6
    gm = np.full(500, 2.0)
    closed = (v**2).sum(1) / 2 - 2 / np.linalg.norm(x, axis=1) < -0.01
    x, v, gm = x[closed], v[closed], gm[closed]
    assert closed.sum() > 400
    y, w = ellipse(*ellipse(x, v, gm, 3.7), gm, 5.1)
    z, u = ellipse(x, v, gm, 8.8)
    assert np.allclose(y, z, atol=1e-7) and np.allclose(w, u, atol=1e-6)
    a = 1 / (2 / np.linalg.norm(x, axis=1) - (v**2).sum(1) / 2)
    for i in range(5):  # after one full round everything is as before
        round_trip = ellipse(
            x[i : i + 1], v[i : i + 1], gm[:1], float(2 * np.pi * np.sqrt(a[i] ** 3 / 2))
        )
        assert np.allclose(round_trip, (x[i : i + 1], v[i : i + 1]), atol=1e-7)


def test_a_body_that_flies_away():
    with pytest.raises(ValueError, match="flies away"):
        ellipse(np.array([[1.0, 0, 0]]), np.array([[0, 2.0, 0]]), np.array([1.0]), 1.0)


def test_two_bodies_are_solved_exactly():
    """With one planet there is nothing left for the kicks, so any step is fine."""
    two = at_rest(
        System(
            np.array([1.0, 0.3]),
            np.array([[0.0, 0, 0], [4, 0, 1]]),
            np.array([[0.0, 0, 0], [0, 0.009, 0]]),
        )
    )
    big, small = last(run(two, 5000, 7, kicks=1)), runge_kutta(two, 2, 17_500)
    assert np.allclose(big.x, small.x, atol=1e-7)
    assert energy(big) == pytest.approx(energy(two), rel=1e-12)


@pytest.mark.parametrize("kicks", [1, 2, 3, 4])
def test_all_methods_agree_about_a_century(kicks):
    exact = runge_kutta(PLANETS, 5, round(100 * YEAR / 5))
    ours = last(run(PLANETS, 100 * YEAR / 200, 200, kicks=kicks))
    far = np.abs(ours.x - exact.x).max()
    assert far < {1: 2e-3, 2: 2e-5, 3: 2e-5, 4: 2e-5}[kicks]


def test_the_error_shrinks_as_it_should():
    """Half the step gives a quarter of the error with one kick."""
    exact = runge_kutta(PLANETS, 2.5, 8000)
    wrong = [
        np.abs(last(run(PLANETS, 20_000 / n, n, kicks=1)).x - exact.x).max() for n in (50, 100, 200)
    ]
    assert wrong[0] / wrong[1] == pytest.approx(4, abs=0.5)
    assert wrong[1] / wrong[2] == pytest.approx(4, abs=0.5)


def test_what_must_not_change():
    states = list(run(PLANETS, 400, 5000, kicks=2, every=500))
    states.append(leapfrog(PLANETS, 40, 5000))
    assert len(states) == 11
    for state in states:
        assert energy(state) == pytest.approx(energy(PLANETS), rel=1e-5)
        assert np.allclose(spin(state), spin(PLANETS), rtol=1e-11)
        assert np.abs(state.mass @ state.x).max() < 1e-12


def test_stopping_in_between_changes_nothing():
    whole = last(run(PLANETS, 300, 60, kicks=3))
    parts = last(run(PLANETS, 300, 60, kicks=3, every=7 - 1))
    assert np.allclose(whole.x, parts.x, atol=1e-10)


def test_back_in_time():
    there = last(run(PLANETS, 500, 1000, kicks=2))
    back = last(run(there, -500, 1000, kicks=2))
    assert np.allclose(back.x, PLANETS.x, atol=1e-7)


def test_turning_a_system_upright():
    turned = upright(PLANETS)
    assert np.allclose(spin(turned)[:2], 0, atol=1e-18)
    assert spin(turned)[2] == pytest.approx(np.linalg.norm(spin(PLANETS)))
    assert energy(turned) == pytest.approx(energy(PLANETS))
    assert np.allclose(upright(turned).x, turned.x)


def test_the_pull():
    a = pull(np.array([1.0, 2.0]), np.array([[0.0, 0, 0], [2, 0, 0]]))
    assert np.allclose(a, [[G * 2 / 4, 0, 0], [-G / 4, 0, 0]])


def test_the_elements_of_an_orbit():
    """Builds a planet from known elements and reads them back."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        a, e, tilt, node, w, m = rng.uniform([1, 0.01, 0.1, 0, 0, 0], [9, 0.8, 3, 6.28, 6.28, 6.28])
        big = m
        for _ in range(200):
            big = m + e * np.sin(big)
        flat = np.array([a * (np.cos(big) - e), a * np.sqrt(1 - e * e) * np.sin(big), 0])
        speed = (
            np.sqrt(G / a**3)
            * a
            / (1 - e * np.cos(big))
            * np.array([-np.sin(big), np.sqrt(1 - e * e) * np.cos(big), 0])
        )
        z = lambda t: np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        lean = np.array(
            [[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]]
        )
        turn = z(node) @ lean @ z(w)
        orbit = orbits(
            System(
                np.array([1.0, 0.0]),
                np.array([[0.0, 0, 0], turn @ flat]),
                np.array([[0.0, 0, 0], turn @ speed]),
            )
        )
        assert (orbit.size[0], orbit.roundness[0], orbit.tilt[0]) == pytest.approx(
            (a, e, tilt), rel=1e-8
        )
        for found, true in (
            (orbit.node, node),
            (orbit.closest, node + w),
            (orbit.longitude, node + w + m),
        ):
            assert np.cos(found[0] - true) == pytest.approx(1, abs=1e-9)


def test_finding_a_frequency():
    time = np.arange(1000) * 5.0
    signal = 3 * np.exp(2j * np.pi * 0.001234 * time) + np.exp(-2j * np.pi * 0.01 * time)
    assert tone(signal, 5.0) == pytest.approx(0.001234, rel=1e-5)
