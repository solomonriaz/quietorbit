# quietorbit

[![tests](https://github.com/solomonriaz/quietorbit/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/quietorbit/actions/workflows/tests.yml)

`quietorbit` computes how Jupiter, Saturn, Uranus, Neptune and Pluto move around the Sun for a million years. This takes about a minute. Most methods make a tiny mistake in every step, and the mistakes add up. Here, the energy of all bodies together is still right to one part in a million at the end. In nearly the same computing time, the simple leapfrog method was about 80 times less exact, and the well known method of Runge and Kutta lost a planet.

```python
from quietorbit import energy, orbits, outer_planets, run

planets = outer_planets()
before = energy(planets)
for i, later in enumerate(run(planets, step=500, count=5 * 7305, every=7305), start=1):
    change = energy(later) / before - 1
    saturn = orbits(later).roundness[1]
    print(f"after {i}0,000 years: energy {change:+.1e}, roundness of Saturn's orbit {saturn:.3f}")
```

```
after 10,000 years: energy -2.2e-07, roundness of Saturn's orbit 0.021
after 20,000 years: energy -3.3e-07, roundness of Saturn's orbit 0.035
after 30,000 years: energy -1.7e-07, roundness of Saturn's orbit 0.069
after 40,000 years: energy +9.6e-09, roundness of Saturn's orbit 0.081
after 50,000 years: energy -5.4e-07, roundness of Saturn's orbit 0.066
```

## Inspired by xAI

xAI was founded to [understand the true nature of the universe](https://techcrunch.com/2023/07/12/elon-musk-wants-to-build-ai-to-understand-the-true-nature-of-the-universe/). That is a large goal, so I picked a small question that people have asked for centuries. Will the planets stay where they are? To look that far ahead, a computer has to add up hundreds of thousands of steps without spoiling the answer. I liked that a better idea helps more here than a faster computer.

This is an independent project. It is not affiliated with xAI.

## How it works

**Split the motion.** The Sun pulls at a planet hundreds of times harder than the other planets do. With the Sun alone, every planet would follow an ellipse, and the place on an ellipse can be computed for any time, near or far. So a step has two parts. The planets follow their ellipses for a while, and then they pull at each other for a moment. This is the method of [Wisdom and Holman](https://doi.org/10.1086/115978).

**Why the energy stays.** Doing the two parts by turns is almost the exact motion of another system, which is very close to the real one. This other system keeps its own energy. So the real energy goes up and down a little and comes back.

**More kicks.** A step can have two, three or four moments at which the planets pull at each other. Their times and weights are those that Gauss found for adding up a curve. [Laskar and Robutel](https://doi.org/10.1023/A:1012098603882) showed how much this helps.

**Slow changes.** The orbits themselves turn and stretch over tens of thousands of years. `orbits` gives their size, roundness and tilt. `tone` finds how fast something turns, much finer than a plain Fourier transform does.

## Results

From `results.json`, written by `python benchmark.py`.

The first table shows the largest error of the energy, compared with the energy itself. All methods compute the pull between the bodies once in 250 days, or six times as often where it says so. The simulation covers 100,000 years, and the seconds are for all of them.

| Method | First 1,000 years | Last 1,000 years | Seconds |
| --- | --- | --- | --- |
| Leapfrog | 1.6e-03 | 1.5e-03 | 1.8 |
| Leapfrog, six times the work | 7.0e-05 | 7.2e-05 | 7.1 |
| Runge and Kutta | lost a planet | lost a planet | 0.0 |
| Runge and Kutta, six times the work | 1.2e-02 | lost a planet | 0.7 |
| `quietorbit`, 1 kick | 3.5e-06 | 3.6e-06 | 9.1 |
| `quietorbit`, 2 kicks | 8.5e-07 | 9.3e-07 | 9.0 |
| `quietorbit`, 3 kicks | 1.1e-05 | 1.1e-06 | 9.3 |
| `quietorbit`, 4 kicks | 4.4e-07 | 5.1e-07 | 9.0 |

This is how far Jupiter is from its right place after 1,000 years, in distances between the Earth and the Sun. The columns say how often the pull was computed.

| Method | Every 250 days | Every 100 days | Every 50 days | Every 25 days |
| --- | --- | --- | --- | --- |
| Leapfrog | 7.1 | 10 | 4.4 | 1.2 |
| Runge and Kutta | lost | lost | 9.4 | 2.3 |
| `quietorbit`, 1 kick | 5.6e-04 | 9.2e-05 | 2.3e-05 | 5.8e-06 |
| `quietorbit`, 2 kicks | 2.5e-03 | 1.5e-06 | 3.0e-07 | 6.1e-08 |
| `quietorbit`, 3 kicks | 0.049 | 8.2e-07 | 3.2e-07 | 7.0e-08 |
| `quietorbit`, 4 kicks | 1.6e-03 | 2.9e-06 | 3.5e-07 | 7.6e-08 |

In a million years, the orbits turn many times. These are the speeds in arcseconds per year, next to those of [Laskar and others](https://arxiv.org/abs/1103.1084). Their model has all planets, and mine has only the outer ones, so small differences are expected.

| What turns | Here | Published |
| --- | --- | --- |
| Jupiter, closest point | 4.231 | 4.257 |
| Saturn, closest point | 28.272 | 28.245 |
| Saturn, tilt | -26.324 | -26.348 |

Pluto crosses the orbit of Neptune, but the two never meet. Whenever Pluto is closest to the Sun, Neptune is far away. In the simulation, the angle that describes this stays between 95° and 262° and swings back and forth once in 20,053 years. The two never come closer than 16.9 times the distance between the Earth and the Sun.

## Where it fails

- If two planets come close to each other, the pull between them is not small any more, and the trick stops working. Programs for such systems have to change the method for a while. This one does not.
- Long steps with many kicks can be worse than short steps with one. With a pull every 250 days, three kicks mean steps of 750 days, and Jupiter is off by 0.049 after 1,000 years.
- A body that flies away for good stops the program with an error, because only closed orbits are ellipses.

## Run it

```
git clone https://github.com/solomonriaz/quietorbit
cd quietorbit
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

There is only gravity between points. There is no relativity, there are no moons, and the inner planets are counted as a part of the Sun. The start values come from the book "Geometric Numerical Integration" by Hairer, Lubich and Wanner and have about eight digits. Over a million years, their small errors add up, so the place of a planet on its orbit should not be trusted. The shape and the tilt of the orbits change slowly and are more reliable.

## License

MIT, for the code in this repository.
