# How rare can gravitating events be?

**A lower bound on the collapse rate of Poissonian hybrid gravity from LISA Pathfinder**

code2box. Draft, version 0.1, 1 January 2027. Not peer reviewed.

[Read the paper (PDF)](collapse-rate.pdf) · [LaTeX source](collapse-rate.tex) · [Back to the puzzle](../../README.md)

## In plain words

Suppose gravity comes from random events in matter, and each event pulls on everything around it for an instant. On average the pulls add up to Newton's law. But if the events are rare, each one has to pull harder, and a body that floats freely in space gets shaken.

The European mission LISA Pathfinder let two metal cubes of about 2 kilograms each float side by side in a spacecraft, extremely quietly. They shook too little for events that are very rare. If this kind of gravity is real, there must be on average at least one event every 6,200 years for each proton or neutron. One cube alone would then have nearly six million billion events per second.

## What it shows

- **Main limit:** the collapse rate λ is above 5.1 × 10⁻¹² per second, at a nominal confidence of 95 percent. It comes from the published spectra of 13 noise runs.
- **A second limit from raw data:** λ is above 3.1 × 10⁻¹² per second. We tested this analysis by hiding artificial noise in the data, and it recovered the power of that noise to within 1 percent.
- **Where it matters:** both limits hold for every smearing length that tests of Newton's law allow. When gravity is smeared over more than 11 nanometers, the main limit is stronger than the one from the coldest known neutron star.

## What it doesn't show

- It doesn't show that gravity comes from such events. It limits one kind of model, in which the events are separate, independent and instantaneous.
- The run behind the main limit has not been tested with artificial noise. Every attempt to download its data from ESA's archive in December 2026 ended in a server error, so the test uses other days of the mission.

## Files

| File | What it is |
| --- | --- |
| [`collapse-rate.pdf`](collapse-rate.pdf), [`collapse-rate.tex`](collapse-rate.tex) | The paper and its source |
| [`code/flash-noise.py`](code/flash-noise.py) | The noise, the main limit and every number not listed below |
| [`code/hidden-signal.py`](code/hidden-signal.py), [`code/hidden-signal.c`](code/hidden-signal.c) | The test with artificial noise, and the limit from raw data |
| [`code/raw-bound.py`](code/raw-bound.py) | How solid the limit from raw data is |
| [`data/spectra.csv`](data/spectra.csv) | Values read from the figures of the mission's paper |
| [`output/`](output) | What the three programs printed |

## Run it again

You need Linux, Python 3.11 or later and `gcc`, but no Python packages. We used Python 3.12 and gcc 13. Each program runs eight processes at a time. Start in the `code` folder:

```sh
python3 flash-noise.py             | diff - ../output/flash-noise.txt      # about 20 seconds
python3 hidden-signal.py telemetry | diff - ../output/hidden-signal.txt    # about five minutes
python3 raw-bound.py telemetry     | diff - ../output/raw-bound.txt        # about half a minute
```

If a command prints nothing, your results are the same as ours. The second one creates the folder `telemetry`, downloads nine files (2.2 GB) from NASA's archive into it and checks each against its fingerprint.

`python3 hidden-signal.py telemetry new` hides a fresh set of secret signals and looks for those.

To build the PDF, run `tectonic collapse-rate.tex`.

The first comment in `hidden-signal.c` still names an earlier draft of the paper. That program was frozen before the secret signals were drawn, and its fingerprint is printed in the results, so it stays as it is.

## Data and credits

- `spectra.csv` holds values that we read from figures in: M. Armano et al. (LISA Pathfinder Collaboration), *In-depth analysis of LISA Pathfinder performance results*, [Phys. Rev. D 110, 042004 (2024)](https://doi.org/10.1103/PhysRevD.110.042004), [arXiv:2405.05207](https://arxiv.org/abs/2405.05207), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Columns: run number, start date, length in days, frequency in mHz, then the lower end, median and upper end of the amplitude in fm/s²/√Hz. For run 10 only the median could be read.
- The raw telemetry is public and comes from NASA's [HEASARC archive](https://heasarc.gsfc.nasa.gov/W3Browse/all/lpffiles.html). This research has made use of data and/or software provided by the High Energy Astrophysics Science Archive Research Center (HEASARC), which is a service of the Astrophysics Science Division at NASA/GSFC.

## Cite

> code2box, *A lower bound on the collapse rate of Poissonian hybrid gravity from LISA Pathfinder*, draft version 0.1, 1 January 2027, https://github.com/code2box/resolution
