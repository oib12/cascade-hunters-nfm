# cascade-hunters-nfm

[日本語版](README.ja.md)

Solution for [Cascade Hunters](https://omniscale-ai.github.io/cascade-hunters), a challenge of the Machine Learning for Microscopy Hackathon 3: infer the twist angle θ, the dielectric constant ε and the tunnelling ratio w0/w1 of magic-angle graphene from STM cascade maps.

A CNN turns a map into a feature vector, and a conditional [Normalizing Flow Map](https://arxiv.org/abs/2610.22711) turns the features into a posterior over the parameters.

## Task 2: identify the model point

| Model | Dev score (60 maps) | Score on 12,000 fresh maps | −log p(truth) on fresh maps |
|---|---|---|---|
| CNN + Normalizing Flow Map, submitted | 1.000 | 1.000 | 0.000008 |
| CNN + softmax classifier, control | 1.000 | 1.000 | 0.000013 |
| Official baseline | 0.833 | – | – |

Fresh maps come from the official generator with new random numbers. The submitted model names the exact grid point for every one of them, at all three difficulty levels.

The score is at its ceiling, so it cannot show an advantage of the flow. The control (`--head classifier`) has the same encoder and the same training, and it gets there sooner: at step 1000 its −log p is 0.0001, that of the flow 0.0076.

### Reproduce the submission

Requires Linux, an NVIDIA GPU with a driver for CUDA 13, 15 GB of free disk space and [uv](https://docs.astral.sh/uv/). The times are for a DGX Spark (aarch64).

```bash
uv sync
uv run pytest
uv run python -m cascade_sol.train --name nfm                                     # 14 minutes
uv run python -m cascade_sol.submit --run runs/nfm --output submissions/nfm.csv   # prints the dev score
```

On first use, the dataset is downloaded (300 MB) and 100,000 training maps are simulated (1 minute, 3.2 GB in `~/.cache/cascade-sol`). All settings are in [config.py](src/cascade_sol/config.py) and can be changed on the command line (`--help`).

### How it works

1. **Simulate.** The official generator distorts the 86 theory cascades like an STM does: shifted and stretched axes, blur, background and noise, at the official strengths.
2. **Canonical map.** Every map goes onto one bias × filling grid. Each gate column is divided by its mean, because its scale is arbitrary, and missing pixels are marked.
3. **Encoder.** A small residual CNN. It keeps the position of every line, because the positions carry the physics, and it also sees the map on a compressed scale, which shows weak lines next to peaks that are a hundred times stronger.
4. **Flow.** The training labels lie on 86 isolated points, where a flow trained by maximum likelihood breaks down. NFM-D learns the density of slightly noised labels instead, here with an autoregressive spline flow.
5. **Answer.** The density at a small noise level gives a probability for each of the 86 grid points. The submission contains the most probable point and its uncertainty.

### How many maps it needs

![Error against the number of distinct training maps](analysis/figures/data_size.png)

Every point is a training of 2000 steps. With 1000 maps the network memorises its training data and finds the exact point for only 91.6 % of the hard fresh maps. From 30,000 maps on it finds all of them, and more maps change nothing. The submitted model uses 100,000 to leave a margin. The score is more forgiving than that: it is 0.998 already with 1000 maps.

More maps mean more calibrations, blurs, backgrounds and noise, not more physics: all of them come from the same 86 cascades.

## Task 1: theory against experiment

![Branches of three samples, the two IPT cascades fitted to them, and the QMC reference](analysis/figures/branches.png)

*Curvature of dI/dV along energy, which shows weak branches next to strong backgrounds. The arrows mark the splitting at zero filling. Each IPT cascade was computed at the ε whose splitting matches the sample above it (Task 3).*

| Map | Splitting at ν = 0 | First branch reaches the Fermi level at | Far branch moves by | Pinned windows, ν > 0 |
|---|---|---|---|---|
| Wong 2020 | 45 meV | ν = 0.84 | 1.3 meV | none |
| Oh 2021, same device | 44 meV | ν = 0.83 | 1.0 meV | 0.57–1.72, 1.85–2.10, 2.17–2.56, 2.66–2.84, 3.11–3.55 |
| Choi 2021 | 28 meV | ν = 0.70 | 1.0 meV | 1.05–3.04, 3.26–3.63 |
| IPT fitted to Wong and Oh, ε = 7.4 | 46 meV | ν = 0.30 | 15.8 meV | 0.30–0.80, 1.40–1.80, 2.40–2.80, 3.30–3.90 |
| IPT fitted to Choi, ε = 11.6 | 29 meV | ν = 0.30 | 16.5 meV | 0.30–0.80, 1.40–1.80, 2.40–2.80, 3.30–3.90 |
| IPT, ε = 6 | 55 meV | ν = 0.40 | 20.2 meV | 0.40–0.70, 1.40–1.80, 2.40–2.80, 3.40–3.80 |
| QMC, ε = 6 | 25 meV | ν = 0.14 | 16.1 meV | 0.14–0.89, 1.12–1.99, 2.15–2.97, 3.22–3.90 |

*The far branch is the one across the gap, followed from ν = −2.5 to −0.5. The two rows with ε = 6 have the same parameters, except for θ: 1.06° in IPT and 1.05° in QMC. All values are read with one fixed setting, which Task 3 varies to estimate the reading error.*

**Theory works** for the cascade itself: for every added electron, a new branch comes down to the Fermi level. With a suitable ε, the splitting also has the measured size.

**Theory fails** in three places, even at the fitted ε:

- The first branch reaches the Fermi level too early: at ν = 0.1–0.4, against 0.7–0.8 in the experiments.
- The far branch moves with the filling. In the experiments it stands still, near 15 meV (Wong 2020), 22 meV (Oh 2021) and 17 meV (Choi 2021).
- There is one pinned window per electron. In the experiments the windows are irregular, and they differ between the two measurements of one device, so they cannot place a sample.

## Task 3: where the real samples sit

**Result.** Wong 2020 and Oh 2021 sit at ε = 3.3 and 3.4, Choi 2021 at ε = 5.3; the table gives the ranges. These maps determine neither θ nor w0/w1. No point of the model reproduces them completely: physics is missing, and strain alone does not explain it.

![Splitting against the dielectric constant, arrival of the first branch, and motion of the far branch](analysis/figures/samples.png)

*Left: dots are the 86 cascades of the dataset, rings the two computed for this fit, and bands cover all θ and w0/w1 of the grid. Middle and right: experiments in black, bars cover 81 ways to read a map.*

**The feature that drives the fit** is the splitting at zero filling. It follows the Coulomb repulsion, which is proportional to 1/ε. In IPT it changes by a factor of 2.40 between ε = 4 and 10, 1.16 between w0/w1 = 0.7 and 0.9, and 1.04 between θ = 1.00° and 1.10°. So it measures ε, but not θ, and w0/w1 only adds to the uncertainty of ε.

| Sample | Splitting (meV) | ε read off IPT | ε after correction to QMC |
|---|---|---|---|
| Wong 2020 | 45.2 (44.8–46.0) | 7.3 (6.2–8.0) | **3.3 (2.7–3.7)** |
| Oh 2021, same device | 44.5 (43.5–46.5) | 7.4 (6.1–8.3) | **3.4 (2.7–3.8)** |
| Choi 2021 | 28.5 (21.0–30.0) | 11.6 (9.5–17.1) | **5.3 (4.2–8.0)** |

### How sure ε is

- **Consistency.** The two measurements of one device land at the same ε.
- **Solver bias.** At the same parameters (the rows with ε = 6 in Task 1), IPT gives twice the splitting of QMC, so an ε read off IPT is about twice too large. The pinned windows are biased as well: in IPT they are 0.3–0.4 electrons wide instead of 0.75–0.87, and they end 0.2 earlier. They are the same at ε = 7.4 and 11.6, so they cannot measure ε.
- **Limit of the correction.** It assumes that the QMC splitting also follows 1/ε. The single QMC point cannot test this.
- **Between the grid points.** The ε read off IPT are not in the dataset, and 11.6 lies beyond its range, so the official solver was run at both values, with θ = 1.06° and w0/w1 = 0.8 from the centre of the grid. The computed splitting is 45.6 meV (44.0–45.6) at ε = 7.4 and 28.8 meV (28.0–29.6) at ε = 11.6. Both match the samples, so the 1/ε law holds there too.
- **Strain.** In QMC, 0.15 % strain widens the splitting by 8 %. A strained sample therefore has a larger ε than the table says. The dataset states 0.4 % strain for Oh 2021.
- **Plausibility.** The reference value ε = 6 assumes graphene between two layers of hBN. An STM sample is open on one side, which may explain the smaller ε of Wong and Oh. The graphene of Choi lies on WSe2, which screens better than hBN and fits its larger ε. That map was taken on an AB site, while the theory is for AA sites: a further uncertainty that the range does not contain.
- **Twist angle.** The splitting hardly depends on θ, so the fit makes no statement that the measured twist angles could test.

### What the theory misses

- **No θ, ε and w0/w1 gives a full fit.** In the two fitted cascades, the first branch arrives at ν = 0.30, against 0.64–0.84 in the experiments, and the far branch moves by 16 meV, against 1–4 meV. The 86 cascades of the dataset do no better: ν = 0.40 at the latest, and 11 meV at least.
- **Strain helps, but is not the whole story.** In QMC, 0.15 % strain improves both features: the first branch arrives at ν = 0.40 instead of 0.14, and the far branch moves by 8 instead of 16 meV. [Crippa et al.](https://arxiv.org/abs/2509.19436) explain the still branch by strain. But [Wong et al.](https://arxiv.org/abs/1912.06145) show four more maps of their device, and the branch stands still in all of them, even at 0 % strain. Read off their Extended Data Fig. 2, it sits at 9 meV for 0 %, 11 meV for 0.1 % and 20–21 meV for 0.2 %.
- **Neither order nor temperature explains it.** In the ordered state (QMC at 5.8 K) the first branch arrives even earlier, and the far branch moves as much. A temperature of 46 K has a similar effect as strain, but the experiments ran at 6 K or below.

### Why the network is not used here

| Map | Answer (θ, ε, w0/w1) | Stated probability | Distance from the training data |
|---|---|---|---|
| IPT, truth 1.06°, 6, 0.8 | 1.06°, 6, 0.8 | 1.00 | 0.1 |
| QMC, truth 1.05°, 6, 0.8 | 1.02°, 8, 0.8 | 0.64 | 4.5 |
| Wong 2020 | 1.10°, 7, 0.8 | 0.52 | 4.2 |
| Wong 2020, fine scan | 1.10°, 7, 0.8 | 0.53 | 4.2 |
| Oh 2021, same device | 1.08°, 10, 0.8 | 0.91 | 3.1 |
| Choi 2021 | 1.08°, 7, 0.8 | 1.00 | 3.5 |

*Distance: to the nearest of 1000 simulated maps in feature space. 99 % of the simulated maps stay below 1.*

The network reads an IPT map correctly, also without noise. But it names a wrong point for the QMC map, and it places one device at ε = 7 and at ε = 10. The control of Task 2 is just as good on IPT maps, but it names other points for the same maps: 1.00°, 10, 0.7 for QMC and 1.08°, 4, 0.7 for Wong 2020. The network has learned IPT together with its bias, so neither its answers nor its probabilities hold for real samples.

## Analysis scripts

```bash
uv run python analysis/compare_branches.py                              # Task 1
uv run python analysis/place_samples.py                                 # Task 3
uv run python -m cascade_sol.train --name classifier --head classifier  # the control; 10 minutes
uv run python analysis/out_of_domain.py                                 # both networks on real maps; needs runs/nfm, too
uv run --group solver python analysis/run_solver.py                     # the two fitted cascades; 12 minutes
for n in 1000 3000 10000 30000 100000 300000 1000000; do
  uv run python -m cascade_sol.train --name maps-$n --train-maps.count $n --training.steps 2000
done
uv run python analysis/data_size.py
```

**Accuracy of the solver.** `run_solver.py` follows the procedure of the dataset and first recomputes one of its cascades (ε = 6). All 39 fillings converge, and 38 of them agree within 0.7 %. The last one, ν = 1.8, lies on a reset, where the model has two solutions: the dataset contains the other one. Both new cascades converge at all 40 fillings up to ν = 3.9.

Three further runs of both cascades test the numerics: with the filling swept downwards, with another number of threads, and with 3.7 times as many k points and half the energy step (`--sample_len 12 --dw 0.125 --eta 0.125`). The arrival of the first branch stays the same, and the splitting changes by at most one pixel of the map (0.8 meV). The solutions at the resets do vary, and with them the motion of the far branch, between 13 and 17 meV.

## Layout

```
src/cascade_sol/
  config.py      every default
  data/          simulation, canonical maps, labels, branch features
  models/        encoder, spline flow, NFM-D head, classifier control
  train.py       training loop
  posterior.py   trained model to grid probabilities
  scoring.py     probabilities to answers and metrics
  submit.py      dev score and submission file
analysis/        one script per figure or table, and the two computed cascades
submissions/     submitted answers
tests/
```

The official starter kit and solver are pinned in `pyproject.toml`, and the dataset revision in `src/cascade_sol/data/__init__.py`.

If the repository is on a network file system, put the virtual environment on a local disk before `uv sync`:

```bash
mkdir -p ~/.local/share/venvs/cascade-hunters-nfm
ln -s ~/.local/share/venvs/cascade-hunters-nfm .venv
```

## Sources and licences

The code is available under the [MIT licence](LICENSE), like the official starter kit and solver. The data are not part of this repository: they are downloaded from the dataset of the challenge and keep their own terms.

| Data | Source | Terms |
|---|---|---|
| Wong 2020 | D. Wong et al., [Nature 582, 198 (2020)](https://doi.org/10.1038/s41586-020-2339-0), [data](https://doi.org/10.5281/zenodo.3653524) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Oh 2021 | M. Oh et al., [Nature 600, 240 (2021)](https://doi.org/10.1038/s41586-021-04121-x), [data](https://doi.org/10.5281/zenodo.5722484) | CC BY 4.0 |
| Choi 2021 | Y. Choi et al., [Nature Physics 17, 1375 (2021)](https://doi.org/10.1038/s41567-021-01359-0), [data](https://doi.org/10.5281/zenodo.5173159) | CC BY 4.0 |
| QMC spectra | G. Rai, L. Crippa et al., [Phys. Rev. X 14, 031045 (2024)](https://doi.org/10.1103/PhysRevX.14.031045) | provided by L. Crippa for the challenge |
| IPT cascades and simulated maps | the organisers of the challenge, with the parameters of D. Călugăru et al., [arXiv:2303.03429](https://arxiv.org/abs/2303.03429) | CC BY 4.0 |

*Changes to the data: the figures show the maps against the filling instead of the gate voltage, and sharpened along the energy axis.*
