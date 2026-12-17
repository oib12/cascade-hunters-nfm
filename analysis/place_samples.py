from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from readings import Features, Range, measure, print_features, read_features
from run_solver import FITTED_EPS, result_file

from cascade_sol.data.branches import splitting_mev
from cascade_sol.data.labels import CASCADE_NAMES, GRID_POINTS, PARAMETER_NAMES
from cascade_sol.data.sources import (
    QMC_EPS,
    QMC_FILES,
    CascadeMap,
    load_computed_ipt,
    load_ipt,
    load_ordered_qmc,
    load_qmc,
    load_sample,
)

ANALYSIS_FOLDER = Path(__file__).parent
THEORY_COLOURS = {"IPT": "C0", "QMC": "C1"}
SAMPLE_COLOUR = "#191919"
DRAWN_EPS = (2.5, 12.5)
PLACED_SAMPLES = ("Wong 2020", "Oh 2021 (same device)", "Choi 2021")


class Theory(NamedTuple):
    eps: np.ndarray
    splittings_mev: np.ndarray
    splitting_times_eps: Range


def main() -> None:
    grid_maps = [load_ipt(name) for name in CASCADE_NAMES]
    maps = {
        "Wong 2020": [load_sample("wong2020", "fig1c_low_res")],
        "Oh 2021 (same device)": [load_sample("oh2021", "fig1c")],
        "Choi 2021": [load_sample("choi2021natphys", "fig4a")],
        "Wong 2020, second device": [load_sample("wong2020", "fig3a")],
        "IPT, 86 cascades": grid_maps,
    }
    maps |= {fitted_name(eps): [load_computed_ipt(result_file(eps))] for eps in FITTED_EPS}
    maps |= {f"QMC, {variant}": [load_qmc(variant)] for variant in QMC_FILES}
    maps["QMC, 5.8 K, ordered"] = [load_ordered_qmc()]
    features = {name: read_features(sources) for name, sources in maps.items()}

    ipt = summarize_ipt(grid_maps)
    theories = {"IPT": ipt, "QMC": summarize_qmc(features["QMC, 11.6 K"].splitting_mev, ipt)}

    print_features(features)
    print_dependence_on_parameters(ipt)
    for sample in PLACED_SAMPLES:
        print_inferred_eps(sample, features[sample].splitting_mev, theories)
    draw_figure(theories, features)


def fitted_name(eps: float) -> str:
    return f"IPT, ε = {eps}"


def summarize_ipt(maps: list[CascadeMap]) -> Theory:
    eps = GRID_POINTS[:, PARAMETER_NAMES.index("eps")]
    splittings_mev = np.array([measure(splitting_mev, [source]).median for source in maps])
    splitting_times_eps = Range(*np.quantile(eps * splittings_mev, [0, 0.5, 1]))
    return Theory(eps, splittings_mev, splitting_times_eps)


def summarize_qmc(splitting: Range, ipt: Theory) -> Theory:
    parameter_range = np.array(ipt.splitting_times_eps) / ipt.splitting_times_eps.median
    splitting_times_eps = Range(*(QMC_EPS * np.array(splitting) * parameter_range))
    return Theory(np.array([QMC_EPS]), np.array([splitting.median]), splitting_times_eps)


def infer_eps(splitting: Range, theory: Theory) -> Range:
    return Range(
        low=theory.splitting_times_eps.low / splitting.high,
        median=theory.splitting_times_eps.median / splitting.median,
        high=theory.splitting_times_eps.high / splitting.low,
    )


def growth_over_grid(values: np.ndarray, parameter: int) -> float:
    other_parameters = np.delete(GRID_POINTS, parameter, axis=1)
    full_span = np.ptp(GRID_POINTS[:, parameter])
    growths = []
    for fixed_parameters in np.unique(other_parameters, axis=0):
        on_line = (other_parameters == fixed_parameters).all(axis=1)
        if np.ptp(GRID_POINTS[on_line, parameter]) == full_span:
            growths.append(values[on_line].max() / values[on_line].min())
    return float(np.median(growths))


def print_dependence_on_parameters(ipt: Theory) -> None:
    for parameter, name in enumerate(PARAMETER_NAMES):
        growth = growth_over_grid(ipt.splittings_mev, parameter)
        print(f"the IPT splitting changes by a factor of {growth:.2f} over {name}")


def print_inferred_eps(sample: str, splitting: Range, theories: dict[str, Theory]) -> None:
    print(sample)
    for name, theory in theories.items():
        print(f"    eps {infer_eps(splitting, theory)} from {name}")


def draw_figure(theories: dict[str, Theory], features: dict[str, Features]) -> None:
    plt.style.use(ANALYSIS_FOLDER / "figures.mplstyle")
    figure, (splitting_axis, arrival_axis, motion_axis) = plt.subplots(
        1, 3, figsize=(13, 4), width_ratios=(4, 3, 3), layout="constrained"
    )
    splittings = {name: values.splitting_mev for name, values in features.items()}
    draw_theories(splitting_axis, theories)
    draw_sample_splittings(splitting_axis, splittings)
    draw_fitted_splittings(splitting_axis, splittings)
    splitting_axis.set_title("The splitting measures ε, but IPT gives twice the value of QMC")
    splitting_axis.set(xlabel="dielectric constant ε", ylabel="splitting at ν = 0 (meV)")
    splitting_axis.set(xlim=DRAWN_EPS, ylim=(0, 95))

    draw_ranges(arrival_axis, {name: values.arrival_filling for name, values in features.items()})
    arrival_axis.set_title("The first branch arrives late")
    arrival_axis.set_xlabel("filling at which it reaches the Fermi level")

    motions = {name: values.far_branch_motion_mev for name, values in features.items()}
    draw_ranges(motion_axis, motions)
    motion_axis.set_title("The far branch stands still")
    motion_axis.set_xlabel("its motion over two electrons (meV)")
    motion_axis.tick_params(left=False, labelleft=False)
    figure.savefig(ANALYSIS_FOLDER / "figures" / "samples.png")


def draw_theories(axis: plt.Axes, theories: dict[str, Theory]) -> None:
    eps = np.linspace(*DRAWN_EPS, 200)
    label_eps = 5.2
    for name, theory in theories.items():
        colour = THEORY_COLOURS[name]
        low, median, high = theory.splitting_times_eps
        axis.fill_between(eps, low / eps, high / eps, color=colour, alpha=0.2, linewidth=0)
        axis.plot(eps, median / eps, color=colour)
        axis.plot(theory.eps, theory.splittings_mev, "o", color=colour, markersize=4, alpha=0.6)
        axis.text(label_eps, high / label_eps + 1, name, weight="bold")


def draw_sample_splittings(axis: plt.Axes, splittings: dict[str, Range]) -> None:
    labels = {"Oh 2021 (same device)": "Wong, Oh\n(one device)", "Choi 2021": "Choi 2021"}
    for sample, label in labels.items():
        height = splittings[sample].median
        axis.axhline(height, color=SAMPLE_COLOUR, linewidth=1, linestyle="--")
        axis.text(DRAWN_EPS[1] + 0.15, height, label, va="center")


def draw_fitted_splittings(axis: plt.Axes, splittings: dict[str, Range]) -> None:
    ring = {"markersize": 10, "markerfacecolor": "white", "markeredgewidth": 2.5}
    for eps in FITTED_EPS:
        height = splittings[fitted_name(eps)].median
        axis.plot(eps, height, "o", color=THEORY_COLOURS["IPT"], **ring)


def draw_ranges(axis: plt.Axes, ranges: dict[str, Range]) -> None:
    names_from_bottom = list(reversed(ranges))
    for row, name in enumerate(names_from_bottom):
        theory_name = name.split(",")[0]
        colour = THEORY_COLOURS.get(theory_name, SAMPLE_COLOUR)
        low, median, high = ranges[name]
        axis.plot([low, high], [row, row], color=colour, solid_capstyle="round")
        axis.plot(median, row, "o", color=colour, markersize=8)
    axis.set_yticks(range(len(ranges)), names_from_bottom)
    axis.set_xlim(left=0)


if __name__ == "__main__":
    main()
