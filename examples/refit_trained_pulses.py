"""
examples/refit_trained_pulses.py
================================
The trained pulses and the MCC per 1,000 parameters of
``docs/results/rydberg-trained-pulses-benchmark.md`` (#918), from the JSON
lines of ``examples/benchmark_rydberg_features.py``.

The runner's lines record a trained arm's model class and config, not its
trained weights.  This script recovers them without changing the runner:

``refit RESULTS ... --out PULSES``
    For every computed (not reused) ``A-hybrid`` line at the requested
    ``V/Ω`` and every computed ``B-hybrid`` line, rebuild the fold's split as
    the runner's ``run_dataset`` builds it (the same data, checked by its
    ``data_sha256``, outer folds, validation split and SMOTE rows, each
    index set checked against the line), build the model from the fold's
    ``init_seed`` with the layer of the line's grid point (its config
    checked against the line's ``feature_map``), and train it once with the
    line's recorded ``hyperparameters`` and ``batch_seed``: the line's final
    fit, without its tuning.  A refit is the line's model only if its
    ``mcc``, ``threshold`` and ``epochs`` equal the line's; each output row
    records the three checks, the untrained pulse (``start``), the trained
    one and the head, one JSON object per line.

``tables RESULTS ... --pulses PULSES``
    Print, as Markdown, per dataset: **MCC per 1,000 parameters** beside MCC
    for every row of the summariser (arm, head, grid point; arm B and
    ``B-hybrid`` once per ``γ/Ω``), the mean over the folds of
    :func:`hqnn_forge.evaluation.parameter_efficiency` of each line's
    ``n_parameters`` and ``mcc``; and **the trained pulses**, per arm and
    grid point of ``PULSES``, each segment's ``Ω_k/Ω`` and ``Δ_k/Ω`` and the
    phase difference ``φ_2 − φ_1`` (the common phase does not reach the
    output) over the folds, as mean ± sample standard deviation and range,
    beside the untrained start.  Only refits that matched their line enter
    the pulse tables; the count of matches is printed above them.

Rows are keyed as the summariser keys them (its ``_rows``), so a reused
``B-hybrid`` line is counted once.  ``RESULTS`` may be several files of one
run, read together as one (the note's two invocations per dataset).

Usage::

    python examples/refit_trained_pulses.py refit \\
        docs/results/rydberg_trained_pulses_control.jsonl.xz \\
        docs/results/rydberg_trained_pulses_churn.jsonl.xz \\
        --v-over-omega 1 10 --data-path data/raw --out pulses.jsonl
    python examples/refit_trained_pulses.py tables \\
        docs/results/rydberg_trained_pulses_control.jsonl.xz \\
        docs/results/rydberg_trained_pulses_churn.jsonl.xz --pulses pulses.jsonl

The script reads the runner's and the summariser's module-level helpers,
private ones included; it is part of the note, not of the library.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hqnn_forge.evaluation import parameter_efficiency

_HERE = Path(__file__).resolve().parent


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _load("benchmark_rydberg_features")
summary = _load("summarise_rydberg_benchmark")

TRAINED_ARMS: tuple[str, ...] = ("A-hybrid", "B-hybrid")


def settings_of(line: Mapping[str, Any]) -> Any:
    """The runner's ``Settings`` of a line, from its recorded ``settings`` (lists as tuples)."""
    s = dict(line["settings"])
    for name, value in s.items():
        if isinstance(value, list):
            s[name] = tuple(value)
    s["search_space"] = {k: tuple(v) for k, v in s["search_space"].items()}
    return bench.Settings(**s)


def read(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """The lines of every file in ``paths``, in order, read with the runner's ``read_records``."""
    return [r for path in paths for r in bench.read_records(path)]


def wanted(
    lines: Iterable[Mapping[str, Any]], v_over_omega: Sequence[float]
) -> list[Mapping[str, Any]]:
    """The computed trained lines to refit: ``A-hybrid`` at ``v_over_omega``, every ``B-hybrid``."""
    return [
        r
        for r in lines
        if r["arm"] in TRAINED_ARMS
        and r.get("reused_from_v_over_omega") is None
        and (r["arm"] == "B-hybrid" or r["v_over_omega"] in v_over_omega)
    ]


def refit(
    line: Mapping[str, Any], data: dict[str, tuple[Any, Any]], data_path: Path | None
) -> dict[str, Any]:
    """Refit one trained line's final model and return its pulse, head and checks."""
    settings = settings_of(line)
    name = line["dataset"]
    if name not in data:
        X, y, _ = bench.load_dataset(name, settings, path=data_path)
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.asarray(y).astype(np.int64)
        data[name] = (X, y)
    X, y = data[name]
    if bench.fingerprint(X, y) != line["data_sha256"]:
        raise ValueError(f"{name}: the data's digest differs from the line's data_sha256")
    split_seed, per_fold = bench.fold_seeds(settings.random_state, name, settings.n_splits)
    outer = bench.stratified_kfold(y, settings.n_splits, random_state=split_seed)
    k = line["fold"]
    train_part, test_idx = outer[k]
    seeds = per_fold[k]
    inner_train, inner_val = bench.stratified_kfold(
        y[train_part], settings.validation_folds, random_state=seeds["inner_seed"]
    )[0]
    train_idx, val_idx = train_part[inner_train], train_part[inner_val]
    for field, idx in (("train_idx", train_idx), ("val_idx", val_idx), ("test_idx", test_idx)):
        if np.sort(idx).tolist() != line[field]:
            raise ValueError(f"{name} fold {k}: the rebuilt {field} differs from the line's")
    split = bench.make_split(
        X,
        y,
        train_part,
        train_idx,
        val_idx,
        test_idx,
        n_components=settings.n_atoms,
        smote_seed=seeds["smote_seed"],
    )
    rep = bench._pulse_representation(
        settings, line["arm"], line["v_over_omega"], line["gamma_over_omega"], line["geometry"]
    )
    if rep.config != line["feature_map"]:
        raise ValueError(
            f"{name} fold {k}: the layer's config differs from the line's feature_map"
        )
    model = bench.build_model(
        "hybrid", split.inputs.shape[1], settings, seeds["init_seed"], layer=rep.layer
    )
    start = model.quantum_layer.pulse().numpy().copy()
    fit = bench.fit_and_score(
        model,
        split.inputs,
        split,
        line["hyperparameters"],
        loss=settings.loss,
        batch_seed=seeds["batch_seed"],
    )
    return {
        "dataset": name,
        "arm": line["arm"],
        "geometry": line["geometry"],
        "v_over_omega": line["v_over_omega"],
        "gamma_over_omega": line["gamma_over_omega"],
        "fold": k,
        "mcc_line": line["mcc"],
        "mcc_refit": fit.mcc,
        "mcc_equal": fit.mcc == line["mcc"],
        "threshold_equal": fit.threshold == line["threshold"],
        "epochs_equal": fit.epochs == line["epochs"],
        "omega": settings.omega,
        "start": start.tolist(),
        "trained": model.quantum_layer.pulse().numpy().tolist(),
        "head_weight": model.head.weight.detach().double().numpy().ravel().tolist(),
        "head_bias": float(model.head.bias.detach().double().item()),
    }


def _fmt(value: float, digits: int = 3) -> str:
    return "–" if not math.isfinite(value) else f"{value:.{digits}f}"


def _spread(values: Sequence[float]) -> str:
    """``mean ± sd [min, max]`` of ``values``; the sd is ``–`` for one value."""
    a = np.asarray(values, dtype=np.float64)
    sd = float(a.std(ddof=1)) if a.size > 1 else math.nan
    return f"{_fmt(float(a.mean()))} ± {_fmt(sd)} [{_fmt(float(a.min()))}, {_fmt(float(a.max()))}]"


def efficiency_table(records: Sequence[Mapping[str, Any]]) -> str:
    """MCC and MCC per 1,000 parameters of every row of one group, means over the folds."""
    rows = summary._rows(records)
    out = [
        "| arm | head | V/Ω | γ/Ω | n | params | MCC mean | MCC per 1,000 parameters |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(rows, key=summary._sort):
        arm, head, _, v, gamma = key
        folds = rows[key]
        lines = [folds[k] for k in sorted(folds)]
        counts = {int(r["n_parameters"]) for r in lines}
        if len(counts) != 1:
            raise ValueError(f"{summary._label(key)}: lines with different n_parameters {counts}")
        params = counts.pop()
        split = lines[0].get("n_parameters_split")
        params_text = (
            f"{params} ({split['pulse']} + {split['head']})" if split is not None else str(params)
        )
        mcc = float(np.mean([r["mcc"] for r in lines]))
        eff = float(
            np.mean([parameter_efficiency(int(r["n_parameters"]), r["mcc"]) for r in lines])
        )
        out.append(
            f"| {arm} | {head} | {'–' if v is None else f'{v:g}'} | "
            f"{'–' if gamma is None else f'{gamma:g}'} | {len(lines)} | {params_text} | "
            f"{_fmt(mcc)} | {_fmt(eff, 1)} |"
        )
    return "\n".join(out)


def pulse_tables(pulses: Sequence[Mapping[str, Any]]) -> str:
    """The trained pulses of one dataset, per arm and grid point, against the untrained start."""
    out: list[str] = []
    matched = [p for p in pulses if p["mcc_equal"] and p["threshold_equal"] and p["epochs_equal"]]
    out.append(
        f"Refits equal to their line in `mcc`, `threshold` and `epochs`: {len(matched)} of "
        f"{len(pulses)}; only those enter the tables."
    )
    cells: dict[tuple[str, float | None, float], list[Mapping[str, Any]]] = {}
    for p in matched:
        v = None if p["arm"] == "B-hybrid" else p["v_over_omega"]
        cells.setdefault((p["arm"], v, p["gamma_over_omega"]), []).append(p)
    for (arm, v, gamma), group in sorted(
        cells.items(), key=lambda item: (item[0][0], -1.0 if item[0][1] is None else item[0][1])
    ):
        group = sorted(group, key=lambda p: p["fold"])
        omega = group[0]["omega"]
        start = np.asarray(group[0]["start"], dtype=np.float64)
        if any(not np.array_equal(np.asarray(p["start"]), start) for p in group):
            raise ValueError(f"{arm}: the untrained start differs between folds")
        trained = np.asarray([p["trained"] for p in group], dtype=np.float64)  # (folds, K, 3)
        where = f"γ/Ω = {gamma:g}" if v is None else f"V/Ω = {v:g}, γ/Ω = {gamma:g}"
        out.append("")
        out.append(f"`{arm}`, {where}, {len(group)} folds:")
        out.append("")
        out.append("| quantity | untrained start | trained: mean ± sd [min, max] over the folds |")
        out.append("|---|---|---|")
        for k in range(trained.shape[1]):
            out.append(
                f"| Ω_{k + 1}/Ω | {_fmt(start[k, 0] / omega)} | "
                f"{_spread(trained[:, k, 0] / omega)} |"
            )
        for k in range(trained.shape[1]):
            out.append(
                f"| Δ_{k + 1}/Ω | {_fmt(start[k, 1] / omega)} | "
                f"{_spread(trained[:, k, 1] / omega)} |"
            )
        for k in range(1, trained.shape[1]):
            out.append(
                f"| φ_{k + 1} − φ_{k} (rad) | {_fmt(start[k, 2] - start[k - 1, 2])} | "
                f"{_spread(trained[:, k, 2] - trained[:, k - 1, 2])} |"
            )
    return "\n".join(out)


def tables(paths: Sequence[Path], pulses_path: Path) -> str:
    records = read(paths)
    pulses = [json.loads(line) for line in pulses_path.read_text().splitlines() if line.strip()]
    out: list[str] = []
    for (dataset, _bonds), group in summary.groups(records).items():
        out.append(f"## {dataset}")
        out.append("")
        out.append("### MCC per 1,000 parameters")
        out.append("")
        out.append(efficiency_table(group))
        out.append("")
        out.append("### Trained pulses")
        out.append("")
        out.append(pulse_tables([p for p in pulses if p["dataset"] == dataset]))
        out.append("")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1] if __doc__ else None)
    sub = parser.add_subparsers(dest="command", required=True)
    p_refit = sub.add_parser("refit", help="refit trained lines and write their pulses")
    p_refit.add_argument("results", type=Path, nargs="+")
    p_refit.add_argument("--v-over-omega", type=float, nargs="+", default=[1.0, 10.0])
    p_refit.add_argument("--data-path", type=Path, default=None)
    p_refit.add_argument("--out", type=Path, required=True)
    p_tables = sub.add_parser("tables", help="print MCC per 1,000 parameters and the pulses")
    p_tables.add_argument("results", type=Path, nargs="+")
    p_tables.add_argument("--pulses", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "tables":
        print(tables(args.results, args.pulses))
        return
    data: dict[str, tuple[Any, Any]] = {}
    with args.out.open("w") as f:
        for line in wanted(read(args.results), args.v_over_omega):
            row = refit(line, data, args.data_path)
            f.write(json.dumps(row) + "\n")
            f.flush()
            checks = (row["mcc_equal"], row["threshold_equal"], row["epochs_equal"])
            print(
                f"{row['dataset']} {row['arm']} V/Ω={row['v_over_omega']:g} "
                f"γ/Ω={row['gamma_over_omega']:g} fold {row['fold']}: "
                f"mcc, threshold, epochs equal {checks}",
                flush=True,
            )


if __name__ == "__main__":
    main()
