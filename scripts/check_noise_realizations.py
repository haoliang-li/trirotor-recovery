#!/usr/bin/env python3
"""Read saved recovery results for Section 5.3 and Table 3."""

import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import hashlib
from itertools import product
from pathlib import Path

from record_io import load_json, require

STARTS = (0, 5, 10, 13, 18, 23, 26, 31, 36, 39, 44, 49, 52, 57, 62, 65, 70, 75)
TUNINGS = (1.5, 2)
COMMON_BASELINES = ("LQR, r_w=1", "LQI, r_w=1", "NMPC", "INDI")
COMMON_CAP_SELECTIONS = (*COMMON_BASELINES, "MES, lambda_p=4")
PROTOCOL = {
    "horizon_s": 20, "hold_us": 4000, "entry_deadline_s": 12, "dwell_s": 2,
    "terminal": {"position_m": Decimal("0.02"), "velocity_m_s": Decimal("0.02"),
                 "roundoff": Decimal("2e-12")},
    "roundoff": {"actual": Decimal("1e-10"), "command": Decimal("1e-12"), "inside": Decimal("1e-10")},
}
INTEGRATION = {
    "method": "DOP853",
    "levels": [
        {"atol_normalized": Decimal("1e-11"), "rtol": Decimal("1e-9"), "max_step_s": Decimal("0.0005")},
        {"atol_normalized": Decimal("1e-12"), "rtol": Decimal("1e-10"), "max_step_s": Decimal("0.00025")},
    ],
    "tolerances": {"completion": Decimal("1e-9")},
}


def finite_number(value):
    return type(value) in (int, Decimal) and Decimal(value).is_finite()


def check_paired_verdicts(row, context):
    verdicts = row["accuracy_verdicts"]
    require(isinstance(verdicts, list) and len(verdicts) == 2
            and all(isinstance(flags, list) and len(flags) == row["n"] == len(STARTS)
                    and all(type(flag) is bool for flag in flags) for flags in verdicts),
            f"paired verdict coverage differs: {context}")
    first, second = verdicts
    require(first == second and sum(first) == row["recovered"],
            f"paired recovery verdicts or aggregate differ: {context}")


def check_recovery_total(counts, expected, design, noise):
    recovered = sum(counts)
    starts = len(counts) * len(STARTS)
    require((recovered, starts) == (expected, 198),
            f"{design}: Section 5.3 {noise} total {recovered}/{starts} differs from {expected}/198")
    return f"{recovered}/{starts}"


def check_noise_run(run, protocol, integration, context):
    stats = run["stats"]
    holds = round(protocol["horizon_s"] * 1_000_000 / protocol["hold_us"])
    require(
        run["exit_code"] == 0
        and run["verdict"] == "measured"
        and stats["reason"] is None
        and run["observation_calls"] == holds,
        f"noise run incomplete: {context}",
    )
    roundoff = protocol["roundoff"]
    end_time = stats["end_time_s"]
    completion = integration["tolerances"]["completion"]
    require(finite_number(end_time) and abs(end_time - protocol["horizon_s"]) <= completion,
            f"noise trace does not end at the paper's horizon: {context}")
    intervals = stats["internal_inside_intervals"]
    require(all(finite_number(start) and finite_number(end) and 0 <= start <= end <= end_time
                for start, end in intervals), f"dwell interval outside the completed trace: {context}")
    position = stats["final_position_error_20s_m"]
    velocity = stats["final_velocity_error_20s_m_s"]
    require(all(finite_number(value) and value >= 0 for value in (position, velocity)),
            f"invalid terminal norm: {context}")
    actual = stats["minimum_safety_margin"]
    command = stats["minimum_command_margin"]
    safe = (
        finite_number(actual) and actual >= -roundoff["actual"]
        and finite_number(command) and command >= -roundoff["command"]
    )
    entry = min(
        (
            start
            for start, end in intervals
            if start <= protocol["entry_deadline_s"] + roundoff["inside"]
            and end - start >= protocol["dwell_s"] - roundoff["inside"]
        ),
        default=None,
    )
    internal = safe and entry is not None
    terminal = protocol["terminal"]
    position_ok = position <= terminal["position_m"] + terminal["roundoff"]
    velocity_ok = velocity <= terminal["velocity_m_s"] + terminal["roundoff"]
    full = internal and position_ok and velocity_ok
    require(
        safe
        and internal
        and stats["internal_recovery"] is internal
        and stats["full_recovery"] is full
        and stats["internal_time_s"] == entry
        and stats["status"] == ("full-recovery" if full else "internal-only"),
        f"noise verdict mismatch against safety, dwell or terminal bounds: {context}",
    )
    return full, position_ok, velocity_ok


def check_common_cap_controls(summaries, terminal_limit):
    alternate = summaries["alternate_criteria"]
    expected = set(product((*COMMON_BASELINES, "LQR, searched"), (0, 1),
                           (Decimal("0.5"), 1, 2), (1, 2)))
    for row in alternate:
        design, accuracy, _, dwell = key = tuple(row[field] for field in
                                                  ("design", "accuracy", "thrust_pct", "dwell_s"))
        starts = 1 if design == "LQR, searched" and accuracy == 1 else 18
        recovered = 0
        if design == "LQR, searched":
            recovered = starts if dwell == 1 else (17 if accuracy == 0 else 0)
        require(key in expected and (row["starts"], row["recovered"]) == (starts, recovered),
                f"alternate thrust and dwell criterion differs: {key}")
        expected.remove(key)
    require(not expected, "alternate-criterion coverage differs")

    servo = summaries["internal_servo"]
    expected = set(product(COMMON_BASELINES, (1, 2), (0, 1)))
    require(len(servo) == len(expected)
            and {(r["design"], r["noise_scale"], r["accuracy"]) for r in servo} == expected
            and all((r["starts"], r["recovered"], r["unknown"]) == (18, 0, 0) for r in servo),
            "shared-noise internal-servo control differs")

    terminal = summaries["baseline_terminal_spec"]
    expected = set(product(COMMON_CAP_SELECTIONS, (0, 1)))
    require(len(terminal) == len(expected) and {(r["design"], r["accuracy"]) for r in terminal} == expected
            and all(r["starts"] == 18 and all(type(r[field]) in (int, Decimal)
                    and 0 <= r[field] <= terminal_limit for field in ("max_position_m", "max_velocity_m_s"))
                    for r in terminal), "shared specification-scaled terminal maxima differ")
    print("Table 3: all five common-cap selections meet the shared specification-scaled terminal bounds "
          "and miss dwell at both accuracies")
    print("  Six thrust-tolerance/dwell pairs and the shared internal-servo controls agree")


def replay_noise_streams(streams, scope):
    import numpy as np

    require(np.__version__ == "1.26.4", "noise replay requires NumPy 1.26.4")
    selected = {key: identity for key, identity in streams.items() if scope == "all" or key[0] == 0}
    for (draw, index), (seed, expected) in selected.items():
        draws = np.random.Generator(np.random.PCG64(seed)).standard_normal((5001, 13))
        digest = hashlib.sha256(draws.astype("<f8", copy=False).tobytes(order="C")).hexdigest()
        require(digest == expected, f"noise replay mismatch: realization {draw}, start {index}")
    print(f"NOISE STREAMS: PASS ({len(selected)} regenerated SHA-256 digests, {scope})")


def check_noise_realizations(root, *, replay_streams=None):
    records = root / "data/records"
    runtime = root / "data/runtime"
    protocol = load_json(runtime / "protocol.json")
    integration = load_json(runtime / "integration.json")
    require(protocol == PROTOCOL, "recovery protocol constants differ from the paper")
    require(integration == INTEGRATION, "DOP853 integration constants differ from the paper")
    cases = load_json(runtime / "cases.json")
    summaries = load_json(records / "shared-and-filtered-noise.json")
    require(set(summaries) == {"shared_1x", "shared_2x", "matched_demand",
                               "matched_lqr_shared_realization", "kalman_lqr", "searched",
                               "alternate_criteria", "internal_servo", "baseline_terminal_spec"},
            "shared and filtered noise record inventory differs")
    require(set(cases) == set(map(str, STARTS)), "nominal start indices differ")

    recorded_streams = {}
    per_draw = Counter()
    exceptions = set()
    for level in (1, 2):
        rows = load_json(records / f"mes-spec-noise-n{level}.json")["rows"]
        expected = set(product(range(11), TUNINGS, STARTS))
        for row in rows:
            draw, tuning, index = key = row["draw"], row["lambda_p_s_inv"], row["index"]
            context = f"MES lambda_p={tuning}, realization {draw}, noise scale {level}, start {index}"
            require(
                key in expected
                and row["level"] == level
                and row["case"] == cases[str(index)]["case"]
                and row["s"] == cases[str(index)]["s"]
                and row["scale_index"] == cases[str(index)]["scale_index"],
                f"invalid or duplicate noise key: {context}",
            )
            expected.remove(key)
            seed = (20261120 + 1000 * draw if draw else 20261112) + index
            identity = (row["seed"], row["standard_draws_sha256"])
            require(
                row["seed"] == seed
                and len(bytes.fromhex(identity[1])) == 32
                and identity == recorded_streams.setdefault((draw, index), identity),
                f"noise seed or stream identity mismatch across paired records: {context}",
            )
            runs = row["runs"]
            require(
                [r["accuracy"] for r in runs] == ([0] if draw == 0 and tuning == 2 else [0, 1]),
                f"accuracy coverage mismatch: {context}",
            )
            outcomes = [check_noise_run(r, protocol, integration, context) for r in runs]
            require(all(outcome == outcomes[0] for outcome in outcomes),
                    f"accuracy verdicts differ: {context}")
            full, position_ok, velocity_ok = outcomes[-1]
            if full:
                per_draw[level, tuning, draw] += 1
            else:
                require(
                    not position_ok and velocity_ok,
                    f"unexpected failure mode: {context}",
                )
                limit = protocol["terminal"]["position_m"]
                overshoots = [(run["stats"]["final_position_error_20s_m"] - limit) * 1000
                              for run in runs]
                require(all(mm <= Decimal("1.3") for mm in overshoots),
                        f"terminal position misses by more than 1.3 mm: {context}")
                exceptions.add(key)
        require(not expected, f"missing saved noise rows at scale {level}")

    require(len({bytes.fromhex(identity[1]) for identity in recorded_streams.values()}) == 198,
            "the 198 saved noise streams must have distinct digests")
    for tuning in TUNINGS:
        design = f"Certified MES lambda_p={tuning}"
        spec = [per_draw[1, tuning, draw] for draw in range(11)]
        doubled = [per_draw[2, tuning, draw] for draw in range(11)]
        spec_total = check_recovery_total(spec, 198, design, "specification-scaled")
        doubled_total = check_recovery_total(doubled, 197, design, "doubled")
        require(spec[0] == doubled[0] == 18, f"{design}: Table 3 shared counts differ")
        further_double = doubled[1:]
        require(spec[1:] == [18] * 10 and all(17 <= count <= 18 for count in further_double),
                f"{design}: Section 5.3 further-realization range differs")
        coverage = "first accuracy" if tuning == 2 else "both accuracies"
        print(f"{design}: shared 18/18 at both noise levels ({coverage})")
        print(f"  Ten further realizations: 18/18 per realization specification-scaled, "
              f"{min(further_double)}–{max(further_double)}/18 doubled")
        print(f"  Eleven realizations: {spec_total} specification-scaled, {doubled_total} doubled")
    require(exceptions == {(4, 1.5, 5), (4, 2, 5)}, "doubled-noise exceptions differ")
    print("  At doubled noise, the single miss per certified tuning met dwell and exceeded "
          "the 0.02 m final-position bound by at most 1.3 mm")

    matched = summaries["matched_demand"]
    draw_keys = {f"draw_{draw}" for draw in range(11)}
    require(set(matched) == {"MES_lambda3", "LQR_R31.622776601683793"}, "matched-demand inventory differs")
    for key, design, count in (("MES_lambda3", "MES lambda_p=3", 18),
                               ("LQR_R31.622776601683793", "Raw LQR r_w=31.6", 0)):
        require(set(matched[key]) == draw_keys, f"matched-demand draw coverage differs: {design}")
        for draw, row in matched[key].items():
            require(set(row) == {"n", "recovered", "accuracy_verdicts"} and row["recovered"] == count,
                    f"matched-demand results differ: {design}, {draw}")
            check_paired_verdicts(row, f"{design}, {draw}")
        print(f"Matched demand - {design}: {count}/18 in each of 11 specification-scaled realizations")
    print("  Full-recovery verdicts agree at both accuracies for all 396 matched-demand pairs")
    matched_lqr = summaries["matched_lqr_shared_realization"]
    require(set(matched_lqr) == {"servo_model", "no_servo_angle_noise"}
            and all(r == {"n": 18, "recovered": 0} for r in matched_lqr.values()),
            "shared matched-demand LQR recovery differs")
    print("Raw LQR r_w=31.6, shared specification-scaled: "
          "0/18 with the MES servo model and 0/18 with servo-angle noise removed")
    filtered = summaries["kalman_lqr"]
    require(set(filtered) == draw_keys
            and all(set(row) == {"N1", "N2"} and all(stats["n"] == 18 for stats in row.values())
                    for row in filtered.values()), "Kalman-filtered LQR inventory differs")
    filtered = [filtered[f"draw_{draw}"] for draw in range(11)]
    for draw, levels in enumerate(filtered):
        for noise, row in levels.items():
            require(set(row) == {"n", "recovered", "max_entry_s", "peak_raw_rad_s2", "accuracy_verdicts"}
                    and type(row["recovered"]) is int and 0 <= row["recovered"] <= 18
                    and all(type(row[field]) in (int, Decimal) and Decimal(row[field]).is_finite()
                            for field in ("max_entry_s", "peak_raw_rad_s2"))
                    and 0 < row["max_entry_s"] <= 12 and row["peak_raw_rad_s2"] > 0,
                    f"invalid Kalman-filtered bounds: draw {draw}, {noise}")
            check_paired_verdicts(row, f"Kalman-filtered LQR, draw {draw}, {noise}")
    kf_spec = [row["N1"]["recovered"] for row in filtered]
    kf_double = [row["N2"]["recovered"] for row in filtered]
    design = "Kalman-filtered LQR r_w=31.6"
    spec_total = check_recovery_total(kf_spec, 198, design, "specification-scaled")
    doubled_total = check_recovery_total(kf_double, 156, design, "doubled")
    entry = max(row["N1"]["max_entry_s"] for row in filtered)
    peak = max(row["N1"]["peak_raw_rad_s2"] for row in filtered)
    require(
        kf_spec == [18] * 11
        and min(kf_double) == 11 and max(kf_double) == 18
        and entry.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) == Decimal("10.32")
        and peak.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) == Decimal("1.97"),
        "Kalman-filtered LQR recovery differs",
    )
    print(f"{design}: 18/18 per realization specification-scaled (10.32 s, 1.97 rad/s^2), "
          f"{min(kf_double)}–{max(kf_double)}/18 per realization doubled")
    print(f"  Eleven realizations: {spec_total} specification-scaled, {doubled_total} doubled")
    print("  Full-recovery verdicts agree at both accuracies for all 396 filtered-LQR pairs")

    lower_peak = "LQR, low peak"
    expected_shared = {
        **dict.fromkeys(COMMON_CAP_SELECTIONS, 0), "MES, lambda_p=3": 18,
        "LQR, searched": 17, "MES, searched": 0,
        lower_peak: 18,
    }
    searched_observed = {design: {} for design in ("LQR, searched", "MES, searched", lower_peak)}
    for level in (1, 2):
        counts, runs = Counter(), Counter()
        seen = {}
        for row in summaries[f"shared_{level}x"]:
            design, index, accuracy = key = (row["design"], row["index"], row["accuracy"])
            require(
                set(row) == {"design", "index", "accuracy", "seed", "stream_sha256", "safe", "recovered"}
                and all(type(row[field]) is int for field in ("index", "accuracy", "seed"))
                and key not in seen and design in expected_shared and index in STARTS and accuracy in (0, 1)
                and (row["seed"], row["stream_sha256"]) == recorded_streams[0, index]
                and row["safe"] is True and type(row["recovered"]) is bool,
                f"shared run differs: {key}",
            )
            seen[key] = row["recovered"]
            counts[design, accuracy] += row["recovered"]
            runs[design, accuracy] += 1
        for design, index in product(expected_shared, STARTS):
            first, second = (design, index, 0), (design, index, 1)
            second_expected = level == 2 or (
                design not in ("MES, lambda_p=3", lower_peak)
                and (design != "LQR, searched" or index == 36))
            require(first in seen and (second in seen) == second_expected,
                    f"shared accuracy coverage differs: noise scale {level}, {design}, start {index}")
            require(second not in seen or seen[second] == seen[first],
                    f"shared accuracy verdicts differ: noise scale {level}, {design}, start {index}")

        noise = "specification-scaled" if level == 1 else "doubled"
        for design, count in expected_shared.items():
            require(counts[design, 0] == (count if level == 1 else 0),
                    f"shared-noise count differs: {design}")
            label = "Low-demand LQR" if design == lower_peak else design
            print(f"Shared {noise} - {label}: {counts[design, 0]}/18, "
                  f"{runs[design, 1]}/18 starts at second accuracy")
            if design in searched_observed:
                for accuracy in (0, 1):
                    if runs[design, accuracy]:
                        searched_observed[design][f"N{level}_a{accuracy}"] = {
                            "n": runs[design, accuracy], "recovered": counts[design, accuracy]}
    require(summaries["searched"] == searched_observed, "searched noise aggregates differ")
    check_common_cap_controls(summaries, Decimal("0.020000000002"))
    if replay_streams:
        replay_noise_streams(recorded_streams, replay_streams)
    print("TABLE 3 NOISE: PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root (default: parent of scripts/)",
    )
    parser.add_argument("--replay-streams", choices=("shared", "all"),
                        help="regenerate the shared or all PCG64 stream digests with NumPy")
    args = parser.parse_args()
    try:
        check_noise_realizations(args.root, replay_streams=args.replay_streams)
    except (ImportError, OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        raise SystemExit(f"TABLE 3 NOISE: FAIL: {error}") from error


if __name__ == "__main__":
    main()
