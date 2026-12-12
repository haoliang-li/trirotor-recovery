"""Check the nominal demand cap, paired accuracy records and held-out results in Table 3."""

import csv
from collections import defaultdict
from decimal import Context, Decimal, ROUND_HALF_UP, localcontext
from itertools import product
from pathlib import Path

from record_io import load_json, require

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "data/records"
TRIMS = tuple(f"j{jam}_o{offset:+.1f}" for jam in (1, 2) for offset in (-0.5, 0, 0.5))
STARTS = {13 * trim + level for trim in range(6) for level in (0, 5, 10)}
START_COUNT = len(STARTS)
METRICS = ("max_entry_s", "peak_raw_rad_s2")
NOMINAL_FIELDS = ("family", "setting", "start_index", "accuracy", "recovered", "entry_s", "peak_raw_rad_s2")
QR_FIELDS = ("start_index", "accuracy", "original_entry_s", "qr_entry_s",
             "original_peak_rad_s2", "qr_peak_rad_s2")
HELD_OUT_FIELDS = ("start_id", "accuracy", "internal_recovery", "recovered",
                   "final_position_m", "final_velocity_m_s")
QR_SETTING = "1.5/50/0.001"
METRIC_TOLERANCES = (Decimal("1e-6"), Decimal("1e-10"))
TERMINAL_TOLERANCES = (Decimal("1e-10"), Decimal("1e-10"))


def read_rows(name, fields):
    with (RECORDS / name).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(fields), f"{name}: unexpected CSV columns")
        for row in reader:
            require(None not in row and all(value is not None for value in row.values()),
                    f"{name}: wrong number of CSV fields")
            yield row


def flag(value):
    require(value in ("true", "false"), f"invalid binary verdict: {value}")
    return value == "true"


def valid_measure(value, upper=None):
    return (type(value) in (int, Decimal) and Decimal(value).is_finite() and value >= 0
            and (upper is None or value <= upper))


def check_bounds(entry, peak, setting):
    require(valid_measure(entry, 12) and valid_measure(peak), f"{setting}: invalid entry time or demand")


def read_nominal_starts():
    starts = defaultdict(lambda: ({}, {}))
    for row in read_rows("nominal-starts.csv", NOMINAL_FIELDS):
        family, setting = row["family"], row["setting"]
        index, accuracy = int(row["start_index"]), int(row["accuracy"])
        require(index in STARTS and accuracy in (0, 1), f"{family} {setting}: unknown start or accuracy")
        observations = starts[family, setting][accuracy]
        require(index not in observations, f"{family} {setting}: duplicate start {index}, accuracy {accuracy}")
        verdict = flag(row["recovered"])
        entry = Decimal(row["entry_s"]) if row["entry_s"] else None
        peak = Decimal(row["peak_raw_rad_s2"]) if row["peak_raw_rad_s2"] else None
        if family in ("LQI", "NMPC", "searched"):
            require(valid_measure(peak) and (valid_measure(entry, 12) if verdict else entry is None),
                    f"{family} {setting}: invalid per-start measures at {index}, accuracy {accuracy}")
        else:
            require(entry is None and peak is None, f"{family} {setting}: unexpected per-start measures")
        observations[index] = (verdict, entry, peak)
    return starts


def check_agreement(first, second, tolerances, label):
    require(all((left is None and right is None)
                or (left is not None and right is not None and abs(left - right) <= tolerance)
                for left, right, tolerance in zip(first, second, tolerances, strict=True)),
            f"{label}: accuracy measures differ")


def paired_counts(observations, label, second_sizes):
    first, second = observations
    require(set(first) == STARTS and set(second) <= set(first) and len(second) in second_sizes,
            f"{label}: first/second start inventory differs")
    counts = [sum(row[0] for row in trials.values()) for trials in observations]
    lower = max(0, counts[0] - (len(first) - len(second)))
    upper = min(counts[0], len(second))
    require(lower <= counts[1] <= upper, f"{label}: second-accuracy count outside subset bounds")
    for index, (second_verdict, *measures) in second.items():
        require(first[index][0] == second_verdict,
                f"{label}: accuracy verdicts differ for start {index}")
        check_agreement(first[index][1:], measures, METRIC_TOLERANCES, f"{label}, start {index}")
    return counts


def rounded(value):
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def choose(candidates, cap):
    return min((row for row in candidates if row[2] <= cap), key=lambda row: row[1:])


def dominates(left, right):
    return all(a < b for a, b in zip(left, right, strict=True))


def across_accuracies(left, right):
    return all(dominates(a, b) for a, b in zip(left, right, strict=True))


def merged(bounds):
    return tuple(map(max, zip(*bounds, strict=True)))


def trial_maxima(trials):
    return tuple(map(max, zip(*(row[1:] for row in trials.values()), strict=True)))


def check_nmpc(nmpc, mes, cap, starts):
    expected = {f"T{horizon}-{weight}-r{penalty}"
                for horizon, weight, penalty in product(("0.5", "2"), ("Q0", "Q1"),
                                                        ("0.1", "1", "10", "100"))}
    require(set(nmpc) == expected, "NMPC settings differ")
    first_accuracy = {}
    confirmed = {}
    for setting, records in nmpc.items():
        label = f"NMPC {setting}"
        observations = starts.pop(("NMPC", setting))
        counts = paired_counts(observations, label, (6, 18))
        require(len(records) == 2, f"{label}: integration accuracy inventory differs")
        bounds = []
        for accuracy, (row, trials, recovered) in enumerate(zip(records, observations, counts, strict=True)):
            runs = len(trials)
            full = recovered == START_COUNT
            verdict = None if recovered == runs < START_COUNT else full
            fields = {"runs", "recovered", "all_18_recovered"}
            require(type(row["runs"]) is int and type(row["recovered"]) is int
                    and (row["runs"], row["recovered"]) == (runs, recovered)
                    and row["all_18_recovered"] is verdict,
                    f"{label}: saved counts disagree with paired starts at accuracy {accuracy}")
            if full:
                fields.update(METRICS)
                point = tuple(row[field] for field in METRICS)
                check_bounds(*point, label)
                require(point == trial_maxima(trials), f"{label}: accuracy {accuracy} maxima differ from starts")
                bounds.append(point)
            require(set(row) == fields, f"{label}: unexpected accuracy record fields")
        if records[0]["all_18_recovered"]:
            first_accuracy[setting] = bounds[0]
        if records[1]["all_18_recovered"]:
            check_agreement(*bounds, METRIC_TOLERANCES, label)
            confirmed[setting] = bounds

    front = {name for name, bounds in first_accuracy.items()
             if not any(dominates(other, bounds) for other in first_accuracy.values())}
    require(len(first_accuracy) == 14 and len(front) == 9 and front == set(confirmed),
            "NMPC first-accuracy front or second-accuracy confirmation differs")
    require(all(any(across_accuracies(mes_bounds, bounds) for mes_bounds in mes.values())
                for bounds in confirmed.values()), "an NMPC front point is not dominated at both accuracies")
    print("NMPC sweep: 14/16 fully recover at first accuracy; all 9 front settings confirmed at both")
    setting, _, _ = choose(((name, *merged(bounds)) for name, bounds in confirmed.items()), cap)
    return setting, confirmed[setting]


def full_candidates(family, settings, starts):
    candidates = {}
    for setting, records in settings.items():
        observations = starts.pop((family, setting))
        label = f"{family} {setting}"
        counts = paired_counts(observations, label, (START_COUNT,))
        require(len(records) == 2, f"{label}: integration accuracy inventory differs")
        bounds = []
        for accuracy, (row, count) in enumerate(zip(records, counts, strict=True)):
            require(set(row) == {"recovered", *METRICS} and type(row["recovered"]) is int
                    and row["recovered"] == count, f"{label}: accuracy {accuracy} count differs from starts")
            entry, peak = (row[field] for field in METRICS)
            if count == START_COUNT:
                check_bounds(entry, peak, label)
                if family in ("LQI", "searched"):
                    require((entry, peak) == trial_maxima(observations[accuracy]),
                            f"{label}: accuracy {accuracy} maxima differ from starts")
            else:
                require(entry is None and (peak is None if family == "INDI" else valid_measure(peak)),
                        f"{label}: invalid maxima for a partially recovering setting")
                if family == "LQI":
                    require(peak == max(row[2] for row in observations[accuracy].values()),
                            f"{label}: accuracy {accuracy} peak differs from starts")
            bounds.append((entry, peak))
        check_agreement(*bounds, METRIC_TOLERANCES, label)
        if counts == [START_COUNT, START_COUNT]:
            candidates[setting] = bounds
    return candidates


def check_qr(indi, selected, setting):
    require(setting == selected == QR_SETTING, "selected INDI tuning differs")
    original, polished = ({}, {}), ({}, {})
    for row in read_rows("indi-qr-pairs.csv", QR_FIELDS):
        accuracy, index = int(row["accuracy"]), int(row["start_index"])
        label = f"INDI {setting}, accuracy {accuracy}, start {index}"
        require(accuracy in (0, 1) and index in STARTS and index not in original[accuracy],
                f"{label}: unexpected or duplicate QR pair")
        entry, qr_entry, peak, qr_peak = (Decimal(row[field]) for field in QR_FIELDS[2:])
        check_bounds(entry, peak, label)
        check_bounds(qr_entry, qr_peak, label)
        original[accuracy][index] = (True, entry, peak)
        polished[accuracy][index] = (True, qr_entry, qr_peak)
        require(abs(entry - qr_entry) * 1000 < Decimal("0.1")
                and abs(peak - qr_peak) < Decimal("1e-4"), f"{label}: allocator agreement differs")
    for accuracy, trials in enumerate(original):
        require(set(trials) == STARTS, f"INDI: missing QR pairs at accuracy {accuracy}")
        require(trial_maxima(trials) == indi[setting][accuracy],
                f"INDI: original QR comparison maxima differ from selected design at accuracy {accuracy}")
    bounds = tuple(trial_maxima(trials) for trials in polished)
    check_agreement(*bounds, METRIC_TOLERANCES, "INDI QR maxima")
    return bounds


def print_nominal(label, bounds, printed_time, printed_peak):
    expected = (Decimal(printed_time), Decimal(printed_peak))
    require(all((rounded(time), rounded(peak)) == expected for time, peak in bounds),
            f"{label}: nominal maxima differ")
    print(f"{label}: {printed_time} s, {printed_peak} rad/s^2")


def read_held_out_shell():
    record = load_json(RECORDS / "held-out-shell-starts.json")
    require((record["certificate_tuning_lambda_p_per_s"], record["witness_variant"], record["witness_level"])
            == (Decimal("1.5"), "primary", 10), "held-out witness selection differs")
    selected = load_json(ROOT / "native-certificate-review/expected/selected-results.json")["1.5"]["rows"]
    require(len(selected) == len(TRIMS) and {row["key"] for row in selected} == set(TRIMS)
            and all((row["variant"], row["level"], row["status"]) == ("primary", 10, "PASS")
                    for row in selected), "held-out certificate reference differs")
    witnesses = record["witnesses"]
    expected = {row["key"]: (row["obligations"]["metric_SPD"]["Y_sha256"], row["rho_exact_binary_hex"])
                for row in selected}
    require(len(witnesses) == len(expected)
            and {row["trim"]: (row["raw_Y_sha256"], row["rho_hex"]) for row in witnesses} == expected,
            "held-out witness hashes or radii differ")

    starts = record["starts"]
    expected_starts = {(trim, sample, f"{trim}-s{sample:02d}") for trim, sample in product(TRIMS, range(10))}
    require(len(starts) == len(expected_starts)
            and {(row["trim"], row["sample"], row["id"]) for row in starts} == expected_starts,
            "held-out shell start identities differ")
    for row in starts:
        for field, length in (("certificate_coordinates", 17), ("physical_state", 18)):
            vector = row[field]
            require(isinstance(vector, list) and len(vector) == length
                    and all(type(value) in (int, Decimal) for value in vector),
                    f"invalid held-out {field} for {row['id']}")
    return {row["id"] for row in starts}


def check_held_out(held_out):
    designs = {"LQR, r_w=1", "LQI, r_w=1", "NMPC", "INDI", "LQR, searched", "MES, searched",
               "MES, lambda_p=1.5", "MES, lambda_p=2", "MES, lambda_p=3", "MES, lambda_p=4"}
    require(set(held_out) == designs, "held-out design inventory differs")
    shell = read_held_out_shell()
    observations = ({}, {})
    terminal_limit = Decimal("0.020000000002")
    for row in read_rows("searched-mes-held-out.csv", HELD_OUT_FIELDS):
        accuracy, start = int(row["accuracy"]), row["start_id"]
        require(accuracy in (0, 1) and start in shell and start not in observations[accuracy],
                f"searched MES: invalid held-out key {start}, accuracy {accuracy}")
        position, velocity = (Decimal(row[field]) for field in HELD_OUT_FIELDS[-2:])
        require(valid_measure(position) and valid_measure(velocity),
                f"searched MES: invalid held-out norms for {start}")
        internal, recovered = flag(row["internal_recovery"]), flag(row["recovered"])
        require(internal and velocity <= terminal_limit and recovered == (position <= terminal_limit),
                f"searched MES: held-out verdict or position-only classification differs for {start}")
        observations[accuracy][start] = (recovered, position, velocity)
    first, second = observations
    misses = {start for start, (recovered, *_) in first.items() if not recovered}
    require(set(first) == shell and len(misses) == 50 and set(second) == misses
            and not any(row[0] for row in second.values()), "searched MES: held-out miss confirmations differ")
    print("Held out shell: 60 CSV start IDs, 17/18 vector lengths and six witness hashes and radii match")
    for start, (_, *norms) in second.items():
        check_agreement(first[start][1:], norms, TERMINAL_TOLERANCES, f"held-out {start}")
    for design, records in held_out.items():
        expected = {"0": {"recovered": 60, "runs": 60}}
        if design == "MES, searched":
            expected = {"0": {"recovered": sum(row[0] for row in first.values()), "runs": len(first)},
                        "1": {"recovered": sum(row[0] for row in second.values()), "runs": len(second)}}
        require(records == expected, f"{design}: held-out accuracy coverage or count differs")
        print(f"Held out - {design}: {records['0']['recovered']}/60 at first accuracy")
    print(f"Held out - searched MES: {len(second)} position-only misses confirmed at second accuracy")


def check_searched_tunings(designs):
    tuning = load_json(RECORDS / "searched-tunings.json")
    require(set(tuning) == {"entry_targets_s", "log_search_ranges", "selected", "normalization",
                            "lqi_base_weights", "mes_i_epsilon", "search_budget"}
            and tuning["entry_targets_s"] == [2, 3, 4, 5, 6, 8, 10, 12]
            and set(tuning["selected"]) == set(designs), "searched tuning inventory or entry targets differ")
    lqr_keys = {"q_r", "q_att", "q_omega", "q_f", "q_beta", "q_b", "r_u", "r_beta", "q_a"}
    mes_keys = {"lambda_p", "K_zeta", "D_zeta", "position_gain", "velocity_gain"}
    ranges = tuning["log_search_ranges"]
    require(set(ranges) == {"LQR", "MES"} and set(ranges["LQR"]) == lqr_keys
            and set(ranges["MES"]) == mes_keys, "searched tuning range inventory differs")
    require(ranges["LQR"] == {**dict.fromkeys(lqr_keys - {"r_u", "r_beta", "q_a"},
                                              [Decimal("0.01"), 100]),
                               "r_u": [Decimal("0.01"), 10000],
                               "r_beta": [Decimal("0.001"), 1000], "q_a": [Decimal("0.001"), 1000]}
            and ranges["MES"] == {name: [base / 4, base * 4] for name, base in zip(
                ("lambda_p", "K_zeta", "D_zeta", "position_gain", "velocity_gain"),
                map(Decimal, ("1.5", "9", "4.8", "0.25", "0.9")), strict=True)},
            "Appendix D search ranges differ")
    for design, parameters in tuning["selected"].items():
        family = design.split(",")[0]
        require(set(parameters) == set(ranges[family]), f"{design}: wrong tuning parameters")
        for name, (lower, upper) in ranges[family].items():
            value = parameters[name]
            require(all(valid_measure(number) for number in (lower, value, upper))
                    and 0 < lower <= value <= upper and lower < upper,
                    f"{design}: {name} is outside its log search range")
    fast = tuning["selected"]["LQR, searched"]
    low_peak = tuning["selected"]["LQR, low peak"]
    require({name for name in lqr_keys if fast[name] != low_peak[name]} == {"q_beta", "q_a"}
            and fast["q_beta"] < low_peak["q_beta"] and fast["q_a"] < low_peak["q_a"],
            "lower-peak LQR weight changes differ")
    printed = {
        "LQR, searched": dict(zip(
            ("q_r", "q_att", "q_omega", "q_f", "q_beta", "q_b", "r_u", "r_beta", "q_a"),
            ("0.0244", "3.89", "8.26", "0.926", "0.0242", "0.0415", "76.2", "0.001", "43.0"),
            strict=True)),
        "LQR, low peak": {"q_beta": "0.242", "q_a": "1000"},
        "MES, searched": {"lambda_p": "4.19", "K_zeta": "11.2", "D_zeta": "2.22",
                          "position_gain": "0.0862", "velocity_gain": "0.284"},
    }
    for design, parameters in printed.items():
        for name, display in parameters.items():
            target = Decimal(display)
            value = Decimal(tuning["selected"][design][name])
            require(value.quantize(target, rounding=ROUND_HALF_UP) == target,
                    f"Appendix D printed value differs: {design}, {name}")
    require(tuning["normalization"] == {
        "state": {"position_m": Decimal("0.02"), "velocity_m_s": Decimal("0.05"),
                  "attitude_deg": 1, "body_rate_deg_s": 2, "thrust_fraction_of_healthy": Decimal("0.02"),
                  "tilt_deg": Decimal("0.25"), "tilt_rate_deg_s": 2},
        "command": {"thrust_fraction_of_healthy": Decimal("0.15"), "tilt_deg": Decimal("0.25")},
    }, "Appendix D normalization scales differ")
    require(tuning["lqi_base_weights"] == {"q_r": Decimal("2.137"), "q_att": Decimal("1.696"),
                                          "q_I": Decimal("0.5274"), "r_u": Decimal("2.158")}
            and tuning["mes_i_epsilon"] == Decimal("0.05")
            and tuning["search_budget"] == {"sobol_points": 512, "pattern_search_proposals": 1024,
                                            "lqr_goal_s": 3, "mes_goal_s": 2},
            "Appendix D LQI, MES-I or search settings differ")
    print("Appendix D: normalization, LQI weights, MES-I epsilon and searched profiles agree")


def check_figure_6(data, starts):
    cases = load_json(ROOT / "data/runtime/cases.json")
    require(cases["36"]["case"] == "j1_o+0.5" and cases["36"]["scale_index"] == 10,
            "Figure 6 start must be jam 1, +0.5 deg, yaw-rate level 10")
    expected = {("MES", "4"): "2.62", ("LQR", "1"): "4.00"}
    fields = ("family", "setting", "start_index", "accuracy", "entry_s")
    for row in read_rows("figure-6-entries.csv", fields):
        family, setting = key = row["family"], row["setting"]
        require(key in expected and row["start_index"] == "36" and row["accuracy"] == "1",
                f"Figure 6: unexpected run {row}")
        entry = Decimal(row["entry_s"])
        printed = expected.pop(key)
        require(starts[key][1][36][0]
                and entry == data[family][setting][1]["max_entry_s"]
                and entry.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) == Decimal(printed),
                f"Figure 6: entry differs for {family}")
        print(f"Figure 6: {family}, start 36, second accuracy: {entry} s ({printed} s in print)")
    require(not expected, "Figure 6: incomplete entry record")


def check_fixed_trim_pairs(nmpc):
    fields = ("setting", "accuracy", "fixed_trim_entry_s", "nmpc_entry_s",
              "entry_relative_difference_pct", "fixed_trim_peak_rad_s2", "nmpc_peak_rad_s2",
              "peak_relative_difference_pct", "max_relative_difference_pct")
    eligible = {setting for setting, runs in nmpc.items() if runs[0]["all_18_recovered"] is True}
    require(len(eligible) == 14, "Appendix D: expected 14 eligible NMPC settings")
    maxima = [Decimal(0), Decimal(0)]
    for row in read_rows("nmpc-fixed-trim-pairs.csv", fields):
        setting = row["setting"]
        require(setting in eligible and row["accuracy"] == "0", f"Appendix D: unexpected pair {row}")
        eligible.remove(setting)
        archived = [Decimal(row[field]) for field in ("entry_relative_difference_pct",
                                                       "peak_relative_difference_pct")]
        with localcontext(Context(prec=28)):
            for i, (fixed_field, nmpc_field, metric) in enumerate(zip(
                    ("fixed_trim_entry_s", "fixed_trim_peak_rad_s2"),
                    ("nmpc_entry_s", "nmpc_peak_rad_s2"), METRICS, strict=True)):
                fixed, updated = Decimal(row[fixed_field]), Decimal(row[nmpc_field])
                require(fixed.is_finite() and fixed > 0 and updated == nmpc[setting][0][metric],
                        f"Appendix D: invalid {metric} pair for {setting}")
                difference = abs(fixed - updated) / min(fixed, updated) * 100
                require(difference == archived[i] and difference < Decimal("0.3"),
                        f"Appendix D: {setting} {metric} percentage differs or reaches 0.3%")
                maxima[i] = max(maxima[i], archived[i])
        require(max(archived) == Decimal(row["max_relative_difference_pct"]),
                f"Appendix D: maximum percentage differs for {setting}")
    require(not eligible, "Appendix D: incomplete fixed-trim pairs")
    print(f"Appendix D: 14 fixed-trim NMPC pairs, maximum differences {maxima[0]:.6f}% entry "
          f"and {maxima[1]:.6f}% peak demand")


def main():
    data = load_json(RECORDS / "nominal-sweeps.json")
    require(set(data) == {"MES", "LQR", "LQI", "NMPC", "INDI", "searched", "held_out"}, "nominal inventory differs")
    starts = read_nominal_starts()
    check_figure_6(data, starts)
    require(set(data["MES"]) == {"1.5", "2", "3", "4", "6"}
            and set(data["LQR"]) == {"0.1", "1", "10", "31.622776601683793", "100", "1000", "10000", "100000"}
            and set(data["LQI"]) == {"1", "10", "100", "1000", "10000"},
            "sweep inventory differs")
    mes = full_candidates("MES", data["MES"], starts)
    lqr = full_candidates("LQR", data["LQR"], starts)
    lqi = full_candidates("LQI", data["LQI"], starts)
    require(set(mes) == set(data["MES"])
            and set(lqr) == {"0.1", "1", "10", "31.622776601683793", "100"}
            and set(lqi) == {"1", "10"}, "fully recovering MES, LQR or LQI settings differ")
    cap = (Decimal("1.10") * merged(mes["4"])[1]).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    require(cap == Decimal("4.7"), f"wrong common demand cap: {cap}")
    print(f"Section 5.1 common demand cap: {cap} rad/s^2")
    selected_nmpc, nmpc_bounds = check_nmpc(data["NMPC"], mes, cap, starts)
    check_fixed_trim_pairs(data["NMPC"])
    selected_lqr, _, _ = choose(((name, *merged(bounds)) for name, bounds in lqr.items()), cap)
    selected_lqi, _, _ = choose(((name, *merged(bounds)) for name, bounds in lqi.items()), cap)
    selected_mes, _, _ = choose(((name, *merged(bounds)) for name, bounds in mes.items()), cap)

    indi = data["INDI"]
    require(set(indi) == {"grid", "midpoints", "unconditional_qr_setting"}
            and set(indi["grid"]) == {"/".join(p) for p in product(("0.75", "1.5", "3"), ("25", "50"),
                                                                   ("0.001", "0.1"))}
            and set(indi["midpoints"]) == {"1.5/37.5/0.001", "2.25/50/0.001", "1.5/50/0.01"},
            "INDI grid or midpoint inventory differs")
    grid = full_candidates("INDI", indi["grid"], starts)
    midpoints = full_candidates("INDI midpoint", indi["midpoints"], starts)
    require(set(grid) == {"1.5/25/0.001", QR_SETTING} and set(midpoints) == set(indi["midpoints"]),
            "fully recovering INDI settings differ")
    selected_indi, _, _ = choose(((name, *merged(bounds)) for name, bounds in grid.items()), cap)
    qr = check_qr(grid, selected_indi, indi["unconditional_qr_setting"])
    require((selected_lqr, selected_lqi, selected_nmpc, selected_mes) == ("1", "1", "T0.5-Q0-r1", "4")
            and merged(qr)[1] <= cap, "common-cap selection differs")

    print_nominal("LQR, r_w=1", lqr[selected_lqr], "4.00", "4.24")
    print_nominal("LQI, r_w=1", lqi[selected_lqi], "5.88", "4.70")
    print_nominal("NMPC", nmpc_bounds, "4.03", "3.87")
    print_nominal("INDI", qr, "2.98", "3.81")
    print_nominal("MES, lambda_p=4", mes[selected_mes], "2.62", "4.28")
    for tuning, time, peak in (("1.5", "5.03", "0.30"), ("2", "3.81", "0.64"), ("3", "2.79", "1.92")):
        point = merged(mes[tuning])
        require(point[1] <= cap, f"MES lambda_p={tuning} exceeds the cap")
        print_nominal(f"MES, lambda_p={tuning}", mes[tuning], time, peak)

    searched = full_candidates("searched", data["searched"], starts)
    require(not starts and set(searched) == set(data["searched"]) == {"LQR, searched", "LQR, low peak", "MES, searched"},
            "searched design or per-start inventory differs")
    check_searched_tunings(searched)
    for design, time, peak in (("LQR, searched", "2.32", "1.77"), ("LQR, low peak", "3.51", "0.53"),
                               ("MES, searched", "2.14", "4.87")):
        label = "Low-demand LQR (Section 5.2)" if design == "LQR, low peak" else design
        print_nominal(label, searched[design], time, peak)

    for name, bounds in lqr.items():
        each_accuracy = [dominates(a, b) for a, b in zip(mes["2"], bounds, strict=True)]
        require(each_accuracy == [name != "0.1"] * 2, f"MES lambda_p=2 dominance differs for LQR r_w={name}")
    require(across_accuracies(mes["3"], lqr["0.1"])
            and all(across_accuracies(mes["2"], bounds) for bounds in lqi.values())
            and all(across_accuracies(mes["3"], bounds) for bounds in
                    (lqr[selected_lqr], lqi[selected_lqi], nmpc_bounds, qr))
            and all(across_accuracies(mes["3"], point) for point in (grid | midpoints).values())
            and all(across_accuracies(searched["LQR, searched"], mes[tuning]) for tuning in ("3", "4"))
            and across_accuracies(searched["LQR, low peak"], mes["2"]), "Section 5.2 dominance differs")
    for name, bounds in midpoints.items():
        time, peak = merged(bounds)
        print(f"INDI midpoint ({name.replace('/', ', ')}): {time:.6f} s, {peak:.6f} rad/s^2")
    print_nominal("Raw LQR, r_w=31.6 (Section 5.3)", lqr["31.622776601683793"], "8.24", "1.93")
    check_held_out(data["held_out"])
    print("TABLE 3 NOMINAL: PASS")


if __name__ == "__main__":
    main()
