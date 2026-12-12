"""Check the saved implementation results for Remark 1 and Section 5.4."""

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from itertools import product
from pathlib import Path

from record_io import load_json, require

ROOT = Path(__file__).resolve().parents[1]
TRIMS = {f"j{jam}_o{offset}" for jam, offset in product((1, 2), ("-0.5", "+0.0", "+0.5"))}
TUNINGS = (Decimal("1.5"), 2)


def finite_real(value):
    return type(value) in (int, Decimal) and Decimal(value).is_finite()


def check_servo_lags(data):
    matched = data["matched_held_maps"]
    radii = matched["radii_by_lambda_p_s_inv"]
    require(set(matched) == {"design", "hold_ms", "states", "feedback", "plant_lag_ms", "internal_lag_ms",
                             "gain_definition", "motor_lag_ms", "rotor_inertia_kg_m2", "radii_by_lambda_p_s_inv"}
            and matched["design"] == "MES" and matched["hold_ms"] == 4
            and matched["plant_lag_ms"] == matched["internal_lag_ms"] == 100
            and matched["states"] == 19 and matched["feedback"] == "internal tilt and rate"
            and matched["gain_definition"] == "rounded analytic MES gains"
            and matched["motor_lag_ms"] == 100
            and matched["rotor_inertia_kg_m2"] == list(map(Decimal, ("0.00345", "0.00345", "0.00167")))
            and set(radii) == {"1.5", "2"}
            and all(set(rows) == TRIMS for rows in radii.values()), "matched held-map metadata differs")
    ceiling = Decimal("0.99820")
    all_radii = [rho for rows in radii.values() for rho in rows.values()]
    servo_floor = (-Decimal(matched["hold_ms"]) / matched["plant_lag_ms"]).exp()
    require(all(finite_real(rho) and servo_floor <= rho <= ceiling for rho in all_radii),
            "matched held-map radius outside the servo-error floor or Schur ceiling")
    require(max(all_radii).quantize(ceiling, rounding=ROUND_CEILING) == ceiling,
            "matched held-map maximum rounds differently")
    print(f"Remark 1: 12 matched MES held-map spectral radii <= {ceiling}")

    short = data["shorter_lags"]
    require(short["design"] == "MES" and short["lambda_p_s_inv"] == TUNINGS[0]
            and short["internal_lag_ms"] == 100 and short["accuracy_indices"] == [0, 1]
            and short["by_plant_lag"] == [
                {"plant_lag_ms": lag, "starts": 78, "recovered": 78, "unknown": 0, "tilt_stops": 0}
                for lag in (15, 40, 50)], "short plant lag results differ")
    print("MES lambda_p=1.5, internal 100 ms model: 78/78 recovered at each of 15, 40 and 50 ms")

    measured = data["measured_servo"]
    rows = measured["spectral_radii"]
    require(set(measured) == {"design", "lambda_p_s_inv", "plant_lag_ms", "feedback", "starts",
                              "recovered", "unknown", "hold_ms", "accuracy_indices", "spectral_radii",
                              "states", "gain_definition", "motor_lag_ms", "rotor_inertia_kg_m2"}
            and measured["design"] == "MES" and measured["lambda_p_s_inv"] == TUNINGS[0]
            and measured["feedback"] == "measured tilt and rate" and measured["plant_lag_ms"] == 50
            and measured["hold_ms"] == 4 and measured["accuracy_indices"] == [0, 1]
            and measured["states"] == 17 and measured["gain_definition"] == matched["gain_definition"]
            and measured["motor_lag_ms"] == matched["motor_lag_ms"]
            and measured["rotor_inertia_kg_m2"] == matched["rotor_inertia_kg_m2"]
            and (measured["starts"], measured["recovered"], measured["unknown"]) == (78, 0, 0)
            and len(rows) == len(TRIMS) and {row["trim"] for row in rows} == TRIMS,
            "measured servo results differ")
    require(all(set(row) == {"trim", "spectral_radius"} and finite_real(row["spectral_radius"])
                and row["spectral_radius"] > 1 for row in rows),
            "measured held-map record contains a nonfinite or non-unstable radius")
    minimum = min(row["spectral_radius"] for row in rows)
    require(minimum.quantize(Decimal("0.001"), rounding=ROUND_FLOOR) == Decimal("1.029"),
            "measured servo minimum spectral radius differs")
    print("MES lambda_p=1.5, measured tilt and rate at 50 ms: 0/78 recovered, 6 radii >= 1.029")

    long = data["longer_lags"]
    require(long["design"] == "MES" and long["internal_lag_ms"] == 100 and len(long["runs"]) == 6
            and {(r["lambda_p_s_inv"], r["plant_lag_ms"]) for r in long["runs"]}
            == set(product(TUNINGS, (125, 150, 200)))
            and all((r["starts"], r["recovered"]) == (18, 18) for r in long["runs"]),
            "long plant lag results differ")
    print("Both certified MES tunings: 18/18 at each of 125, 150 and 200 ms")


def check_offsets_and_delay(data):
    offsets = data["initial_offsets"]
    require(offsets["design"] == "MES" and offsets["internal_lag_ms"] == 100
            and offsets["offset_sign"] == "internal minus plant" and len(offsets["runs"]) == 8
            and {(r["lambda_p_s_inv"], r["delta_beta_deg"], r["delta_b_deg_s"]) for r in offsets["runs"]}
            == set(product(TUNINGS, (Decimal("-0.5"), Decimal("0.5")), (-5, 5)))
            and all(r["plant_lag_ms"] == 100 and (r["starts"], r["recovered"]) == (18, 18)
                    for r in offsets["runs"]), "initial offset results differ")
    print("Both certified MES tunings: 18/18 for all four initial servo offsets")

    delay = data["detection_delay"]
    runs = {(row["design"], row["delay_ms"]): row for row in delay["runs"]}
    lq_designs = ("LQR, r_w=1", "LQI, r_w=1")
    require(delay["pre_switch_command"] == "healthy hover" and len(delay["runs"]) == 10
            and set(runs) == set(product(("MES, lambda_p=1.5", *lq_designs), (50, 100, 200)))
            | {("MES, lambda_p=2", 200)}, "detection delay inventory differs")
    for (design, duration), row in runs.items():
        require(set(row) == {"design", "delay_ms", "starts", "recovered", "max_entry_s", "peak_raw_rad_s2"}
                and (row["starts"], row["recovered"]) == (18, 18)
                and all(finite_real(row[field]) for field in ("max_entry_s", "peak_raw_rad_s2"))
                and 0 < row["max_entry_s"] <= 12 and row["peak_raw_rad_s2"] > 0,
                f"invalid detection delay record: {design}, {duration} ms")
        print(f"{design}, {duration} ms detection delay: 18/18, "
              f"{row['max_entry_s']:.3f} s, {row['peak_raw_rad_s2']:.3f} rad/s^2")
    mes = runs["MES, lambda_p=2", 200]
    for design in lq_designs:
        lq = runs[design, 200]
        require(mes["max_entry_s"] < lq["max_entry_s"]
                and 6 * mes["peak_raw_rad_s2"] < lq["peak_raw_rad_s2"],
                f"200 ms delay comparison differs: {design}")


def check_angle_sensitivity(angle):
    positions = angle["positions_by_trim_m"]
    headings = angle["headings_by_trim_deg"]
    width = angle["difference_half_width_deg"]
    require(angle["design"] == "MES" and angle["lambda_p_s_inv"] == 4
            and angle["position_frame"] == "north-east-down"
            and angle["position_component_order"] == ["north", "east", "down"]
            and width == Decimal("0.05") and set(positions) == set(headings) == TRIMS,
            "angle sensitivity metadata differs")
    position_slopes = []
    heading_slopes = []
    for trim, vectors in positions.items():
        require(set(vectors) == {"negative_offset", "positive_offset"}
                and all(len(vector) == 3 and all(finite_real(value) for value in vector)
                        for vector in vectors.values()), f"{trim}: invalid position vectors")
        heading_pair = headings[trim]
        require(set(heading_pair) == set(vectors)
                and all(finite_real(value) and -180 <= value <= 180 for value in heading_pair.values()),
                f"{trim}: invalid headings")
        distance_squared = sum((p - n)**2 for p, n in
                               zip(vectors["positive_offset"], vectors["negative_offset"], strict=True))
        position_slopes.append(distance_squared.sqrt() / (2 * width))
        delta = abs(heading_pair["positive_offset"] - heading_pair["negative_offset"])
        heading_slopes.append(min(delta, 360 - delta) / (2 * width))
    position = max(position_slopes).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    heading = max(heading_slopes).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    require((heading, position) == (Decimal("1.77"), Decimal("0.610")), "jam-angle slopes differ")
    print(f"MES lambda_p=4: heading slope {heading} deg/deg, position slope {position} m/deg")


def check_integral_action(integral):
    slopes = integral["heading_slope_deg_per_deg"]
    require(set(slopes) == {"LQI, r_w=1", "MES-I, lambda_p=4"}
            and all(finite_real(slope) and 0 <= slope <= Decimal("1e-12") for slope in slopes.values()),
            "Section 5.4 integral-action heading slopes differ")
    mes = load_json(ROOT / "data/records/nominal-sweeps.json")["MES"]["4"]
    for original, augmented in zip(mes, integral["mes_i_nominal"], strict=True):
        time, peak = augmented["max_entry_s"], augmented["peak_raw_rad_s2"]
        require(augmented["recovered"] == 18 and finite_real(time) and finite_real(peak)
                and abs(time - original["max_entry_s"]) < Decimal("0.01")
                and peak.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                == original["peak_raw_rad_s2"].quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
                "Section 5.4 MES-I nominal comparison differs")
    print("Section 5.4: LQI and MES-I heading slopes are numerically zero; MES-I peak rounds to the MES peak")


def check_wider_trims(wider):
    bins = {(row["lambda_p"], row["jam"], row["offset_deg"]): row for row in wider["by_tuning_and_trim"]}
    require(wider["yaw_rate_levels"] == [0, 5, 10]
            and wider["integration_accuracy_indices"] == [0, 1]
            and len(wider["by_tuning_and_trim"]) == len(bins) == 16
            and set(bins) == set(product(TUNINGS, (1, 2), (Decimal("-1.5"), -1, 1, Decimal("1.5"))))
            and all((r["starts"], r["recovered"], r["failed"], r["unknown"]) == (3, 3, 0, 0)
                    for r in bins.values())
            and (wider["starts"], wider["recovered"], wider["failed"], wider["unknown"]) == (48, 48, 0, 0)
            and finite_real(wider["maximum_entry_s"])
            and wider["maximum_entry_s"].quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) == Decimal("5.55"),
            "Section 4.6 wider-trim nominal results differ")
    print("Section 4.6: both certified tunings recover all wider-trim starts, maximum entry 5.55 s")


def main():
    data = load_json(ROOT / "data/records/implementation-conditions.json")
    require(set(data) == {"matched_held_maps", "shorter_lags", "measured_servo", "longer_lags",
                         "initial_offsets", "detection_delay", "angle_sensitivity", "integral_action",
                         "wider_trims"},
            "implementation record inventory differs")
    check_servo_lags(data)
    check_offsets_and_delay(data)
    check_angle_sensitivity(data["angle_sensitivity"])
    check_integral_action(data["integral_action"])
    check_wider_trims(data["wider_trims"])
    print("IMPLEMENTATION CONDITIONS: PASS")


if __name__ == "__main__":
    main()
