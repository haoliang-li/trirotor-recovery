"""Recompute Table 2 physical extents from witnesses and replayed thrust bounds."""

import argparse
from decimal import ROUND_CEILING
import hashlib
from pathlib import Path
import sys

from check_printed_bounds import CERTIFICATES, EXTENTS, check_rounding
from record_io import load_json, require

sys.path.insert(0, str(CERTIFICATES / "native"))
import numpy as np
from interval_core import box, hi, iv, ldlt, lo, matrix, scalar, support
import model


def symmetric_interval(radius):
    upper = hi(radius)
    return iv.mpf([-upper, upper])


def physical_extents(trim, covariance, rho, thrust_intervals):
    n = covariance.rows
    angles = iv.zeros(3, n)
    rates = iv.zeros(3, n)
    angles[:, :3] = trim["V"]
    rates[:, 4:7] = trim["V"]
    angle_radii = [rho * support(angles[i:i+1, :], covariance) for i in range(3)]
    rate_radii = [rho * support(rates[i:i+1, :], covariance) for i in range(3)]
    roll, pitch, _ = (symmetric_interval(radius) for radius in angle_radii)
    pitch += trim["th"]
    roll_cos, roll_sin, pitch_cos = iv.cos(roll), iv.sin(roll), iv.cos(pitch)
    euler_to_body = matrix([[1, 0, -iv.sin(pitch)],
                            [0, roll_cos, roll_sin * pitch_cos],
                            [0, -roll_sin, roll_cos * pitch_cos]])
    omega = euler_to_body * model.vec([symmetric_interval(radius) for radius in rate_radii])

    position = [rho * iv.sqrt(covariance[i, i]) for i in range(11, 14)]
    velocity = [rho * iv.sqrt(covariance[i, i]) for i in range(14, 17)]
    # The outer tilt and the tracking rotation contribute by the triangle inequality on SO(3).
    outer = [scalar(".25") * r + scalar(".9") * v for r, v in zip(position, velocity, strict=True)]
    vertical = model.G0 - outer[2]
    require(lo(vertical) > 0, "physical rotation leaves the positive outer chart")
    rotation = sum(angle_radii, scalar(0)) + iv.atan2(iv.sqrt(outer[0]**2 + outer[1]**2), vertical)

    # Undo the rotor-spin correction to get the physical body rate.
    beta = trim["beta"] + symmetric_interval(rho * iv.sqrt(covariance[3, 3]))
    spin_change = model.vec([0, 0, 0])
    for i, (lower, upper) in enumerate(thrust_intervals):
        require(0 < lower <= upper, "invalid replayed thrust interval")
        thrust = iv.mpf([scalar(lower), scalar(upper)])
        if i < 2:
            angle = beta if i == trim["free"] else trim["angles"][i]
            axis = model.baxis(angle)
        else:
            axis = model.vec([0, 0, -1])
        speed = model.OH[i] * iv.sqrt(thrust / trim["fh"][i])
        spin_change -= model.SPIN[i] * (model.JR[i] * speed - model.JR[i] * trim["om"][i]) * axis
    omega -= iv.inverse(model.J) * spin_change
    body_rate = max((abs(component) for component in omega), key=hi)
    return rotation / model.D2R, body_rate / model.D2R, max(position, key=hi)


def check_extents(result_path):
    replay = load_json(result_path, parse_float=float)
    expected = load_json(CERTIFICATES / "expected/selected-results.json")["1.5"]["rows"]
    rows = replay["rows"]
    require(replay["all_PASS"] is True and replay["lambda_p"] == 1.5
            and len(rows) == len(expected) == len(EXTENTS), "expected six passing lambda_p=1.5 witnesses")
    with np.load(CERTIFICATES / "native/inputs/native/certificates.npz", allow_pickle=False) as matrices:
        require(set(matrices.files) == set(EXTENTS), "unexpected witness matrices")
        for row, reference in zip(rows, expected, strict=True):
            key = row["key"]
            obligations = row["obligations"]
            matrix_hash = hashlib.sha256(matrices[key].astype("<f8", copy=False).tobytes(order="C")).hexdigest()
            require(row["status"] == "PASS" and key == reference["key"] and row["variant"] == "primary"
                    and row["level"] == 10 and row["rho_exact_binary_hex"] == reference["rho_exact_binary_hex"]
                    and matrix_hash == obligations["metric_SPD"]["Y_sha256"]
                    == reference["obligations"]["metric_SPD"]["Y_sha256"], f"{key}: witness identity differs")
            inverse_witness = iv.inverse(matrix(matrices[key].tolist()))
            metric = (inverse_witness + inverse_witness.T) / 2
            require(ldlt(metric)[0], f"{key}: witness metric is not proved positive definite")
            rho = scalar(float.fromhex(row["rho_exact_binary_hex"]))
            budgets = obligations["whole_set_budgets"]
            require(budgets["status"] == "PASS", f"{key}: thrust enclosure did not pass")
            thrust = [budgets["bounds"][f"f{i}"]["range"] for i in (1, 2, 3)]
            trim = model.model(int(key[1]), float(key.split("_o")[1]))
            bounds = physical_extents(trim, iv.inverse(metric), rho, thrust)
            printed = EXTENTS[key]
            for label, bound, display in zip(("rotation", "body rate", "position"), bounds, printed, strict=True):
                check_rounding(box(bound)[1], display, ROUND_CEILING, f"{key} {label}")
            print(f"{key}: geodesic rotation {printed[0]} deg, body rate {printed[1]} deg/s, position {printed[2]} m")
    print("TABLE 2 EXTENT REPLAY: PASS (6 witnesses, 18 whole-set bounds)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_results", type=Path, help="lambda-1.5/results.json from the interval replay")
    args = parser.parse_args()
    try:
        check_extents(args.replay_results)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        raise SystemExit(f"TABLE 2 EXTENT REPLAY: FAIL: {error}") from error


if __name__ == "__main__":
    main()
