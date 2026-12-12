#!/usr/bin/env python3
"""Check the native recovery witnesses of Theorem 3(a)-(b)."""
import argparse
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import hashlib
import importlib
import json
from math import isfinite
import os
import platform
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
TUNINGS = ("1.5", "2")
TRIMS = tuple(f"j{jam}_o{offset:+.1f}" for jam in (1, 2) for offset in (-0.5, 0.0, 0.5))
LEVELS = list(range(11))
OBLIGATIONS = {"metric_SPD", "full_initial_membership", "chart_domains",
               "decay_remainder", "whole_set_budgets"}
DECAY_FLOORS = {"1.5": "0.369", "2": "0.610"}
SERVO_LIMITS = {"servo_rate_bound_rad_s": "0.350", "servo_accel_bound_rad_s2": "1.50"}


class CertificateError(Exception):
    pass


def check_runtime(expected):
    """Verify numerical dependencies and report the interpreter that ran the checks."""
    for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                     "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    actual = {'implementation': sys.implementation.name,
              'python': platform.python_version()}
    for name in ('numpy', 'mpmath'):
        try:
            actual[name] = importlib.import_module(name).__version__
        except ImportError as exc:
            actual[name] = f'unavailable: {exc}'
    if (set(actual) != set(expected) or
            any(actual[name] != expected[name] for name in actual if name != "python") or
            actual["python"].split(".")[:2] != expected["python"].split(".")[:2]):
        raise CertificateError(f'certificate runtime mismatch: expected {expected}; got {actual}')
    if actual["python"] != expected["python"]:
        print(f"WARNING: reference CPython is {expected['python']}, running {actual['python']}",
              file=sys.stderr, flush=True)
    return {**actual, "interpreter": sys.executable, "python_build": sys.version}



def verify_hashes(inputs):
    entries = {}
    for line in (inputs / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = inputs / name
        if (not re.fullmatch(r"[0-9a-f]{64}", digest) or name in entries or
                path.is_symlink() or not path.resolve().is_relative_to(inputs)):
            raise CertificateError(f"invalid checksum entry: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise CertificateError(f"input SHA-256 mismatch: {name}")
        entries[name] = digest
    actual = {
        path.relative_to(inputs).as_posix() for path in inputs.rglob("*")
        if path.is_file() and path.name != ".DS_Store"
        and "__pycache__" not in path.relative_to(inputs).parts
    }
    if actual != set(entries) | {"SHA256SUMS"}:
        raise CertificateError("checksum inventory must cover exactly the stored files")


def replay_native(inputs, output, tuning):
    checker = inputs / 'native/check_interval.py'
    command = [sys.executable, '-B', str(checker), '--tuning', tuning,
               '--output-dir', str(output)]
    rc = subprocess.run(command, check=False).returncode
    if rc:
        raise CertificateError(f'lambda_p={tuning} native replay exited {rc}; see STOP output and {output}')
    result = json.loads((output / 'results.json').read_text(encoding="utf-8"))
    if result['lambda_p'] != float(tuning) or not result['all_PASS']:
        raise CertificateError(f'lambda_p={tuning} native result has the wrong tuning or verdict')
    return result



def witness_table(groups):
    rows = ["lambda_p_s_inv\ttrim\tassigned_starts\talpha_L_lower_s_inv"
            "\tr_N_kappa_2_upper_s_inv\tr_N_squared_kappa_3_upper_s_inv\tc_4_upper_s_inv\talpha_N_lower_s_inv"]
    step = Decimal("0.000001")
    for tuning in TUNINGS:
        for witness in groups[tuning]:
            decay = witness["obligations"]["decay_remainder"]
            members = witness["obligations"]["full_initial_membership"]["states"]
            alpha_l = Decimal.from_float(decay["alpha_L_lower"][0]).quantize(step, rounding=ROUND_FLOOR)
            upper = [Decimal.from_float(decay[key][-1]).quantize(step, rounding=ROUND_CEILING)
                     for key in ("rho_tau2_upper", "rho2_tau3_upper", "c4_upper")]
            # Keep the table's displayed arithmetic valid after rounding.
            alpha_n = min(Decimal.from_float(decay["margin"][0]).quantize(step, rounding=ROUND_FLOOR),
                          2 * alpha_l - sum(upper))
            rows.append("\t".join(map(str, (tuning, witness["key"], len(members), alpha_l,
                                           *upper, alpha_n))))
    return "\n".join(rows) + "\n"


def verify_rows(tuning, actual, expected, limits):
    if tuning == "1.5" and any(limits.get(field) != value for field, value in SERVO_LIMITS.items()):
        raise CertificateError("servo limits differ from Theorem 3(a)")
    if [row["key"] for row in actual] != list(TRIMS) or len(expected) != 6:
        raise CertificateError(f"lambda_p={tuning} must have exactly six ordered trim witnesses")
    for row, selected in zip(actual, expected, strict=True):
        ob = row["obligations"]
        states = ob["full_initial_membership"]["states"]
        if (row["status"] != "PASS" or set(ob) != OBLIGATIONS or
                any(detail["status"] != "PASS" for detail in ob.values()) or
                [state["level"] for state in states] != LEVELS or
                any(state["rho_squared_minus_V"][0] < 0 for state in states)):
            raise CertificateError(f"lambda_p={tuning} {row['key']} incomplete obligations or starts")
        if (row["key"] != selected["key"] or row["variant"] != selected["variant"] or
                row["variant"] != "primary" or row["level"] != 10 or selected["level"] != 10 or
                row["rho_exact_binary_hex"] != selected["rho_exact_binary_hex"] or
                ob["metric_SPD"]["Y_sha256"] != selected["obligations"]["metric_SPD"]["Y_sha256"]):
            raise CertificateError(f"lambda_p={tuning} {row['key']} witness identity mismatch")
        margin = ob["decay_remainder"]["margin"][0]
        if not isfinite(margin) or Decimal.from_float(margin) < Decimal(limits["decay_floor_s_inv"]):
            raise CertificateError(f"lambda_p={tuning} {row['key']} does not meet the paper's decay floor")
        bounds = ob["whole_set_budgets"]["bounds"]
        beta = bounds["beta"]
        reference_beta = selected["obligations"]["whole_set_budgets"]["bounds"]["beta"]
        if (set(beta) != {"range", "lower_slack", "upper_slack"} or
                not all(valid_interval(pair) for pair in beta.values()) or beta != reference_beta):
            raise CertificateError(f"lambda_p={tuning} {row['key']} beta endpoints differ from replay")
        if tuning == "1.5":
            for name, field in (("b", "servo_rate_bound_rad_s"), ("bdot", "servo_accel_bound_rad_s2")):
                pair = bounds[name]["range"]
                if not valid_interval(pair) or any(
                        abs(Decimal.from_float(value)) > Decimal(SERVO_LIMITS[field]) for value in pair):
                    raise CertificateError(f"lambda_p={tuning} {row['key']} exceeds or has an invalid {field}")
    print(f"LAMBDA_P={tuning}: PASS (6 witnesses, 66 starts at levels 0-10, 30 obligations)",
          flush=True)


def valid_interval(pair):
    return (len(pair) == 2 and all(type(value) is float and isfinite(value) for value in pair)
            and pair[0] <= pair[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if sys.flags.optimize:
        parser.error("interval replay requires Python without optimization")
    output = args.output_dir.resolve()
    if output.is_relative_to(ROOT) or output.exists():
        parser.error("use a new output directory outside the certificate directory")
    start = time.monotonic()
    try:
        verify_hashes(ROOT)
        manifest = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
        if (manifest["trims"] != list(TRIMS) or manifest["levels"] != LEVELS or
                set(manifest["obligations"]) != OBLIGATIONS or
                any(manifest["expected"]["1.5"].get(field) != value for field, value in SERVO_LIMITS.items()) or
                any(manifest["expected"][t]["sets"] != 6 or
                    manifest["expected"][t]["starts"] != 66 or
                    manifest["expected"][t]["decay_floor_s_inv"] != DECAY_FLOORS[t]
                    for t in TUNINGS)):
            raise CertificateError("certificate manifest differs from the claimed inventory")
        runtime = check_runtime(manifest["runtime"])
        expected = json.loads((ROOT / "expected/selected-results.json").read_text(encoding="utf-8"))
        output.mkdir(parents=True)
        groups = {}
        for tuning in TUNINGS:
            result = replay_native(ROOT, output / ("lambda-" + tuning), tuning)
            groups[tuning] = result["rows"]
            verify_rows(tuning, result["rows"], expected[tuning]["rows"], manifest["expected"][tuning])
        table = witness_table(groups)
        if table.encode() != (ROOT / "expected/witness-table.tsv").read_bytes():
            raise CertificateError("replayed witness table differs from the stored table")
        (output / "witness-table.tsv").write_bytes(table.encode())
        summary = {"status": "PASS", "witnesses": 12, "starts_per_tuning": 66,
                   "native_obligations": 60, "runtime": runtime,
                   "platform": platform.platform(), "wall_s": time.monotonic() - start}
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
        print("CERTIFICATES: PASS (12 witnesses, 66 starts at levels 0-10 per tuning, 60 obligations)")
        return 0
    except (CertificateError, OSError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        print(f"CERTIFICATES: FAIL: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
