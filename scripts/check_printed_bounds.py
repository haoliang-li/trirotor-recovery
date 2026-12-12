"""Check directed rounding of the saved bounds in Proposition 3 and Table 2."""

import csv
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from runpy import run_path

from record_io import load_json, require

ROOT = Path(__file__).resolve().parents[1]
CERTIFICATES = ROOT / "native-certificate-review"
EXTENT_COLUMNS = ("rotation_from_trim_deg_upper", "body_rate_inf_norm_deg_s_upper",
                  "position_inf_norm_m_upper")
DECAY_COLUMNS = ("alpha_L_lower_s_inv", "r_N_kappa_2_upper_s_inv",
                 "r_N_squared_kappa_3_upper_s_inv", "c_4_upper_s_inv", "alpha_N_lower_s_inv")
TRIM_LIMITS = (
    ("f1", "N", "90.8", "91.0"), ("f2", "N", "90.4", "90.6"), ("f3", "N", "63.9", "64.0"),
    ("sum_f", "N", "245.3", "245.4"), ("beta_j1", "deg", "0.03", "3.06"),
    ("beta_j2", "deg", "-3.04", "-0.04"), ("pitch", "deg", "-1.12", "1.12"),
)
EXTENTS = {
    "j1_o-0.5": ("14.7", "8.49", "0.857"),
    "j1_o+0.0": ("20.6", "10.0", "1.30"),
    "j1_o+0.5": ("18.1", "10.6", "0.915"),
    "j2_o-0.5": ("19.6", "8.97", "1.05"),
    "j2_o+0.0": ("21.3", "9.21", "1.37"),
    "j2_o+0.5": ("16.4", "9.51", "0.997"),
}
DECAY = {
    "1.5": ("0.681", "0.626", "0.369", "0.404", "0.590", "0.682"),
    "2": ("0.757", "0.693", "0.625", "0.610", "0.653", "0.766"),
}


def check_rounding(raw, printed, direction, label):
    value = Decimal(raw)
    require(value.is_finite(), f"{label}: non-finite bound")
    rounded = value.quantize(Decimal(printed), rounding=direction)
    if str(rounded) != printed:
        raise ValueError(f"{label}: {rounded} differs from {printed}")


def check_extents():
    extent_file = ROOT / "records/table-2-extents.csv"
    with extent_file.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["lambda_p_s_inv", "trim", *EXTENT_COLUMNS]:
            raise ValueError("Table 2 extent columns differ")
        rows = list(reader)
        extents = {row["trim"]: tuple(row[column] for column in EXTENT_COLUMNS) for row in rows}
        if (len(rows) != len(EXTENTS) or set(extents) != set(EXTENTS)
                or any(row["lambda_p_s_inv"] != "1.5" or None in row for row in rows)):
            raise ValueError("Table 2 extent case inventory differs")
    for trim, bounds in EXTENTS.items():
        for raw, printed in zip(extents[trim], bounds, strict=True):
            require(Decimal(raw).is_finite() and Decimal(raw) > 0, f"{trim}: invalid physical extent")
            check_rounding(raw, printed, ROUND_CEILING, trim)
        print(f"Table 2 whole-set extents, lambda_p=1.5 s^-1, {trim}: "
              f"rotation {bounds[0]} deg, body rate {bounds[1]} deg/s, position {bounds[2]} m")


def check_decay():
    witness_table_file = CERTIFICATES / "expected/witness-table.tsv"
    with witness_table_file.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        require(reader.fieldnames == ["lambda_p_s_inv", "trim", "assigned_starts", *DECAY_COLUMNS],
                "witness-table columns differ")
        rows = list(reader)
    decay = {}
    for row in rows:
        key = row["lambda_p_s_inv"], row["trim"]
        require(None not in row and key not in decay and row["assigned_starts"] == "11",
                f"{key}: invalid witness row or start count")
        alpha_l, k2, k3, c4, alpha_n = terms = tuple(Decimal(row[field]) for field in DECAY_COLUMNS)
        require(all(value.is_finite() and value >= 0 for value in terms) and 0 < alpha_n <= 2 * alpha_l - k2 - k3 - c4,
                f"{key}: invalid witness decay arithmetic")
        decay[key] = terms
    require(set(decay) == {(tuning, trim) for tuning in DECAY for trim in EXTENTS},
            "Table 2 decay case inventory differs")
    worked = decay["1.5", "j1_o-0.5"]
    rounded = [value.quantize(Decimal("0.0001"), rounding=direction)
               for value, direction in zip(worked[:4], (ROUND_FLOOR, *(ROUND_CEILING,) * 3), strict=True)]
    require(rounded == list(map(Decimal, ("0.4102", "0.1032", "0.0033", "0.0325")))
            and 2 * rounded[0] - sum(rounded[1:]) == Decimal("0.6814"),
            "Appendix C worked decay bound differs")
    reference = load_json(CERTIFICATES / "expected/selected-results.json", parse_float=float)
    render = run_path(str(CERTIFICATES / "verify_certificates.py"))["witness_table"]
    require(render({tuning: reference[tuning]["rows"] for tuning in DECAY}).encode("utf-8")
            == witness_table_file.read_bytes(), "witness table differs from saved interval results")
    for tuning, values in DECAY.items():
        for trim, printed in zip(EXTENTS, values, strict=True):
            check_rounding(decay[tuning, trim][-1], printed, ROUND_FLOOR, trim)
            print(f"Table 2 decay, lambda_p={tuning}, {trim}: {printed} s^-1")


def check_trim_enclosures():
    with (ROOT / "data/records/trim-enclosures.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        expected = ["jam_offset_band_deg", *(f"{field}_{endpoint}_{unit}"
                    for field, unit, _, _ in TRIM_LIMITS for endpoint in ("lo", "hi"))]
        require(reader.fieldnames == expected, "trim enclosure columns differ")
        bounds, = reader
    if None in bounds or bounds["jam_offset_band_deg"] != "[-1.5..1.5]":
        raise ValueError("trim enclosure jam-offset band differs")
    for field, unit, low, high in TRIM_LIMITS:
        lo, hi = (Decimal(bounds[f"{field}_{endpoint}_{unit}"]) for endpoint in ("lo", "hi"))
        require(lo.is_finite() and hi.is_finite() and lo <= hi, f"{field}: invalid or reversed interval")
        check_rounding(lo, low, ROUND_FLOOR, field)
        check_rounding(hi, high, ROUND_CEILING, field)
        print(f"Proposition 3, {field}: [{low}, {high}] {unit}")


def main():
    check_extents()
    check_decay()
    check_trim_enclosures()
    print("PRINTED BOUNDS: PASS (Proposition 3 and Table 2)")


if __name__ == "__main__":
    main()
