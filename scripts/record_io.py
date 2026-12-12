"""Strict readers shared by the empirical record checks."""

from decimal import Decimal
import json
from math import isfinite


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reject_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON field: {key}")
        result[key] = value
    return result


def load_json(path, *, parse_float=Decimal):
    def finite_float(value):
        number = parse_float(value)
        require(number.is_finite() if isinstance(number, Decimal) else isfinite(number),
                f"non-finite JSON number: {value}")
        return number

    return json.loads(path.read_text(encoding="utf-8"), parse_float=finite_float,
                      parse_constant=reject_constant, object_pairs_hook=unique_object)
