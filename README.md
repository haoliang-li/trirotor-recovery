# Energy shaping across an actuation singularity: certified recovery of a jammed tilt-trirotor

Haoliang Li and Jian Chen

The version matching the submitted manuscript is tagged `automatica-submission`. This repository provides continuous-time witnesses, a replay checker and verification records.

## Run the checks

Run the integrity and short checks from the root of a clean Git clone with CPython 3.11. These commands use the standard library. The integrity check reads the Git index to verify that each tracked release file is covered and that both checksum inventories match the file bytes.

~~~sh
python3.11 -B scripts/check_integrity.py
python3.11 -B scripts/check_printed_bounds.py
python3.11 -B scripts/check_common_cap_selection.py
python3.11 -B scripts/check_noise_realizations.py
python3.11 -B scripts/check_implementation_conditions.py
~~~

The numerical checks and Theorem 3 interval replay require binary wheels for NumPy 1.26.4 and mpmath 1.3.0 from a package index or wheelhouse. Use CPython 3.11 without optimization. The Theorem 3 replay passed its byte comparison on macOS 27.2.1 (Apple Silicon, arm64) with CPython 3.11.15, NumPy 1.26.4 and mpmath 1.3.0. The checker warns on other 3.11 patch releases and records the exact runtime in `certificate-replay/summary.json`.

~~~sh
python3.11 -m venv .venv
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir install --only-binary=:all: -r native-certificate-review/requirements.txt
.venv/bin/python -B scripts/check_noise_realizations.py --replay-streams shared
.venv/bin/python -B native-certificate-review/verify_certificates.py --output-dir certificate-replay
.venv/bin/python -B scripts/check_table_2_extents.py certificate-replay/lambda-1.5/results.json
~~~

On Windows, clone with Git's `core.autocrlf` set to `false` to preserve the hashed bytes. Use `py -3.11` for the standard-library checks and venv creation, and `.venv\Scripts\python.exe` for the remaining commands.

## Evidence and commands

| Manuscript item | Files | Checker and expected verdict |
| --- | --- | --- |
| File integrity | Both `SHA256SUMS` inventories | `scripts/check_integrity.py` → `INTEGRITY: PASS` |
| §4.6, Theorem 3(a)–(b), Appendix C | [Certificate package](native-certificate-review/README.md) with model parameters, witness matrices and radii, and saved interval results | `native-certificate-review/verify_certificates.py` → `CERTIFICATES: PASS` (about 15–20 minutes) |
| Proposition 3, Table 2, Appendix C | [Trim endpoints](data/records/trim-enclosures.csv), [whole-set physical extents at $\lambda_p=1.5$ s⁻¹](records/table-2-extents.csv), [decay terms at both certified tunings](native-certificate-review/expected/witness-table.tsv) | `scripts/check_printed_bounds.py` → `PRINTED BOUNDS: PASS` |
| Table 2 and Appendix C | [Whole-set extent evaluator](records/README.md#table-2-physical-extents) at $\lambda_p=1.5$ s⁻¹. Rot. is geodesic rotation from trim. | `scripts/check_table_2_extents.py` → `TABLE 2 EXTENT REPLAY: PASS` |
| §§5.1–5.2, Fig. 5, Table 3 and Appendix D | [Nominal and held-out records](records/README.md#nominal-and-held-out-recovery), [scales and tuning values](records/README.md#tuning-values-in-appendix-d) | `scripts/check_common_cap_selection.py` → `TABLE 3 NOMINAL: PASS` |
| Fig. 6 and Appendix D | [Entry times for the plotted start](data/records/figure-6-entries.csv) and [fixed-trim NMPC pairs](data/records/nmpc-fixed-trim-pairs.csv) | `scripts/check_common_cap_selection.py` → Fig. 6 and Appendix D comparisons |
| §5.3 and Table 3 | [Shared-draw noise counts, per-draw ranges and eleven-realization totals](records/README.md#noise-recovery) | `scripts/check_noise_realizations.py` → `TABLE 3 NOISE: PASS` |
| Appendix D | [Noise generation and serialization](records/README.md#noise-stream-generation) | `scripts/check_noise_realizations.py --replay-streams shared` → `NOISE STREAMS: PASS` |
| Remark 1, §4.6 and §5.4 | [Saved held-map and implementation records](records/README.md#held-maps-and-implementation-conditions) | `scripts/check_implementation_conditions.py` → `IMPLEMENTATION CONDITIONS: PASS` |

For another Theorem 3 replay, use a new output directory outside `native-certificate-review/` and point the extent evaluator to that replay's `lambda-1.5/results.json`. The standard-library checks finish in seconds and use the saved enclosure and recovery records.

See [citation metadata](CITATION.cff) and [verification-use terms](LICENSE).
