# Theorem 3(a)–(b)

The [interval replay](../README.md) verifies positivity of $P_N$, start membership, chart domains, Lyapunov decay and actuator limits. It checks the tracking Euler angles and separately encloses $R_{31}$ of the plant orientation $R=R_\Delta R_{\mathrm{ZYX}}(\eta_e)$. A positive lower bound for $1-|R_{31}|$ excludes the plant pitch singularity. Whole-set actuator and budget slacks must be strictly positive. Start membership includes the ellipsoid boundary. Appendix C gives the synchronization proof for Theorem 3(c).

The replay uses the interval value $285.7\pi/180$ rad/s for the Table 1 speed cap and $20$ rad/s² for acceleration. Theorem 3(a) also requires $0.350$ rad/s and $1.50$ rad/s². The model and field files below give the Table 1 parameters for the native loop with actuator dynamics (21) and MES law (22). The replay checks the budgets of (13) throughout each ellipsoid and saves the continuous-time speed-cap slacks.

| File | Role |
| --- | --- |
| [MANIFEST.json](MANIFEST.json), [requirements.txt](requirements.txt), [SHA256SUMS](SHA256SUMS) | Reference runtime, replay scope and integrity checks. The two tuning manifests hash their model, interval code and inputs. |
| [Lower-tuning cases](native/inputs/cases.csv), [higher-tuning cases](lambda2/cases.csv) | Each CSV names its jam and lock offset, binary64 radius and highest yaw-rate level. The NPZ files next to the higher-tuning cases and in `native/inputs/native/` hold the exact binary witness matrices $Y$. |
| [Selected results](expected/selected-results.json) | Reference replay results grouped by tuning, including witness identities, start membership, actuator and decay endpoints. The replay matches the trim, radius and matrix hash. The results report `tracking_angle_slack_rad` and `plant_pitch_singularity_slack` separately. |
| [Witness table](expected/witness-table.tsv) | The replay reproduces this table byte for byte. Its directed bounds give $\alpha_N=2\alpha_L-r_N\kappa_2-r_N^2\kappa_3-c_4$. |
| `native/inputs/expressions.py`, the two `model.py` and `native.py` files, and `native/check_interval.py` | Exact-gain trim construction and plant expressions, interval adapters and the per-tuning replay. `interval_core.py`, `outward.py` and `taylor.py` supply the outward arithmetic. |

| Code name | Manuscript meaning |
| --- | --- |
| `rho`, `tau2`, `tau3` | $r_N$, $\kappa_2$, $\kappa_3$ |
| `Bf(beta, f)`, `Cff(beta, f)` | Body torque $B_\tau f$ and body force $B_f f$, respectively |
| `V`, `Mp`, `S` | $T_\eta$, $\Lambda_\perp$, $R_\Delta$ in the field expressions |
| `TM.L`, `bc`, `alc` | $C_N$ from $P_N^{-1}=C_N C_N^{\mathsf T}$, preload gain $b_\ell$, commanded tilt $\beta_c$. The model's local `L` is the basis $[\ell,\Lambda_\perp]$. |
| `variant=primary`, `level=10` | The selected witness for that tuning and trim, with starts at every level from 0 through 10. |

The verifier uses the running Python interpreter and holds NumPy's supported numerical thread pools to one thread during replay. Bytecode caches and macOS Finder metadata are ignored by the certificate file inventory. To compare with the reference replay, remove `CPU_s`, `wall_s` and `runtime` from each tuning's `results.json` and group the resulting objects under keys `1.5` and `2`. Those three fields record timing and the execution environment. Its `cases.csv` lists one verdict row per witness. The root output directory contains `summary.json` and the reproduced witness table.
