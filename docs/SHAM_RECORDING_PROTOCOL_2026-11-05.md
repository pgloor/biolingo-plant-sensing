# Sham-controlled replication — recording protocol (sensors-4677705 revision)

Written 5 November 2026 (first recording 7 November 2026); committed to this repository on 27 November 2026 with the data. Fixed before the first session; not changed during the campaign. The Hilbert-envelope estimator and the 10 Hz reconstruction used in `analysis/sham_replication.py` are not in this protocol; they were adopted after the SCD41 pulse artefact was found.

## Hypotheses (confirmatory, lags fixed from Study 1)
- H1 (plant ≠ sham): the lagged correlation of FER valence with the plant channel
  exceeds that with the sham channel at the pre-specified lags Δa = 8 s (valence→HR),
  Δb = 52 s (HR→mean voltage), 34 s (HR→Band 2 power, 44–75 s). Test statistic:
  r_plant − r_sham, 300-s block bootstrap within session, B = 1000, 95% CI excluding 0.
- H2 (not pickup): the plant–valence correlation is not reduced under the grounded
  shroud; the sham–valence correlation is ≈ 0 with and without shroud.
- H3 (not movement): H1 holds after partialling out motion_energy and face_dx/dy.
- CO₂ → plant (r ≈ +0.30 in Study 1) is expected on the plant channel only.
Any lag or band not listed above is exploratory and is searched inside the bootstrap.

## Apparatus
- One ESP32-S3, two AD8232 modules (identical, same batch), one Ag/AgCl pad each,
  identical lead length, "+" input only, "−" and RL open (as in Study 1).
- Plant: the Kalanchoe used in Study 1, electrode on a leaf at the Study-1 position.
- Sham: artificial plant of similar size in a pot, electrode on a saline-soaked
  (0.9% NaCl) cellulose sponge at leaf height; re-wet the sponge at session start.
- Same table, 30 cm apart, same distance to the chair; SCD41/SGP40 on the same board.
- Shroud: aluminium foil over a cardboard frame covering plant + sham, foil tied to
  the ESP32 GND with a clip lead. Shroud on/off per the schedule below.
- FER page with motion_energy.js; Polar H10 as in Study 1.

## Session schedule (10 sessions, ≥ 2 h each, normal office work)
| Session | Module on plant | Shroud |
|---|---|---|
| 1 | #1 | off |
| 2 | #1 | on |
| 3 | #1 | off |
| 4 | #1 | on |
| 5 | #1 | off |
| — physical swap of the two modules; set SWAP 1 — |
| 6 | #2 | on |
| 7 | #2 | off |
| 8 | #2 | on |
| 9 | #2 | off |
| 10 | #2 | on |

Log per session (one line in sessions.csv): date, start, end, SWAP, SHIELD, window
open/closed, heating/ventilation state, sponge re-wet (y/n), anything unusual.

## Minimum to report
- 7 sessions with ≥ 1.5 h of face-present data each (same bar as Study 1).
- If plant and sham correlate equally with valence, that is the result; it is
  reported as such, not as a failed session.

## Analysis (already in the repo plan)
- plant − sham as primary outcome; all Study-1 analyses run on plant, sham and
  difference; lags fixed as above; block bootstrap; motion covariates partialled.
- Transfer test: Study-2 XGBoost (raw features, 14 participants) applied to the
  plant channel windows of the new sessions, reported as macro-F1 vs chance.
