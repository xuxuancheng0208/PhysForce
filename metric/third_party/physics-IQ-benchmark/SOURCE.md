# Vendored Physics-IQ metric functions

Upstream: https://github.com/google-deepmind/physics-IQ-benchmark

Copied without modification from the existing PhysForce benchmark dependency on
the training server. Only `physiq/__init__.py`,
`physiq/calculate_and_write_metrics_to_csv.py`, and `LICENSE` are included.
The existing dependency reports checkout HEAD
`3f1b1d41189d7397d0547a7c0eddf8645f12a240`; the abbreviated revision
`023e069` was not available in that checkout and is not claimed as the source.
The release's per-run source SHA-256 records identify the exact bundled files.

PhysForce uses the raw paired metric functions, not the official
variance-normalized Physics-IQ Total Score. Its PhysIQ-GT80 set has one real GT
take per case, whereas the official Total Score requires two real takes.
