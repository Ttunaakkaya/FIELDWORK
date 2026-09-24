# Configuration

- `independent/m6_protocol.yaml`, `m7_protocol.yaml`, `m7_protocol_v2.yaml`: the frozen
  M6/M7 study protocols read by `scripts/run_m6.py` and `scripts/report_m6.py`. Their
  LF SHA-256 hashes are pinned in `attain_sampling.eval`, so these files are kept
  byte-for-byte as they were frozen. A new study needs its own protocol.
- `reproduction/ecc2025.yaml`: provenance metadata for the ECC 2025 source profile,
  including the decision-log entries behind it and the values the paper does not
  publish. The executable profile is configured by `EccProfileConfig` in
  `sim/ecc2025.py`.

Mission settings for the independent simulator are validated by `MappingConfig` in
`src/attain_sampling/sim/mapping_config.py`, with scenario presets in
`demo/runner.py`. The single-USV pilot and the native benchmark freeze their own
JSON protocols; the ones used for the reports are in `results/`.
