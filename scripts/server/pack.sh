#!/usr/bin/env bash
# Local: pack code and processed data for the server (no raw database extracts are included).
# Output: ../hgnn_server_bundle.tar.gz (about 350 MB) and its SHA-256.
set -e
cd "$(dirname "$0")/../.."
find data/processed -type f \( -name "*.parquet" -o -name "*.csv" -o -name "*.pt" -o -name "*.npy" \) \
  -print0 | sort -z | xargs -0 sha256sum > data_checksums.sha256
tar --exclude="__pycache__" -czf ../hgnn_server_bundle.tar.gz src scripts tests data/processed \
  data_checksums.sha256 README.md
sha256sum ../hgnn_server_bundle.tar.gz | tee ../hgnn_server_bundle.sha256
du -h ../hgnn_server_bundle.tar.gz
