#!/bin/bash
# Waits for envelope_pass.py to finish, then builds the merge catalog and validates it.
cd "$(dirname "$0")"
until grep -q "^done:" envelope_pass.log; do sleep 300; done
PY=~/miniconda3/envs/amploc/bin/python
$PY associate_catalog.py --det_cache ../data/catalog_v2_nomerge --out ../data/catalog_v2 > associate_catalog.log 2>&1 && \
$PY validate_catalog.py --cat ../data/catalog_v2 --base ../data/catalog_v2_nomerge > validate_catalog.log 2>&1
echo "finished $(date)" >> validate_catalog.log
