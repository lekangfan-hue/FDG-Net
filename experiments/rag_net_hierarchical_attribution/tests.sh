#!/usr/bin/env bash
set -euo pipefail
out=outputs/RAG-Net/Phase6/hierarchical_attribution
new=tests/test_hierarchical_attribution.py
run_tests() {
    "${PYTHON:-python}" -Bu -m pytest -p no:cacheprovider -vv "$@"
}
run_tests tests/test_rag*.py tests/test_em_replicate_independence.py \
    tests/test_nested_variance_unbiasedness.py experiments/v2_3_2_theory_validation/tests.py \
    "$new" 2>&1 | tee "$out/regression.log"
run_tests "$new" 2>&1 | tee "$out/new_tests.log"
