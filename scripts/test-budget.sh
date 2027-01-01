#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

total_budget=${TEST_BUDGET_SECS:-900}
single_budget=${TEST_BUDGET_SINGLE_SECS:-40}
junit=${1:-$(cargo metadata --format-version 1 --no-deps --locked | sed -E 's/.*"target_directory":"([^"]*)".*/\1/')/nextest/ci/junit.xml}

grep -oE '<testcase [^>]*' "$junit" | sed -E 's/.* name="([^"]*)".* time="([^"]*)".*/\2 \1/' | sort -rn | awk -v total="$total_budget" -v single="$single_budget" '
  { sum += $1; n++ }
  n <= 5 { top = top sprintf("  %6.1f s  %s\n", $1, $2) }
  $1 > single { over = over sprintf("  %6.1f s  %s\n", $1, $2) }
  END {
    if (n == 0) { print "test budget: the junit report has no tests"; exit 1 }
    printf "test budget: %d tests, %.0f s of test time (budget %d), slowest:\n%s", n, sum, total, top
    if (over != "") { printf "over the %d s budget of one test:\n%s", single, over; exit 1 }
    if (sum > total) { print "over the total budget: cut or share work, see AGENTS.md"; exit 1 }
  }'
