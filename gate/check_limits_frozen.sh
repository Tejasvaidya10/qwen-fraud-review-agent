#!/usr/bin/env bash
# Fails when one pull request changes both release results and the rules that judge them.
set -euo pipefail
base=$1
results=$(git diff --name-only "$base...HEAD" -- 'releases/*/*')
rules=$(git diff --name-only "$base...HEAD" -- gate/config.json gate/policy contract/tool_schemas.json gate/schemas gate/release_gate)
if [ -n "$results" ] && [ -n "$rules" ]; then
  echo "::error title=Release blocked (LIMITS_CHANGED_WITH_RESULTS)::This pull request changes release results and the gate's rules together. Change the rules in an earlier pull request."
  printf 'Results:\n%s\nRules:\n%s\n' "$results" "$rules"
  exit 1
fi
echo "Results and rules were not changed together."
