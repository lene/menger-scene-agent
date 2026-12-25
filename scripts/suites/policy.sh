#!/bin/sh
# Suite: policy (Sprint 36 B1). Runs four vendored policy gates against $QA_RANGES:
# test-justification, rendering-discipline, log-verbosity, and issue-link. See
# menger-toplevel/docs/QA_INCIDENTS.md for the incident history behind these gates.
# Also the provenance check (menger-toplevel#107), which reads the tree, not the ranges, so it
# runs even when no ranges are available.
#
# Reads $QA_RANGES: newline-separated rev-ranges, set by the caller (pre-push hook or
# CI wrapper) from standards/hooks/lib.sh's push_ranges.
set -u
. ./standards/hooks/lib.sh

STATUS=0
FAILED=""
if ! ./standards/scripts/check-provenance.sh; then
  STATUS=1
  FAILED="provenance"
fi

if [ -z "${QA_RANGES:-}" ]; then
  if [ "$STATUS" -eq 0 ]; then
    suite_skip policy "no push ranges available (provenance passed)"
  else
    suite_fail policy 1 "$FAILED"
  fi
  exit "$STATUS"
fi

if ! ./standards/hooks/check-test-justification.sh $QA_RANGES; then
  STATUS=1
  FAILED="${FAILED:+$FAILED;}test-justification"
fi
if ! ./standards/hooks/check-rendering-discipline.sh $QA_RANGES; then
  STATUS=1
  FAILED="${FAILED:+$FAILED;}rendering-discipline"
fi
if ! ./standards/hooks/check-log-verbosity.sh $QA_RANGES; then
  STATUS=1
  FAILED="${FAILED:+$FAILED;}log-verbosity"
fi
if ! ./standards/hooks/check-issue-link.sh $QA_RANGES; then
  STATUS=1
  FAILED="${FAILED:+$FAILED;}issue-link"
fi

if [ "$STATUS" -eq 0 ]; then
  suite_pass policy
else
  suite_fail policy 1 "$FAILED"
fi
exit "$STATUS"
