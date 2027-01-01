#!/usr/bin/env bash
set -euo pipefail

cmd="${1:-serve}"
case "${cmd}" in
  serve)
    shift || true
    exec /opt/Strata/deploy/herlive/start_qwen4.sh "$@"
    ;;
  prepare)
    shift || true
    exec /opt/Strata/deploy/herlive/prepare_qwen4.sh "$@"
    ;;
  check)
    port="${STRATA_PORT:-8080}"
    hdr=()
    if [ -n "${STRATA_API_KEY:-}" ]; then
      hdr=(-H "Authorization: Bearer ${STRATA_API_KEY}")
    fi
    curl -sf "${hdr[@]}" "http://127.0.0.1:${port}/health" && echo ""
    curl -sf "${hdr[@]}" "http://127.0.0.1:${port}/v1/capabilities" && echo ""
    ;;
  *)
    exec "$@"
    ;;
esac
