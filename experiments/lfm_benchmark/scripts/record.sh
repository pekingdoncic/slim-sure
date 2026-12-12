#!/usr/bin/env bash
# Source from the guarded repository root with B, RUN_ID and PY already set.
record() {
    local label="$1" started ended rc
    shift
    if [[ -e "$B/results/$RUN_ID/$label.log" ]]; then label="${label}_$(date -u +%Y%m%dT%H%M%SZ)_${BASHPID}"; fi
    started="$(date -u +%FT%TZ)"
    if "$@" > "$B/results/$RUN_ID/$label.log" 2>&1; then rc=0; else rc=$?; fi
    ended="$(date -u +%FT%TZ)"
    printf '%s\t%s\t%s\t%s\t' "$label" "$started" "$ended" "$rc" >> "$B/results/$RUN_ID/commands.tsv"
    printf '%q ' "$@" >> "$B/results/$RUN_ID/commands.tsv"
    printf '\n' >> "$B/results/$RUN_ID/commands.tsv"
    tail -c 2400 "$B/results/$RUN_ID/$label.log"
    return "$rc"
}
