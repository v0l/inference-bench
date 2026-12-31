#!/usr/bin/env bash

serving_seconds() {
    local log=$1 timeout=$2 line running
    local deadline=$((SECONDS + timeout))
    while :; do
        running=
        [ -n "$qemu_pid" ] && kill -0 "$qemu_pid" 2>/dev/null && running=1
        if line=$(grep -aom1 'serving on port [0-9]* at [0-9.]* s' "$log"); then
            awk '{ print $6; exit }' <<<"$line"
            return 0
        fi
        [ -n "$running" ] && [ "$SECONDS" -lt "$deadline" ] || return 1
        sleep 0.1
    done
}
