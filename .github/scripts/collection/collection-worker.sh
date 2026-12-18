#!/bin/sh
# Slurm runs a spooled copy in the site directory selected by sbatch.
set -eu
umask 077
test "$#" -eq 1
unset SIMOPUS_COLLECTION_DEVICES
if test -n "${SLURM_JOB_ID:-}"; then
    site=$PWD
else
    site=$(dirname "$0")
fi
export PATH="$site/bin:$PATH"
if test -n "${SLURM_JOB_ID:-}"; then
    # Discard partial output. Let the worker record the missing allocation.
    SIMOPUS_COLLECTION_DEVICES=$("$site/allocated-devices") || SIMOPUS_COLLECTION_DEVICES=
    export SIMOPUS_COLLECTION_DEVICES
fi
exec "$site/current/simopus-collection-daemon" site work "$site/site.json" "$1"
