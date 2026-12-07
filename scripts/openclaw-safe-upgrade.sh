#!/usr/bin/env bash
# Upgrade the OpenClaw plugin from a user-systemd unit, outside the Gateway process.
set -euo pipefail

usage() {
  echo 'Usage: openclaw-safe-upgrade.sh --check | VERSION' >&2
  exit 2
}

# The upgrade unit is named outside tmf-* so that the worker's own preflight,
# which runs inside it, does not see itself as an active Foundry job. Units
# from older copies of this script (tmf-openclaw-upgrade-*) are ignored for the
# same reason; concurrent upgrades are excluded by the worker's flock.
active_jobs() {
  systemctl --user list-units --type=service --state=running --no-legend 'tmf-*.service' |
    awk 'NF && $1 !~ /^tmf-openclaw-upgrade-/ { print $1 }'
}

preflight() {
  command -v systemd-run >/dev/null || { echo 'systemd-run is required' >&2; return 1; }
  command -v openclaw >/dev/null || { echo 'openclaw is required' >&2; return 1; }
  command -v node >/dev/null || { echo 'node is required' >&2; return 1; }
  command -v flock >/dev/null || { echo 'flock is required' >&2; return 1; }
  systemctl --user is-active --quiet openclaw-gateway.service || {
    echo 'Gateway is not active; refusing to change its state' >&2; return 1;
  }
  verify_gateway >/dev/null 2>&1 || {
    echo 'Gateway RPC is unhealthy; refusing to upgrade' >&2; return 1;
  }
  local jobs
  jobs="$(active_jobs)"
  if [[ -n "$jobs" ]]; then
    printf 'Active Foundry services; upgrade deferred:\n%s\n' "$jobs" >&2
    return 1
  fi
  if command -v pgrep >/dev/null; then
    local workers
    workers="$(pgrep -u "$(id -u)" -af '[h]f_peft_runner.py|[a]sync-(train|evaluate)-worker.mjs|[c]ampaign-worker.mjs' || true)"
    if [[ -n "$workers" ]]; then
      printf 'Active Foundry workers; upgrade deferred:\n%s\n' "$workers" >&2
      return 1
    fi
  fi
}

verify_plugin() {
  local expected="$1"
  openclaw plugins list --json | node -e '
    let input="";
    process.stdin.on("data", chunk => input += chunk);
    process.stdin.on("end", () => {
      const plugins = JSON.parse(input).plugins;
      const plugin = plugins?.find(item => item.id === "taskforce-model-foundry");
      if (!plugin || plugin.version !== process.argv[1] || plugin.status !== "loaded") {
        console.error("Foundry plugin not loaded at expected version", {
          expected: process.argv[1], actual: plugin && {version: plugin.version, status: plugin.status}
        });
        process.exitCode = 1;
      }
    });
  ' "$expected"
}

verify_gateway() {
  openclaw gateway status --json | node -e '
    let input="";
    process.stdin.on("data", chunk => input += chunk);
    process.stdin.on("end", () => {
      if (JSON.parse(input).rpc?.ok !== true) process.exitCode = 1;
    });
  '
}

worker() {
  local version="$1"
  upgrade_result_dir="$2"
  exec >"$upgrade_result_dir/upgrade.log" 2>&1
  echo "started=$(date -Is) version=$version"
  command -v flock >/dev/null || {
    echo 'flock is required'
    printf 'exit_code=1 finished=%s\n' "$(date -Is)" >"$upgrade_result_dir/result"
    return 1
  }
  exec 9>"$(dirname "$upgrade_result_dir")/upgrade.lock"
  if ! flock -n 9; then
    echo 'another Foundry plugin upgrade is in progress'
    printf 'exit_code=1 finished=%s\n' "$(date -Is)" >"$upgrade_result_dir/result"
    return 1
  fi
  # The EXIT trap is deliberately installed before the first disruptive action.
  # Success is only recorded once the requested version is verified loaded: a
  # unit stopped mid-update (SIGTERM) would otherwise reach the trap with $?=0.
  upgrade_gateway_touched=0
  upgrade_verified=0
  restore() {
    local exit_code=$?
    # A second signal must not interrupt the restart or lose the result file.
    trap '' TERM HUP INT
    trap - EXIT
    if [[ "$upgrade_gateway_touched" == 1 && "$upgrade_verified" != 1 && "$exit_code" == 0 ]]; then
      exit_code=1
    fi
    if [[ "$upgrade_gateway_touched" == 1 ]] &&
       ! systemctl --user start openclaw-gateway.service; then exit_code=1; fi
    if ! systemctl --user is-active --quiet openclaw-gateway.service; then exit_code=1; fi
    printf 'exit_code=%s finished=%s\n' "$exit_code" "$(date -Is)" >"$upgrade_result_dir/result.tmp"
    mv "$upgrade_result_dir/result.tmp" "$upgrade_result_dir/result"
    exit "$exit_code"
  }
  trap restore EXIT
  trap 'exit 143' TERM
  trap 'exit 129' HUP
  trap 'exit 130' INT
  preflight
  if verify_plugin "$version" >/dev/null 2>&1; then
    echo 'already_loaded=true; no Gateway restart needed'
    return 0
  fi
  upgrade_gateway_touched=1
  systemctl --user stop openclaw-gateway.service
  openclaw plugins update "taskforce-model-foundry@$version"
  systemctl --user start openclaw-gateway.service
  systemctl --user is-active --quiet openclaw-gateway.service
  local attempt
  for attempt in {1..15}; do
    if verify_gateway >/dev/null 2>&1 && verify_plugin "$version" >/dev/null 2>&1; then break; fi
    sleep 2
  done
  verify_gateway
  verify_plugin "$version"
  upgrade_verified=1
  echo 'plugin_loaded=true gateway_rpc_healthy=true'
}

[[ $# == 1 && "$1" == --check ]] && { preflight; echo 'upgrade preflight passed'; exit 0; }
[[ $# == 3 && "$1" == --worker ]] && { worker "$2" "$3"; exit; }
[[ $# == 1 ]] || usage
version="$1"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || usage
preflight
if verify_plugin "$version" >/dev/null 2>&1; then
  echo "taskforce-model-foundry@$version is already loaded; no upgrade needed."
  exit 0
fi
state_root="${XDG_STATE_HOME:-$HOME/.local/state}/tmf-openclaw-upgrade"
mkdir -p "$state_root"
result_dir="$(mktemp -d "$state_root/upgrade-XXXXXXXX")"
# Copy before dispatch: the installed package may be replaced during the update.
cp "${BASH_SOURCE[0]}" "$result_dir/worker.sh"
unit="openclaw-tmf-upgrade-$(date +%s)-$$"
systemd-run --user --collect --setenv="PATH=$PATH" --unit "$unit" \
  /bin/bash "$result_dir/worker.sh" --worker "$version" "$result_dir"
printf 'Started %s; inspect %s/result and %s/upgrade.log after Gateway reconnects.\n' "$unit" "$result_dir" "$result_dir"
