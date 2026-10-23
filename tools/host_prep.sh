#!/usr/bin/env bash
# Everything the campaign needs from the host that needs root, in one place.
#
# The measurement environment of R-ENV-02 -- persistence mode on, clocks locked,
# no display on the benchmark GPU -- is host state, not harness state, and it is
# lost on a reboot or a driver reload. `bench run` re-checks it before every run
# and refuses when it is not there, except for the display: this driver reports
# `display_active: Disabled` even with a Wayland session live on the card, so
# that one is on us. Hence `headless`. The CPU side (R-ENV-08) is the same kind
# of state: `cpu` sets it, and a spec with `host_controls` refuses to run
# without it.
#
#   tools/host_prep.sh status                 what the campaign needs vs what is here
#   sudo tools/host_prep.sh dirs              .data tree, owned by the invoking user
#   sudo tools/host_prep.sh hold              pin the NVIDIA packages for the campaign
#   sudo tools/host_prep.sh gpu <MHz> [<mem MHz>]
#                                             persistence mode + locked SM clock; the
#                                             memory clock only if <mem MHz> is given
#   sudo tools/host_prep.sh cpu               governor + EPP `performance`, boost on
#   sudo tools/host_prep.sh cpu-restore       put the saved CPU values back, keep the
#                                             saved state (for paired arms, run_pair.sh)
#   sudo tools/host_prep.sh headless          stop the desktop  <- from a TTY or ssh
#   sudo tools/host_prep.sh restore           undo all of the above
#
# GPU=<index> selects the card (default 0). What `cpu` replaced and what `gpu`
# applied are written under /run/mvs-bench/ (a tmpfs: a reboot, which undoes
# both, clears it too); `restore` puts the saved CPU values back from there, and
# `bench fingerprint` reads whether the memory clock was locked from there.
set -euo pipefail

gpu=${GPU:-0}
owner=${SUDO_USER:-$(id -un)}
state_dir=/run/mvs-bench
cpu_state=$state_dir/cpu.state
gpu_state=$state_dir/gpu$gpu.state
cpufreq=/sys/devices/system/cpu/cpufreq
# All benchmark data lives under the repository's git-ignored .data/.
data_root=$(cd "$(dirname "$0")/../.." && pwd)/.data
dirs=("$data_root/bench/results" "$data_root/bench/work" "$data_root/bench/clouds" "$data_root/bench/diag" "$data_root/eth3d")

need_root() { [ "$(id -u)" -eq 0 ] || { echo "run this with sudo: sudo $0 $*" >&2; exit 1; }; }
state_dir_ready() { mkdir -p "$state_dir"; chmod 755 "$state_dir"; }
# A state file is never deleted: once used it is renamed aside with a timestamp.
retire() { [ ! -e "$1" ] || mv "$1" "$1.restored-$(date -u +%Y%m%dT%H%M%SZ)"; }
read_or_na() { cat "$1" 2>/dev/null || echo n/a; }
# value -> CPU list, one line per distinct value, over every online CPU.
cpu_summary() {
  local file=$1 cpu value
  for cpu in /sys/devices/system/cpu/cpu[0-9]*; do
    [ -d "$cpu/cpufreq" ] || continue
    value=$(cat "$cpu/cpufreq/$file" 2>/dev/null || echo unreadable)
    echo "$value ${cpu##*cpu}"
  done | sort -k1,1 -k2,2n | awk '{a[$1] = a[$1] (a[$1] ? "," : "") $2} END {for (v in a) print v " @ " a[v]}'
}
write_sys() {  # write_sys <file> <value>: fail loudly, never silently
  if ! printf '%s' "$2" > "$1" 2>/dev/null; then
    echo "could not write '$2' to $1" >&2; return 1
  fi
}
# Put the governor, EPP and boost saved by `cpu` back. Global boost first,
# since writing it sets every policy; then each policy's own values, governor
# before EPP (see `cpu`). Leaves the state file in place; the caller decides.
restore_cpu() {
  if [ ! -e "$cpu_state" ]; then
    echo "no saved CPU state in $cpu_state; governor, EPP and boost left as they are"
    return 1
  fi
  local restored=1 name a b c dir
  while read -r name a b c; do
    case "$name" in
      '#'*|'') ;;
      global_boost) [ "$a" = - ] || write_sys "$cpufreq/boost" "$a" || restored=0 ;;
      policy*)
        dir=$cpufreq/$name
        write_sys "$dir/scaling_governor" "$a" || restored=0
        [ "$b" = - ] || write_sys "$dir/energy_performance_preference" "$b" || restored=0
        [ "$c" = - ] || write_sys "$dir/boost" "$c" || restored=0 ;;
    esac
  done < "$cpu_state"
  if [ "$restored" -ne 1 ]; then
    echo "some CPU settings were not restored; $cpu_state is kept for another attempt" >&2
    return 1
  fi
}
nvidia_packages() { dpkg-query -W -f '${binary:Package} ${db:Status-Status}\n' 'nvidia-*' 2>/dev/null |
                    awk '$2 == "installed" {print $1}'; }

case "${1:-status}" in

dirs)
  need_root dirs
  mkdir -p "${dirs[@]}"
  chown "$owner:$owner" "${dirs[@]}"
  # A campaign outlives the login session that starts it, and `headless` below
  # tears that session down. Lingering keeps the user manager -- and so the tmux
  # the campaign runs in -- alive across it.
  loginctl enable-linger "$owner"
  echo "ready, owned by $owner, lingering enabled:"; printf '  %s\n' "${dirs[@]}"
  ;;

hold)
  # unattended-upgrades is enabled here and the NVIDIA packages come from an
  # allowed origin, so the driver can be replaced under a running campaign. The
  # userspace libraries would then no longer match the loaded kernel module and
  # every container would fail on it; a reload or reboot changes
  # `driver_version`, which is a load-bearing fingerprint field, and R-ENV-06
  # ends the campaign. Neither is something to discover on day three.
  need_root hold
  mapfile -t packages < <(nvidia_packages)
  [ "${#packages[@]}" -gt 0 ] || { echo "no NVIDIA packages found to hold" >&2; exit 1; }
  apt-mark hold "${packages[@]}"
  ;;

gpu)
  need_root gpu "${2:-<MHz>}"
  mhz=${2:-}
  mem_mhz=${3:-}
  [ -n "$mhz" ] || { echo "usage: sudo $0 gpu <MHz> [<mem MHz>]   (from tools/clock_probe.sh)" >&2; exit 1; }
  nvidia-smi -i "$gpu" -pm 1
  nvidia-smi -i "$gpu" -lgc "$mhz,$mhz"
  # The memory clock is not locked unless asked for: whether to lock it is an
  # open decision, and locking it changes the platform, so a campaign bound
  # without the lock refuses to continue with it (gpu_memory_clock_lock is a
  # load-bearing fingerprint field).
  if [ -n "$mem_mhz" ]; then
    nvidia-smi -i "$gpu" -lmc "$mem_mhz,$mem_mhz"
  else
    nvidia-smi -i "$gpu" -rmc >/dev/null 2>&1 || true
  fi
  state_dir_ready
  {
    echo "# written by host_prep.sh gpu at $(date -u +%Y-%m-%dT%H:%M:%SZ); read by bench fingerprint"
    echo "sm_clock_lock=$mhz"
    echo "memory_clock_lock=${mem_mhz:-none}"
  } > "$gpu_state"
  chmod 644 "$gpu_state"
  echo
  nvidia-smi -i "$gpu" --query-gpu=index,name,uuid,persistence_mode,clocks.sm,clocks.mem,power.limit --format=csv
  echo "recorded in $gpu_state: memory clock lock = ${mem_mhz:-none}"
  echo "verify with: uv run bench fingerprint --image mvs-bench:sm120 --gpu $gpu"
  ;;

cpu)
  # R-ENV-08 (author decision, 2026-10-23): governor and EPP `performance`,
  # boost on (revised after the pilot, C-RES-524), on every CPU. The values this replaces are saved first, once:
  # running `cpu` twice must not save its own settings as the ones to restore.
  need_root cpu
  state_dir_ready
  if [ -e "$cpu_state" ]; then
    echo "keeping the saved state in $cpu_state (from an earlier 'cpu'; 'restore' uses it)"
  else
    {
      echo "# written by host_prep.sh cpu at $(date -u +%Y-%m-%dT%H:%M:%SZ); read by host_prep.sh restore"
      echo "global_boost $(cat "$cpufreq/boost" 2>/dev/null || echo -)"
      for policy in "$cpufreq"/policy*; do
        governor=$(cat "$policy/scaling_governor")
        epp=$(cat "$policy/energy_performance_preference" 2>/dev/null || echo -)
        boost=$(cat "$policy/boost" 2>/dev/null || echo -)
        echo "${policy##*/} $governor $epp $boost"
      done
    } > "$cpu_state"
    chmod 644 "$cpu_state"
    echo "saved the current governor, EPP and boost to $cpu_state"
  fi
  failed=0
  # Governor before EPP: under amd-pstate-epp the `performance` governor pins
  # EPP to `performance`, and any other EPP is refused while it is set.
  for policy in "$cpufreq"/policy*; do
    write_sys "$policy/scaling_governor" performance || failed=1
    [ ! -e "$policy/energy_performance_preference" ] ||
      write_sys "$policy/energy_performance_preference" performance || failed=1
  done
  [ ! -e "$cpufreq/boost" ] || write_sys "$cpufreq/boost" 1 || failed=1
  for policy in "$cpufreq"/policy*; do
    [ ! -e "$policy/boost" ] || [ "$(cat "$policy/boost")" = 1 ] ||
      write_sys "$policy/boost" 1 || failed=1
  done
  echo "governor: $(cpu_summary scaling_governor | paste -sd';')"
  echo "EPP:      $(cpu_summary energy_performance_preference | paste -sd';')"
  echo "boost:    $(cpu_summary boost | paste -sd';')   global: $(read_or_na "$cpufreq/boost")"
  [ "$failed" -eq 0 ] || { echo "some settings were not applied; see above" >&2; exit 1; }
  ;;

cpu-restore)
  # Back to the CPU state `cpu` replaced, keeping the saved state so the next
  # `cpu` does not mistake its own settings for the ones to restore. For the
  # paired pilot, whose arms need different CPU states run by run (run_pair.sh
  # PRE_A/PRE_B); `restore` remains the full undo.
  need_root cpu-restore
  restore_cpu
  echo "governor: $(cpu_summary scaling_governor | paste -sd';')"
  echo "EPP:      $(cpu_summary energy_performance_preference | paste -sd';')"
  echo "boost:    $(cpu_summary boost | paste -sd';')   global: $(read_or_na "$cpufreq/boost")"
  ;;

headless)
  # This kills the graphical session and every terminal inside it -- including
  # the one you are reading this in, if it is a desktop terminal.
  need_root headless
  # sudo does not pass XDG_SESSION_ID through, so fall back to the session the
  # calling shell sits in. A console or ssh session is Type=tty and survives;
  # anything else, including a session this cannot identify, is refused.
  session_id=${XDG_SESSION_ID:-$(grep -o 'session-[0-9]*\.scope' "/proc/$PPID/cgroup" 2>/dev/null |
                                 head -1 | tr -dc '0-9')}
  session_type=$(loginctl show-session "${session_id:-x}" -p Type --value 2>/dev/null || true)
  if [ "${FORCE:-0}" != "1" ] && [ "$session_type" != "tty" ]; then
    echo "this shell is in a '${session_type:-unidentified}' session; isolating would kill it." >&2
    echo "switch to a text console (ctrl+alt+F3) or ssh in, and run it there." >&2
    echo "to override anyway: FORCE=1 sudo $0 headless" >&2
    exit 1
  fi
  systemctl isolate multi-user.target
  echo "desktop stopped. The default target is unchanged, so a reboot brings it back"
  echo "-- and a reboot also drops the clock lock, so re-run 'gpu <MHz>' after one."
  ;;

restore)
  need_root restore
  nvidia-smi -i "$gpu" -rgc || true
  nvidia-smi -i "$gpu" -rmc || true
  nvidia-smi -i "$gpu" -pm 0 || true
  retire "$gpu_state"
  if restore_cpu; then
    retire "$cpu_state"
    echo "CPU governor, EPP and boost restored from the saved state."
  fi
  mapfile -t packages < <(nvidia_packages)
  [ "${#packages[@]}" -eq 0 ] || apt-mark unhold "${packages[@]}" || true
  systemctl isolate graphical.target || true
  echo "clocks reset, persistence off, packages unheld, desktop back."
  ;;

status)
  echo "== directories"
  for dir in "${dirs[@]}"; do
    if [ -d "$dir" ]; then printf '  ok      %-22s owner %s\n' "$dir" "$(stat -c %U "$dir")"
    else printf '  MISSING %s\n' "$dir"; fi
  done
  echo "== dataset (campaign-01's seven scenes x 2 widths)"
  for scene in delivery_area kicker meadow office pipes relief relief_2; do
    for width in 1600 3200; do
      dir="$data_root/eth3d/${scene}_${width}"
      if [ -d "$dir" ]; then printf '  ok      %s\n' "$dir"; else printf '  MISSING %s\n' "$dir"; fi
    done
  done
  echo "== image"
  image_id=$(docker image inspect mvs-bench:sm120 --format '{{.Id}}' 2>/dev/null || true)
  if [ -n "$image_id" ]; then echo "  ok      mvs-bench:sm120 $image_id"
  else echo "  MISSING mvs-bench:sm120"; fi
  echo "== NVIDIA packages"
  apt-mark showhold 2>/dev/null | sed 's/^/  held    /' | grep . || echo "  none held (see: $0 hold)"
  echo "== GPU $gpu"
  nvidia-smi -i "$gpu" --query-gpu=index,name,uuid,persistence_mode,clocks.sm,clocks.mem,power.limit,display_active \
    --format=csv | sed 's/^/  /'
  if [ -e "$gpu_state" ]; then sed -n 's/^\([a-z_]*=.*\)/  applied  \1/p' "$gpu_state"
  else echo "  no record of 'gpu' this boot ($gpu_state)"; fi
  echo "  processes holding a context on it:"
  nvidia-smi -i "$gpu" --query-compute-apps=pid,process_name --format=csv,noheader | sed 's/^/    compute  /'
  nvidia-smi -i "$gpu" | awk '$6 == "G" {print "    graphics " $5 ", " $7}'
  echo "== CPU (R-ENV-08 wants performance / performance / 1)"
  echo "  driver   $(read_or_na /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver) ($(read_or_na /sys/devices/system/cpu/amd_pstate/status))"
  cpu_summary scaling_governor | sed 's/^/  governor /'
  cpu_summary energy_performance_preference | sed 's/^/  EPP      /'
  cpu_summary boost | sed 's/^/  boost    /'
  echo "  global boost $(read_or_na "$cpufreq/boost")"
  for mode in /sys/bus/platform/drivers/amd_x3d_vcache/*/amd_x3d_mode; do
    if [ -e "$mode" ]; then echo "  x3d mode $(cat "$mode")"; fi
  done
  for cache in /sys/devices/system/cpu/cpu[0-9]*/cache/index3; do
    echo "$(cat "$cache/shared_cpu_list") $(cat "$cache/size")"
  done 2>/dev/null | sort -u | sed 's/^/  L3       /'
  if [ -e "$cpu_state" ]; then echo "  saved    $cpu_state (restore puts it back)"
  else echo "  saved    nothing ('cpu' not applied this boot)"; fi
  echo "== graphical session"
  systemctl is-active graphical.target >/dev/null 2>&1 &&
    echo "  RUNNING -- the desktop is up (see: $0 headless)" || echo "  ok      stopped"
  pgrep -a gnome-shell >/dev/null 2>&1 && echo "  gnome-shell is alive" || true
  ;;

*)
  sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
  ;;
esac
