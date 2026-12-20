#!/usr/bin/env bash
# Local Ubuntu22 userspace for hosts below IsaacSim's glibc requirement.
set -euo pipefail
integration_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$integration_dir/../.." && pwd)"
proot_bin="$integration_dir/runtime_tools/usr/bin/proot"
export LD_LIBRARY_PATH="$integration_dir/runtime_tools/usr/lib/x86_64-linux-gnu"
export PATH="$integration_dir/env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy
export PIP_CERT=/etc/ssl/certs/ca-certificates.crt
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
binds=(-b /dev -b /proc -b /sys -b "$project_dir" -b /etc/resolv.conf -b /etc/hosts)
# Expose the installed driver, keeping the guest's glibc and system libraries.
for library in "$integration_dir"/driver_libraries/*.so*; do
  if [[ -e "$library" ]]; then
    binds+=(-b "$library:/usr/lib/x86_64-linux-gnu/$(basename "$library")")
  fi
done
for driver_path in /usr/share/vulkan/icd.d/nvidia_icd.json /usr/bin/nvidia-smi; do
  if [[ -e "$driver_path" ]]; then binds+=(-b "$driver_path"); fi
done
exec "$proot_bin" -0 -r "$integration_dir/rootfs" "${binds[@]}" -w "$project_dir" \
  /usr/bin/env -u LD_LIBRARY_PATH "$@"
