#!/usr/bin/env bash
# Process-local Ubuntu22 loader; host libraries and system installation untouched.
# Arguments are Python arguments, unlike the general run_rootfs.sh command wrapper.
set -euo pipefail
integration_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
loader="$integration_dir/rootfs/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
guest_libraries="$integration_dir/rootfs/usr/lib/x86_64-linux-gnu"
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy LD_LIBRARY_PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
# The host also has a stale distro ICD describing the same NVIDIA devices.
# Select the current driver manifest for this child process only.
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export PYTHONHOME="$integration_dir/env"
export PATH="$integration_dir/env/bin:$PATH"
# Use the host's existing NVIDIA aliases: copied libcuda.so and libcuda.so.1
# are different inodes and can create two independent CUDA driver instances.
exec "$loader" --library-path "$integration_dir/env/lib:$guest_libraries:/usr/lib/x86_64-linux-gnu" \
  "$integration_dir/env/bin/python" "$@"
