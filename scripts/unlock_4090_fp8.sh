#!/usr/bin/env bash
# One-click RTX 4090 (10de:2684) Tensor Core / FP8 unlock installer via gpu-unlock-ada
# Upstream: https://github.com/JustAResearcher/gpu-unlock-ada
set -euo pipefail

REPO_URL="https://github.com/JustAResearcher/gpu-unlock-ada.git"
WORKDIR="${WORKDIR:-$HOME/gpu-unlock-ada}"

echo "[1/4] Detecting RTX 4090 (10de:2684) PCI address..."
PCI_ADDR=$(lspci -Dnn | awk '/10de:2684/{print $1; exit}')
if [[ -z "${PCI_ADDR}" ]]; then
  echo "ERROR: No NVIDIA RTX 4090 (PCI ID 10de:2684) found via lspci."
  echo "Run 'lspci -Dnn | grep -i nvidia' to inspect your GPU."
  exit 1
fi
echo "      Found RTX 4090 at PCI address: ${PCI_ADDR}"

echo "[2/4] Installing build dependencies (Ubuntu/Debian)..."
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y git build-essential dkms python3 zstd "linux-headers-$(uname -r)"
else
  echo "      Non-Debian distro detected; ensure git, gcc/make, dkms, python3, zstd, and kernel headers are installed."
fi

echo "[3/4] Cloning & installing gpu-unlock-ada into ${WORKDIR}..."
if [[ -d "${WORKDIR}/.git" ]]; then
  git -C "${WORKDIR}" pull --ff-only
else
  git clone "${REPO_URL}" "${WORKDIR}"
fi
make -C "${WORKDIR}" install

BOOT_OPT="gpu_unlock.targets=${PCI_ADDR}"
echo "[4/4] Configuring GRUB kernel parameter: ${BOOT_OPT}"
if [[ -f /etc/default/grub ]]; then
  if grep -q "gpu_unlock.targets=" /etc/default/grub; then
    echo "      gpu_unlock.targets already present in /etc/default/grub (skipping edit)."
  else
    sudo cp -a /etc/default/grub "/etc/default/grub.bak.$(date +%Y%m%d%H%M%S)"
    sudo sed -i "s/^GRUB_CMDLINE_LINUX_DEFAULT=\"/GRUB_CMDLINE_LINUX_DEFAULT=\"${BOOT_OPT} /" /etc/default/grub
    if command -v update-grub >/dev/null 2>&1; then
      sudo update-grub
    elif command -v grub2-mkconfig >/dev/null 2>&1; then
      sudo grub2-mkconfig -o /boot/grub2/grub.cfg
    elif command -v grub-mkconfig >/dev/null 2>&1; then
      sudo grub-mkconfig -o /boot/grub/grub.cfg
    fi
    echo "      Added '${BOOT_OPT}' to /etc/default/grub and updated GRUB."
  fi
else
  echo "      /etc/default/grub not found. Manually add '${BOOT_OPT}' to your kernel boot command line."
fi

echo ""
echo "DONE! Power off completely (cut AC power ~30s for cold boot), turn the machine back on, then verify with:"
echo "  journalctl -k -b --no-pager | grep -E 'gpu_unlock: unlocked|gpu_unlock: already unlocked'"
echo "  sglang-qwen4-check-env"
