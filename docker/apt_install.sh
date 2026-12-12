#!/usr/bin/env bash
set -euo pipefail
rm -f /etc/apt/apt.conf.d/docker-clean
if [[ ! -s /etc/ssl/certs/ca-certificates.crt ]]; then
  apt-get -o Acquire::Retries=5 update
  apt-get -o Acquire::Retries=5 install -y --no-install-recommends ca-certificates
fi
find /etc/apt -type f \( -name sources.list -o -name '*.list' -o -name '*.sources' \) \
  -exec sed -i \
    -e 's|http://archive\.ubuntu\.com/ubuntu|https://archive.ubuntu.com/ubuntu|g' \
    -e 's|http://security\.ubuntu\.com/ubuntu|https://security.ubuntu.com/ubuntu|g' {} +
apt-get -o Acquire::Retries=5 update
apt-get -o Acquire::Retries=5 -o APT::Keep-Downloaded-Packages=true \
  install -y --no-install-recommends "$@"
rm -rf /var/lib/apt/lists/*
