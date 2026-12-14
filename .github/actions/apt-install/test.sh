#!/usr/bin/env bash
# Exercise the composite step offline in a disposable apt directory.
set -euo pipefail
cd "$(dirname "$0")"
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
mkdir "$root/sources.list.d"
sed -n '/^      run: |$/,$ { /^        / { s/^        //; s|/etc/apt/|"$root"/|g; p; }; }' action.yml > "$root/step"
grep -q 'apt-get' "$root/step"
export PACKAGES=build-essential FALLBACK_MIRRORS=''
sleep() { :; }
sudo() {
  case $1 in
    apt-get)
      if [[ ${*: -1} == update ]]; then
        echo update >> "$root/log"
        if [[ $(grep -c update "$root/log") == 1 ]]; then
          cat "$root/first"
          return 100
        fi
      else
        echo install >> "$root/log"
      fi ;;
    mv) [[ $2 == "$root/"* && $3 == "$root/"* ]] && command mv "$2" "$3" ;;
    *) return 1 ;;
  esac
}
run_case() {
  local src="$root/sources.list.d/microsoft-prod.list"
  : > "$root/log"
  echo 'deb https://packages.microsoft.com/ubuntu/24.04/prod noble main' > "$src"
  (source "$root/step")
  [[ $(cat "$root/log") == $'update\nupdate\ninstall' ]]
  if [[ $1 == keep ]]; then
    [[ -f $src && ! -e $src.disabled ]]
  else
    [[ ! -e $src && -f $src.disabled ]]
  fi
}
cat > "$root/first" <<'EOF'
Get:1 https://packages.microsoft.com/ubuntu/24.04/prod noble/main amd64 Packages [403 kB]
E: Failed to fetch https://example.org/dists/noble/InRelease  403 Forbidden
EOF
run_case keep
echo 'E: Failed to fetch https://packages.microsoft.com/ubuntu/24.04/prod/dists/noble/InRelease  403 Forbidden' > "$root/first"
run_case disable
