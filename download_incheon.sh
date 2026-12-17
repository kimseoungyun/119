#!/usr/bin/env bash
# Run only on the approved server. Never write the API key to the package.
set -euo pipefail
set +x
umask 077
cd "$(dirname "$0")"
base=${BASE:-"$HOME/119-private"}
[[ "$base" = /* ]] || { echo "BASE must be absolute"; exit 2; }
py="$base/venv/bin/python"
[[ -x "$py" ]] || { echo "Run bash server4090.sh setup first"; exit 2; }
keys=$("$py" prepare_incheon.py --keys)
if [[ ${1:-} = --list ]]; then
  echo "71768 $keys"
  exit
fi
mkdir -p "$base/bin" "$base/downloads"
tool="$base/bin/aihubshell"
if [[ ! -s "$tool" ]]; then
  curl -fLsS --proto '=https' --proto-redir '=https' https://api.aihub.or.kr/api/aihubshell.do -o "$tool.tmp"
  chmod 700 "$tool.tmp"
  mv "$tool.tmp" "$tool"
fi
cd "$base/downloads"
if find . -type f -print -quit | grep -q .; then
  echo "downloads is not empty. Check existing files before starting a new download."
  exit 2
fi
read -r -s -p "AI Hub API key (71768): " token
echo
[[ -n "$token" ]] || exit 2
trap 'unset token' EXIT
"$tool" -mode d -datasetkey 71768 -filekey "$keys" -aihubapikey "$token"
unset token
echo "Run bash server4090.sh prepare or prepare-record from the bundle."
