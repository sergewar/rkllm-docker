#!/usr/bin/env bash
# Cross-compile in a dedicated directory without modifying the vendor checkout.
set -euo pipefail
soc=${1:?expected rk3572 or rk3588}
case "$soc" in rk3572|rk3588) ;; *) exit 2 ;; esac
rev=7f8c7d848448fa14cf16ba359ca98405c8bb94b5
demo=MiniCPM_V_4.7_1B
mkdir "vision-$soc"
git -C "${ZOO:?set absolute Model Zoo path}" archive "$rev" build-linux.sh 3rdparty utils "examples/$demo" |
  tar -xf - -C "vision-$soc"
cd "vision-$soc"
export GCC_COMPILER=${GCC_COMPILER:-/usr/bin/aarch64-linux-gnu}
if [[ $soc == rk3572 ]]; then
  export DISABLE_RGA=ON
  python3 - <<'PY'
from pathlib import Path
p = Path('examples/MiniCPM_V_4.7_1B/cpp/main.cc')
s = p.read_text()
for old, new in [(r'assistant\n<think>\n";', r'assistant\n<think>\n\n</think>\n\n";'),
                 ('.repeat_penalty = 1.2f', '.repeat_penalty = 1.0f')]:
    if s.count(old) != 1:
        raise SystemExit(f'Unexpected Model Zoo template: {old}')
    s = s.replace(old, new)
p.write_text(s)
PY
fi
bash build-linux.sh -t "$soc" -a aarch64 -d "$demo"
