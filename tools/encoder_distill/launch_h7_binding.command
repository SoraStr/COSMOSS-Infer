#!/bin/zsh
set -eu
ROOT="${0:A:h}"
cd "$ROOT"
if [[ ! -x ./Liquid-H6-MLX/launch_liquid.command ]]; then
  print '请将工具和解压后的 Liquid-H6-MLX 目录放在同一层。'
  exit 1
fi
print 'Liquid · 两组物品 · 白底俯拍 · 默认 512 × 512'
print '每组输入数量、颜色和名称。生成后请核对实际件数。'
base="outputs/组合-$(date +%Y%m%d-%H%M%S)-${RANDOM}"
python3 "$ROOT/liquid_binding.py" --output "$base.txt" "$@"
./Liquid-H6-MLX/launch_liquid.command --text-file "$ROOT/$base.txt" -o "$ROOT/$base.png"
print "原始提示和生成图位于 $ROOT/outputs"
