#!/bin/zsh
set -eu
ROOT="${0:A:h}"
cd "$ROOT"
if [[ ! -x ./Liquid-H6-MLX/launch_liquid.command ]]; then
  print '请将本工具和解压后的 Liquid-H6-MLX 目录放在同一层。'
  exit 1
fi
print 'Liquid · 双排白底俯拍 · 512 × 512'
print '每排 2 或 3 件物品。两排分别输入不同名称，生成后请核对数量及排位。'
base="outputs/分排-$(date +%Y%m%d-%H%M%S)-${RANDOM}"
python3 "$ROOT/liquid_rows.py" "$@" --output "$base.txt"
./Liquid-H6-MLX/launch_liquid.command --text-file "$ROOT/$base.txt" -o "$ROOT/$base.png"
print "提示和生成图已保存到 $ROOT/outputs"
