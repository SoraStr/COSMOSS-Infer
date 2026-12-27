#!/bin/zsh
set -eu
ROOT="${0:A:h}"
cd "$ROOT"
if [[ ! -x ./Liquid-H6-MLX/launch_liquid.command ]]; then
  print '请将海报工具与解压后的 Liquid-H6-MLX 目录放在同一层。'
  exit 1
fi
print 'Liquid H6 · 单行中文海报 · 512 × 512 · 实验模板'
base="outputs/海报-$(date +%Y%m%d-%H%M%S)-${RANDOM}"
python3 "$ROOT/liquid_poster.py" --output "$base.json"
./Liquid-H6-MLX/launch_liquid.command --text-file "$ROOT/$base.json" -o "$ROOT/$base.png"
print "生成完毕，图片与原始提示保存在 $ROOT/outputs"
