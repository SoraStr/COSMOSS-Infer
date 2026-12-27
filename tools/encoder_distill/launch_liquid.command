#!/bin/zsh
set -eu
ROOT="${0:A:h}"
cd "$ROOT"
export HF_HUB_OFFLINE=1
if [[ -n "${LIQUID_PYTHON:-}" ]]; then
  py="$LIQUID_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  py="$ROOT/.venv/bin/python"
elif [[ -x "$HOME/Documents/ChatGPT/Moss/.venv/bin/python" ]]; then
  py="$HOME/Documents/ChatGPT/Moss/.venv/bin/python"
else
  py=python3
fi
if [[ $# -gt 0 ]]; then
  exec "$py" "$ROOT/liquid_run.py" "$@"
fi
print 'Liquid · 512 × 512 · 20 步 · 默认使用本机 MLX 模型'
read -r 'prompt?请输入一行提示词，回车开始生成图片：'
if [[ -z "$prompt" ]]; then exit 0; fi
file="outputs/$(date +%Y%m%d-%H%M%S)-${RANDOM}.png"
"$py" "$ROOT/liquid_run.py" "$prompt" --output "$file"
print "生成完毕，文件在 $ROOT/$file"
