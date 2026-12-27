"""OPS-2.3 Colab ZIP 入口。在原运行时的独立 Python 进程中使用本包的固定脚本。"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description='OPS-2.3 · RTX PRO 6000 Blackwell')
    parser.add_argument('--profile', choices=('all','calibration','smoke'), default='all')
    parser.add_argument('--allow-liquid-code', action='store_true', required=True)
    parser.add_argument('--trust-pipeline', action='store_true', required=True)
    args = parser.parse_args()
    # 旧版按文件内容校验模型代码；不用 zipimport 直接导入，也不覆盖 /content 中的用户文件。
    with TemporaryDirectory(prefix='moss-ops23-') as folder:
        with ZipFile(sys.argv[0]) as z:
            for name in z.namelist():
                if name=='__main__.py':
                    continue
                if Path(name).name!=name or not (name.startswith('moss_') and name.endswith('.py')):
                    raise ValueError('启动包包含未预期的文件：'+name)
                with (Path(folder)/name).open('xb') as f:
                    f.write(z.read(name))
        sys.path.insert(0,folder)
        try:
            import moss_ops23
            print('OPS-2.3 · 检查 Blackwell、Drive 和上轮完整归档',flush=True)
            moss_ops23.run(profile=args.profile,allow_liquid_code=args.allow_liquid_code,
                           trust_pipeline=args.trust_pipeline)
        finally:
            sys.path.pop(0)


if __name__=='__main__':
    main()
