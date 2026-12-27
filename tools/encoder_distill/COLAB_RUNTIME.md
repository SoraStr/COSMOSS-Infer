# Colab 加速与历史复现

保留原笔记本与 GPU。仅网页重连时，先看终端是否还在运行。进程活着就继续观察。以下操作用于分配到新虚拟机后，或确认任务已经停止后。请先在原笔记本挂载 Google Drive，再到对应的 Colab 终端操作。无需全部运行，不会改动活动笔记本的内存。

## 新运行时准备

```bash
cd /content
d=/content/drive/MyDrive/moss-distill/runtime
echo "f37d1b14c18ebb2fa5df2d20fb626aebe392fd457d2246021727df274d7f6f38  $d/colab_runtime.py" | sha256sum -c - && python3 -u "$d/colab_runtime.py" setup
```

脚本先检查已安装的包。缺少时安装 causal-conv1d 1.7.0 和 flash-linear-attention[cuda] 0.6.2、fla-core 0.6.2，保留已有 Torch、Transformers、Triton 版本。机器符合 Linux x86_64、CPython 3.13、Torch 2.14.1+cu130、CUDA 13.0、SM80 且文件摘要正确时，优先复用 Drive 中已编译的卷积 wheel。否则走正常 pip 安装路径，可能需要编译。setup 会在新的 Python 进程实际运行两项 BF16 CUDA 运算，检查形状与有限值。出现 CUDA checks passed 后再启动新的实验进程。已有 Python 进程可能仍保留原来的导入结果。

## H12 新基线

```bash
d=/content/drive/MyDrive/moss-distill/runtime
p=H12-count-0fe23b5080.zip
echo "0fe23b5080b7fe83d324a870d0d01e2b4eaa3b73313f4cb9ae596e896a34a6c1  $d/$p" | sha256sum -c - &&
cp "$d/$p" "/content/$p" &&
python3 -u "/content/$p" --allow-liquid-code --trust-pipeline h12
```

首轮可能下载权重。版本、条件或环境改变可能产生新目录。相同签名会校验图像及噪声并跳过已完成的项。生成与评分在同一命令中，完成后取 /content/H12-count.zip。已有一份成功结果时无需再执行。当前流程通过终端运行，不驻留后台监听断线。

## H11 严格复现

```bash
d=/content/drive/MyDrive/moss-distill/runtime
python3 -u "$d/colab_runtime.py" replay --package "$d/H11-execution-0621f481dc.zip"
```

只对这个子进程屏蔽两个可选库，保持已安装状态，以原计算路径核验 H9 和 H10 的全部指纹。H11 已完成，正常开发不需要重跑。换卡或底层算子变化仍可能使历史校验失败。保留校验，排查差异或单独建立新对照。不能把旧哈希替换成实测哈希。

有完整 Hugging Face 本地权重缓存时，可以把上一条中的 replay 改为 compare，单独测教师的 64 条编码。compare 禁止下载模型，运行前检查依赖，按顺序启动四个进程，包含一次首轮与三次热测。输出带哈希的 JSON。时间包括已分词输入的模型前向、回传和验证，排除模型加载、分词和成图。单机实测保留在证据包中。
