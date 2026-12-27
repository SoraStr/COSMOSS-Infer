"""只读恢复已归档的 H1-A 与 H2-E，不调用 Notebook 的安装、数据准备或训练入口。"""
from __future__ import annotations

from importlib import metadata
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import moss_downstream as gd
import moss_fusion as mf
import moss_mix as mix
import moss_h1a as h1
import moss_h2_train as h2
import moss_ops22 as ops


ROOT = '/content/drive/MyDrive/moss-distill'
H1 = 'aa078b3374dcb1cf9a87'
H2 = 'b9faa4f9aba53625121a'
GEN = '1eaa4752300edd3464c4'
OPS1 = 'd8ece6a45ba8cc488451'
OPS2 = '5a2ba97750e9512eb5da'
OPS21 = '941aec13878fad11c57a'
ARM = 'H2-E'


def _same(ok,what):
    if not ok:
        raise ValueError(f'{what} 与原实验不一致；未修改历史数据')


def _files(root):
    root = Path(root)
    first = root/h1.VERSION/H1
    second = first/h2.VERSION/H2
    exp = root/'c1ca08cdd093dacd01a8'/gd.VERSION/GEN
    ops2 = second/ops.p.VERSION/OPS2
    source = ops2/'OPS-2-Fast-with-DiT.zip'
    if not source.is_file():
        source = ops2/'OPS-2-with-DiT.zip'
    paths = dict(h1_config=first/'run.json',h1_dev=first/'dev.json',h1_weights=first/'best.safetensors',
                 h2_config=second/'config.json',h2_dev=second/ARM/'dev.json',h2_weights=second/ARM/'best.safetensors',
                 generator=exp/'manifest.json',negative=exp/'conditions'/'empty-G0.safetensors',
                 one=second/ops.p.d.VERSION/OPS1/'OPS-1-with-DiT.zip',two=source,
                 previous=second/ops.design.old.VERSION/OPS21/'OPS-2.1-probes.zip')
    missing = [str(path.relative_to(root)) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('先确认挂载原 Drive，以下文件缺失：\n'+'\n'.join(missing))
    return SimpleNamespace(**paths)


class FrozenH1:
    # 沿用原始六层 E1 和密集头。此对象有意不提供 train/extract/test 等可写入口。
    _fresh = h1.Study._fresh
    _best = h1.Study._best

    def __init__(self,ctx,files,config):
        self.ctx,self.cfg = ctx,config
        self.root,self.weights = files.h1_config.parent,files.h1_weights
        self.cache = SimpleNamespace(key=config['features'])


class FrozenH2:
    _read = h2.Study._read

    def __init__(self,ctx,files,h1_cfg,h2_cfg):
        self.ctx,self.cfg = ctx,h2_cfg
        self.root = files.h2_config.parent
        self.run_h1 = FrozenH1(ctx,files,h1_cfg)

    def best(self,arm):
        if arm!=ARM:
            raise ValueError('此恢复包仅加载 OPS-2.2 使用的 H2-E')
        return h2.Study.best(self,arm)


def history(root,ctx):
    """校验历史源清单，跨卡只比较内容，不能把旧 GPU 写进当前执行环境。"""
    f = _files(root)
    first,second,gen = map(gd._read,(f.h1_config,f.h2_config,f.generator))
    cfg,trained = first['config'],second['config']
    h1dev = gd._read(f.h1_dev)
    _same(ctx.signature(cfg)==H1==h1dev['config'] and cfg['version']==h1.VERSION,'H1-A 配置')
    _same(ctx.signature(first['features'])==cfg['features'] and cfg['adapter']['label']=='E1-scalar'
          and cfg['adapter']['head']['variant']=='dense' and tuple(cfg['adapter']['layers'])==mf.TAPS,'E1 特征与头')
    _same(ctx.signature(trained)==H2 and trained['base']==H1 and trained['version']==h2.VERSION
          and ctx.signature(second['features'])==trained['features'],'H2 配置')
    _same(gd._digest(f.h1_weights)==h1dev['weights']==trained['base_digest'],'H1-A 权重')
    _same(ctx.signature(gen)==GEN and gen['revision']==gd.REVISION and gen['pipeline_sha256']==gd.PIPELINE_SHA256
          and gen['settings']==gd.SETTINGS and gen['weights']['G1']['sha256']==cfg['g1'],'历史生成器')
    for name in ('teacher','student'):
        model = gen[name]
        _same(ctx.model_spec(model['name'])==model==first['features'][name]==second['features'][name],name+' 版本')
    _same((ctx.PREFIX,ctx.SUFFIX,ctx.MAX_TOKENS,ctx.FEATURE_VERSION)==(
        first['features']['prefix'],first['features']['suffix'],gen['limits'],gen['feature_version']),'原提示模板')
    study = FrozenH2(ctx,f,cfg,trained)
    dev = study._read(ARM)
    _same(dev['completed']==20 and dev['best_epoch']==18 and dev['params']==5022603,'H2-E 检查点')
    # 旧生成器 ID 只标识历史输入，不构造一个冒充 A100 的活跃 Experiment。
    with ZipFile(f.one) as z:
        original = json.loads(z.read('manifest.json'))
        run = json.loads(z.read('result.json'))
        one_detail = ops.parent._sha(z.read('detail.csv'))
    _same(ctx.signature(original)==OPS1==run['run'] and run['dit_requested'] and original['training']==H2
          and original['generator']==GEN and original['cache']['source']==cfg['features']
          and original['training_code']==trained['code'] and original['protocol']==ops.p.d.PROTOCOL,'OPS-1')
    _same(all(dev[k]==v for k,v in original['checkpoints'][ARM].items()),'OPS-1 的 H2-E 权重')
    _same(original['checkpoints']['H2-0']['weights']==h1dev['weights'],'OPS-1 的 H1-A 权重')
    for mods,code in [((h2,h2.h2,h2.cache,h2.response),trained['code']),
                      ((ops.parent.ops,ops.p.d,ops.parent.ops.scores,ops.parent.ops.trace,gd,ops.hc,mf),original['code'])]:
        _same(sorted(gd._digest(Path(m.__file__)) for m in mods)==sorted(code.values()),'冻结代码摘要')
    previous = ops.old._source(f.two,ctx)
    m,t = previous.manifest,previous.trajectory
    _same(previous.run==OPS2 and m['source']==OPS1 and m['anchors']==one_detail and m['generator']==GEN
          and m['study']==H2 and m['checkpoint']==original['checkpoints'][ARM]
          and m['cache']==ctx.signature(original['cache']) and m['masks']==original['masks']
          and previous.prompts==original['prompts'] and previous.cubes==original['cubes'],'OPS-2 关联')
    _same(gd._digest(f.negative)==t['negative'] and gen['noise_digest']==t['noise'] and
          gen['timesteps']==t['timesteps'] and gen['sigmas']==t['sigmas'],'空负向、原噪声和时间步')
    with ZipFile(f.previous) as z:
        doc = json.loads(z.read('manifest.json'))
    _same(ctx.signature(doc)==OPS21 and doc['source']==OPS2 and doc['ops1']==OPS1 and doc['detail']==previous.detail
          and doc['checkpoint']==m['checkpoint'] and doc['grid']==m['cache'] and doc['trajectory']==t
          and doc['cases']==ops.design.old.cases() and doc['protocol']==ops.design.old.PROTOCOL,'OPS-2.1 关联')
    for module in (ops.old,ops.old.audit,ops.old.probe):
        path = Path(module.__file__)
        _same(doc['code'][path.name]==gd._digest(path),path.name)
    ref = SimpleNamespace(ctx=ctx,root=f.previous.parent,spec=doc)
    historical,digest = ops._reference(ref,f.previous)
    return SimpleNamespace(ctx=ctx,study=study,root=Path(root),files=f,gen=gen,ops1=original,
                           prior=previous,history=historical,digest=digest)


def environment(ctx):
    torch = ctx.torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('需要支持原生 BF16 的 Colab CUDA GPU')
    return dict(gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                python=sys.version.split()[0],cuda=str(torch.version.cuda),torch=str(torch.__version__),
                **{p:metadata.version(p) for p in ('transformers','diffusers','safetensors','tokenizers','accelerate','numpy','pandas')})


def prepare(root=ROOT):
    """只导入依赖、读 Drive 配置与权重，不请求远端模型，不运行训练单元。"""
    import moss_ops22_cell as cell
    ctx = SimpleNamespace(**{k:getattr(cell,k) for k in (
        'PREFIX','SUFFIX','MAX_TOKENS','FEATURE_VERSION','DEVICE','MODELS','torch','tqdm',
        'signature','record','atomic','dump_tensors','load_file','token_links','tokenize','moss_text',
        'model_spec','load_encoder','load_tokenizer','encode_row','resample')})
    ctx.Adapter = lambda cfg:mix._model(cfg,cell.Adapter)
    env = environment(ctx)
    restored = history(root,ctx)
    restored.runtime = env
    if env['torch']!=restored.gen['torch'] or env['diffusers']!=restored.gen['diffusers']:
        raise RuntimeError('PyTorch 或 Diffusers 与基线不一致，未安装或更改任何依赖')
    # 小头实际严格加载一次，提早发现 state_dict 不兼容，不加载任何骨干。
    with gd._stage(ctx.torch):
        model,_ = restored.study.best(ARM)
        del model
    print('Drive 核验通过：H1-A、H2-E 第 18 轮、OPS-1/2/2.1、空负向及 684 条历史参照。')
    print('旧环境：',restored.gen['gpu'],'Transformers',restored.gen['transformers'])
    print('新环境：',env['gpu'],'Transformers',env['transformers'],
          '可用显存 %.2f GiB' % (ctx.torch.cuda.mem_get_info()[0]/2**30),flush=True)
    return restored


def activate(restored, *, allow_liquid_code,trust_pipeline):
    if not (allow_liquid_code and trust_pipeline):
        raise PermissionError('请确认固定版 Liquid 模型代码与 MOSS 管线的执行许可')
    import moss_ops22_cell as cell
    cell.ALLOW_LIQUID_CODE = True
    ctx,run = restored.ctx,restored.study.run_h1
    if hasattr(run,'exp'):
        return run.exp
    api = gd._pipeline()
    gd._parity(ctx.torch,api)
    grid = ctx.load_tokenizer('teacher')
    run.cache.tokenizer = ctx.load_tokenizer(ops.hc.STUDENT)
    # root 只指向原空负向的读取位置；实际测量不通过这个对象保存文件。
    spec = dict(restored.gen,**{k:restored.runtime[k] for k in ('gpu','torch','diffusers','transformers')})
    exp = SimpleNamespace(api=api,grid=grid,mf=mf,ctx=ctx,root=restored.files.generator.parent,manifest=spec)
    gd._schedule(exp)
    run.exp = exp
    return exp
