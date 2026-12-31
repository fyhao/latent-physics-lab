# %%
# 0053 | Hardware and pinned, public, original MiniMax-H3 weights. No model uploads.
import os,sys,subprocess,json,shutil,time,gc,hashlib,psutil,importlib.metadata as md
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HUB_DOWNLOAD_TIMEOUT='180',HF_HUB_DISABLE_XET='1')
import torch
hw=dict(gpu=torch.cuda.get_device_name(),vram_GiB=round(torch.cuda.get_device_properties(0).total_memory/2**30,2),ram_GiB=round(psutil.virtual_memory().total/2**30,2),disk_free_GiB=round(shutil.disk_usage('/content').free/2**30,2),cuda=torch.version.cuda,torch=torch.__version__)
print('RUNTIME',hw,flush=True)
assert hw['disk_free_GiB']+sum(f.stat().st_size for f in Path('/content/h3_native').glob('*/*.safetensors'))/2**30>124 and hw['vram_GiB']>20 and hw['ram_GiB']>=50
subprocess.run([sys.executable,'-m','pip','install','-q','diffusers==0.44.0','transformers==5.24.1','accelerate','safetensors','imageio-ffmpeg'],check=True)
from huggingface_hub import snapshot_download
REPO='MiniMaxAI/MiniMax-H3'; REV='12253298adb81e36757eabebb81d2ba1c0cc70cc'
base=Path('/content/h3_native');base.mkdir(exist_ok=True)
def fetch(parts,n=5):
    return snapshot_download(REPO,revision=REV,token=False,allow_patterns=parts,max_workers=n,local_dir=str(base))
small=['text_encoder/*.json','tokenizer/*','transformer/*.json','vae/*.json','scheduler/*.json','model_index.json']
if not all((base/d/'config.json').exists() for d in ['vae','transformer','text_encoder']):fetch(small)
index=lambda sub:json.loads(next((base/sub).glob('*.index.json')).read_text())['weight_map']
tx=index('text_encoder');dt=index('transformer')
tfiles=sorted(set(v for k,v in tx.items() if 'embed_tokens' in k or any(k.startswith('model.language_model.layers.'+str(j)+'.') for j in range(50))))
print('PIN',REV,'shards',len(tfiles),len(set(dt.values())),flush=True)
# Sequential disk writes. A single large response at a time per worker, bounded retries and content checks.
from huggingface_hub import HfApi,hf_hub_url
import requests
model_files={f.rfilename:f for f in HfApi().model_info(REPO,revision=REV,files_metadata=True,token=False).siblings}
logbook={}
def stagefile(sub,key):
    k=sub+'/'+key;path=base/k;info=model_files[k];length=info.size
    digest=info.lfs.sha256 if info.lfs else None
    if path.is_file() and path.stat().st_size==length:
        logbook[k]='snapshot cache, size verified';return
    partial=path.with_suffix('.linear')
    for attempt in range(6):
        try:
            h=hashlib.sha256()
            with requests.get(hf_hub_url(REPO,k,revision=REV),stream=True,timeout=(15,100)) as resp:
                if resp.status_code!=200:raise ValueError(resp.status_code)
                with open(partial,'wb') as out:
                    for block in resp.iter_content(4*1024**2):
                        out.write(block);h.update(block)
            if partial.stat().st_size!=length or (digest and h.hexdigest()!=digest):raise ValueError('size/hash')
            partial.replace(path);logbook[k]=h.hexdigest();return
        except Exception as e:
            logbook[k]='retry %d %s'%(attempt,type(e).__name__);time.sleep(2+attempt)
    raise RuntimeError('incomplete '+k)
workers=ThreadPoolExecutor(max_workers=3);pool=ThreadPoolExecutor(max_workers=3)
def group(sub,keys):
    tasks=[workers.submit(stagefile,sub,key) for key in keys]
    for task in tasks:task.result()
ft=pool.submit(group,'text_encoder',tfiles)
fv=pool.submit(group,'vae',sorted(set(index('vae').values())))
fd=pool.submit(group,'transformer',sorted(set(dt.values())))
def progress():
    for name,task in [('text_encoder',ft),('transformer',fd),('vae',fv)]:
        print(name,'ready' if task.done() and not task.exception() else ('downloading' if not task.done() else type(task.exception()).__name__),len(list((base/name).glob('*.safetensors'))))
    print('Disk used GiB',round(shutil.disk_usage('/content').used/2**30,2))
progress()

# %%
# Recover the previous experiment without executing any historical notebook.
parent=Path('/content/cradle0053')
parent.mkdir(exist_ok=True)
checks={'H3_input.pt': '6551abc03591d98b9dd7a2c65c91c312b63df2ecb41840b9d7154b1c96a98815', 'H3_predictions.pt': 'b5cfe2c41289742332b20450d4ad2ed55e4d27940c99a20b0cb1d4160615f5ee', 'prefix_denoiser.pt': '931b1ee64729677ca276443d8920f652d23600b507f70e472114e78036503dc2', 'task_0018_episode_0001.mp4': '3952b6c20d9c1c45ec5b124041448983230e856d05fa9954502bdc11fdeb5d60'}
inputs=list(checks)
for filename in inputs:
    response=requests.get('https://raw.githubusercontent.com/fyhao/latent-physics-lab/v0.1.0/inputs/'+filename,timeout=120)
    response.raise_for_status()
    assert hashlib.sha256(response.content).hexdigest()==checks[filename]
    (parent/filename).write_bytes(response.content)
for filename in inputs:assert hashlib.sha256((parent/filename).read_bytes()).hexdigest()==checks[filename],filename
run=parent/time.strftime('Official_H3_DiT_%Y%m%d_%H%M%S');run.mkdir(exist_ok=False)
def dump(name,value): (run/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str))
dump('runtime.json',dict(hw=hw,revision=REV,model=REPO,inputs={n:checks[n] for n in inputs},versions={n:md.version(n) for n in ['transformers','diffusers','accelerate','huggingface-hub','safetensors']}))
import numpy as np,cv2,pandas as pd
saved=torch.load(parent/'H3_predictions.pt',map_location='cpu',weights_only=True)
origin=torch.load(parent/'H3_input.pt',map_location='cpu',weights_only=True)
Z=saved['samples']['off'];M=saved['mask'];K=len(origin['context'])
assert torch.equal(Z,origin['guide']) and torch.equal(Z[:K],origin['context'])
print('FROZEN',Z.shape,M.shape,K,run)
print('VERSIONS',json.loads((run/'runtime.json').read_text())['versions'])
print('DIT CONFIG',(base/'transformer/config.json').read_text());progress()

# %%
# Check the exact implementation before dispatch. No external Python model code.
import inspect, gc
from safetensors import safe_open
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device as place
from diffusers import MiniMaxH3Transformer3DModel as DiT,AutoencoderKLMiniMaxH3 as VAE
from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents as pack, MiniMaxH3PrepareLayoutStep as Layout, MiniMaxH3SetTimestepsStep as TPlan, audio_latent_num_frames as af
from transformers import AutoConfig,AutoTokenizer
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
print('layout',inspect.signature(Layout.build_packed_sequence),inspect.signature(TPlan.build_row_timesteps))
print('qwen',inspect.signature(Qwen3VLTextModel.forward))
print('shards',tfiles, 'sample',list(tx)[:3]);print('vae keys',list(json.loads((base/'vae/config.json').read_text())))
print('transformer',inspect.signature(DiT.forward));progress()

# %%
# Weight placement and per-layer offload. On low RAM hardware only, use INT8 storage for offloaded matrices.
low=hw['vram_GiB']<36
cast16=torch.float16 if torch.cuda.get_device_capability()[0]<8 else torch.bfloat16
Rtext=29 if not low else 14
Rdit=24 if not low else 11
compress=low and hw['ram_GiB']<69
print('Configuration',Rtext,Rdit,cast16,compress)
import collections,contextlib,traceback,torch.nn as nn
class LayerDispatch:
    def __init__(self,layers,resident):
        self.handles=[];self.visits=collections.Counter();self.host_GiB=0.
        for i,block in enumerate(layers):
            if i<resident:continue
            cache=[(p,getattr(p,"_packed",p.data)) for p in block.parameters()];assert all(p.device.type=='cpu' for p,v in cache)
            self.host_GiB+=sum(t.numel()*t.element_size() for p,v in cache for t in (v if isinstance(v,tuple) else (v,)))/2**30
            def before(m,args,cache=cache,i=i):
                self.visits[i]+=1
                for p,v in cache:
                    if isinstance(v,tuple):p.data=v[0].cuda().to(cast16)*v[1].cuda().to(cast16)
                    else:p.data=v.to('cuda',non_blocking=True)
            def after(m,args,output,cache=cache):
                for p,v in cache:p.data=torch.empty(0,dtype=cast16) if isinstance(v,tuple) else v
            self.handles.extend([block.register_forward_pre_hook(before),block.register_forward_hook(after,always_call=True)])
    def close(self):
        for h in self.handles:h.remove()
        self.handles.clear()

def stage(net,sub,prefix,stem,resident):
    weights=index(sub);need={prefix+k:k for k in net.state_dict()};missing=set(need)-set(weights)
    assert not missing,list(missing)[:12]
    counts=collections.Counter();files=sorted(set(weights[k] for k in need))
    for i,file in enumerate(files):
        with safe_open(str(base/sub/file),framework='pt',device='cpu') as src:
            for k,n in need.items():
                if weights[k]!=file:continue
                dest='cuda' if not n.startswith(stem) or int(n[len(stem):].split('.')[0])<resident else 'cpu'
                value=src.get_tensor(k);counts[str(value.dtype)]+=value.numel()
                if dest=='cpu' and compress and sub=="transformer" and int(n[len(stem):].split(".")[0])>=32 and value.ndim==2 and value.numel()>=500000 and value.dtype in [torch.bfloat16,torch.half]:
                    a=value.cuda().float();scale=(a.abs().amax(1,keepdim=True)/127.).clamp_min(1e-7)
                    quant=(a/scale).round().clamp(-127,127).to(torch.int8).cpu()
                    place(net,n,'cpu',value=torch.empty_like(value,device='cpu'),dtype=cast16)
                    par=net.get_parameter(n);par.data=torch.empty(0,dtype=cast16);par._packed=(quant,scale.cpu());del a,scale,quant
                else:
                    if dest=='cpu':value=value.clone()
                    place(net,n,dest,value=value,dtype=cast16 if value.dtype==torch.bfloat16 else value.dtype)
                del value
        if i%4==0 or i==len(files)-1:print(sub,i+1,'/',len(files),round(torch.cuda.memory_allocated()/2**30,2),'GiB GPU',flush=True)
    for n,b in list(net.named_buffers()):
        assert not b.is_meta,n
        if b.device.type!='cuda':place(net,n,'cuda',value=b,dtype=b.dtype)
    assert not any(p.is_meta for p in net.parameters())
    net.eval().requires_grad_(False);return dict(counts)

def cleanup():gc.collect();torch.cuda.empty_cache()
print('SPLIT LOADER READY');progress()

# %%
# Text-only official conditioner. Stop immediately after layer 49, before terminal RMSNorm.
# No count of outgoing balls, no impact time, no evaluation annotations in this prompt.
prompt='Fixed camera live-action close-up of a Newton’s cradle. Five reflective polished chrome spheres suspended by thin threads above a glossy black base on a wooden tabletop. Two balls approach from the left. Keep the metal reflections sharp, motion continuous and the upright posts stationary. No camera movement.'
@torch.inference_mode()
def encode_description():
    ft.result()
    cfg=AutoConfig.from_pretrained(str(base/'text_encoder'),local_files_only=True).text_config
    cfg.num_hidden_layers=50;cfg._attn_implementation='sdpa'
    tok=AutoTokenizer.from_pretrained(str(base/'tokenizer'),local_files_only=True)
    ids=tok(prompt,add_special_tokens=False,return_tensors='pt').input_ids.cuda()
    with init_empty_weights(include_buffers=False):lm=Qwen3VLTextModel(cfg)
    lm.norm=nn.Identity()
    tc=stage(lm,'text_encoder','model.language_model.','layers.',Rtext)
    hooks=LayerDispatch(lm.layers,Rtext)
    try:
        emb=lm(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True).last_hidden_state.cpu().clone()
        assert emb.shape[-1]==5120 and torch.isfinite(emb).all() and len(hooks.visits)==50-Rtext
        print('QWEN',emb.shape,emb.dtype,float(emb.float().std()),'offloaded',len(hooks.visits),tc,flush=True)
        dump('text.json',dict(prompt=prompt,input_ids=ids.tolist(),layer=50,pre_norm=True,weight_counts=tc,host_layers=len(hooks.visits)))
        torch.save(emb,run/'prompt_h50.pt');return emb
    finally:hooks.close()
progress();print('Text stage pending completion of 11 shards',flush=True)
E=encode_description();cleanup();progress()

# %%
# Official H3-33B transformer, quantize selected host weights when hardware requires it.
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep
progress();fd.result();cleanup()
with init_empty_weights(include_buffers=False):dit=DiT.from_config(DiT.load_config(str(base/'transformer')))
weights_count=stage(dit,'transformer','','transformer_blocks.',Rdit)
dispatch=LayerDispatch(dit.transformer_blocks,Rdit)
assert len(dit.transformer_blocks)==50 and sum(weights_count.values())>32_000_000_000
print('NATIVE DIT',weights_count,'host GiB',round(dispatch.host_GiB,3),'free GPU GiB',round(torch.cuda.mem_get_info()[0]/2**30,3),flush=True)
print('MODULE DTYPES',{n:str(next(getattr(dit,n).parameters()).dtype) for n in ['proj_in','time_embedder','proj_out','context_embedder']})
dump('weights.json',dict(name=REPO,revision=REV,component='transformer',shards=sorted(set(dt.values())),counts=weights_count,blocks=len(dit.transformer_blocks),host_GiB=dispatch.host_GiB,resident_layers=Rdit,quantized=compress,packed=[n for n,p in dit.named_parameters() if hasattr(p,'_packed')],int8='symmetric per output channel, host matrices >=500k in layers 32-49'))

# %%
# Matched local H3 flow experiment. Primary 0.28 noise / clean ratio. Secondary lower strength 0.10.
# Use the native t2va transformer and its 24fps positional clock without generating audio files.
# This is a short-clip custom inference loop with an exact clean prefix and mask anchors.
seeds=[53,54,55];nstep=8
vae_cfg=json.loads((base/'vae/config.json').read_text())
mu=torch.tensor(vae_cfg['latents_mean']).reshape(1,24,1,1);sd=torch.tensor(vae_cfg['latents_std']).reshape_as(mu)
assert (sd>0).all() and tuple(Z.shape)==(12,24,18,30)
shape=(1,2,2)
def to_rows(z):return pack(z.permute(1,0,2,3)[None],shape)
def from_rows(v):return v.reshape(12,9,15,24,2,2).permute(0,3,1,4,2,5).reshape_as(Z)
white=(Z-mu)/sd;assert torch.equal(white,from_rows(to_rows(white)))
g=to_rows(white).cuda().float()[None];mask5=torch.cat([torch.zeros_like(Z[:K,:1]),M])
mask=to_rows(mask5.expand_as(Z)).cuda()[None];assert (mask[:,:K*135]==0).all()
noise=torch.stack([to_rows(torch.cat([torch.zeros_like(Z[:K]),torch.randn(Z[K:].shape,generator=torch.Generator().manual_seed(seed))])) for seed in seeds]).cuda()
seq=E.shape[1];num_audio=af(39)
pos,tags,vi,ai,ti,_,_=Layout.build_packed_sequence(torch.ones(seq,dtype=torch.long),12,18,30,num_audio,shape,2,2,0)
layout={k:v.cuda() for k,v in zip(['position_ids','token_tags','video_indices','audio_indices','text_indices'],[pos,tags,vi,ai,ti])}
assert len(vi)==g.shape[1];quiet=torch.zeros((len(seeds),len(ai),dit.config.audio_in_channels),device='cuda')
embeds=E.cuda().expand(len(seeds),-1,-1).contiguous();where_raw=(mask[0].amax(-1).cpu()==0)
print('TOKENS',len(vi),len(ai),seq,'untouched',int(where_raw.sum()),'mask',float(mask.mean()),flush=True)
@torch.inference_mode()
def original_dit(ratio):
    # Match initial noise-to-signal ratio under H3's interpolation. Use the same soft ROI as the small model.
    # Use the native shifted video time grid (shift 12) restricted to the low-noise tail.
    def sigma(s):return 12*s/(1+11*s)
    grid=sigma(np.linspace(ratio/(12+ratio),0,nstep+1))
    x=g+mask*float(grid[0])*(noise-g);trace=[];start=time.monotonic()
    for step,(s,ns) in enumerate(zip(grid,grid[1:])):
        # Freeze joint audio at a neutral normalized condition, discard the audio head.
        ts,ix=TPlan.build_row_timesteps(vi,ai,K*135,len(ai),seq,1-float(s),.999,.999,.999)
        ix[vi[where_raw]]=int(torch.argmin((ts-.999).abs()))
        v,_=dit(hidden_states=x,audio_hidden_states=quiet,encoder_hidden_states=embeds,timestep=ts.cuda(),timestep_indices=ix.cuda(),**layout,return_dict=False)
        assert torch.isfinite(v).all();tmp=x+float(s-ns)*v.float()
        x=g+mask*(tmp-g)
        assert torch.equal(x[0][mask[0]==0],g[0][mask[0]==0])
        row=dict(step=step+1,sigma=float(s),next_sigma=float(ns),velocity_rms=float(v.float().square().mean().sqrt()),delta=float((x-g).abs().mean()),outside_max=float(((x-g)*(mask==0)).abs().max()),seconds=round(time.monotonic()-start,3))
        trace.append(row);print('FLOW',ratio,row,flush=True)
    result={}
    for seed,item in zip(seeds,x.cpu()):
        zout=torch.where(mask5>0,from_rows(item)*sd+mu,Z)
        assert torch.equal(zout[:K],Z[:K]) and torch.isfinite(zout).all()
        result['dit%02d_%d'%(round(ratio*100),seed)]=zout
    tag='ratio_%02d'%round(100*ratio);dump(tag+'.json',trace);torch.save(result,run/(tag+'.pt'))
    return result
candidates=original_dit(.28);print('PRIMARY OK',list(candidates),flush=True)

# %%
# Separate sensitivity run, same noise realizations. Keep the prespecified primary even if weaker.
candidates.update(original_dit(.10))
assert len(dispatch.visits)==50-Rdit and min(dispatch.visits.values())>=16
print('PASS',len(dispatch.visits),'CPU layers, visits',set(dispatch.visits.values()),'peak GPU',torch.cuda.max_memory_allocated()/2**30)
dump('dispatch.json',dict(counts=dict(dispatch.visits),peak_GiB=torch.cuda.max_memory_allocated()/2**30))
dispatch.close();del dispatch,dit;cleanup();print('free GiB',torch.cuda.mem_get_info()[0]/2**30)

# %%
# Matched reference arms. Restore the prefix-only convolutional score network and rerun three seeds.
ck=torch.load(parent/'prefix_denoiser.pt',map_location='cpu',weights_only=True)
class LocalH3Score(nn.Module):
    def __init__(self,C):
        super().__init__();self.embed=nn.Conv2d(C*3+1,96,1)
        self.res=nn.ModuleList([nn.Sequential(nn.GroupNorm(8,96),nn.SiLU(),nn.Conv2d(96,96,3,padding=1),nn.GroupNorm(8,96),nn.SiLU(),nn.Conv2d(96,96,1)) for _ in range(3)])
        self.out=nn.Conv2d(96,C,1)
    def forward(self,x,s,near,ref):
        h=self.embed(torch.cat((x,near,ref,s.expand_as(x[:,:1])),1))
        for block in self.res:h=h+block(h)
        return self.out(h)
small_net=LocalH3Score(24);small_net.load_state_dict(ck['state']);small_net.cuda().eval()
@torch.no_grad()
def small_sample(seed):
    guide=((Z[K:]-ck['mu'])/ck['std']).cuda();m=M.cuda();ref=saved['reference'].cuda()
    eps0=torch.randn(guide.shape,generator=torch.Generator().manual_seed(seed)).cuda();z=guide+m*eps0*.28
    steps=np.linspace(.28,0,9)
    for a,b in zip(steps,steps[1:]):
        near=.5*(torch.cat([guide[:1],z[:-1]])+torch.cat([z[1:],guide[-1:]]))
        eps=small_net(z,torch.full_like(z[:,:1,:1,:1],float(a)),near,ref)
        proposal=z-float(a-b)*eps;z=guide+m*(proposal-guide)
    return torch.cat([Z[:K],torch.where(M>0,z.cpu()*ck['std']+ck['mu'],Z[K:])])
trials={'off':Z,**{f'on_{s}':small_sample(s) for s in seeds},**candidates}
trial_info={}
for name,z in trials.items():
    outside=float(((z-Z)*(mask5==0)).abs().max());assert outside==0 and torch.isfinite(z).all()
    trial_info[name]=dict(outside=outside,change=float((z-Z).abs().mean()),prior_maxdiff=float((z-saved['samples'][name]).abs().max()) if name in saved['samples'] else None)
print(trial_info);dump('latents.json',trial_info);torch.save(dict(samples=trials,mask=mask5),run/'matched_H3_latents.pt')
dump('weight_checks.json',logbook)

# %%
# Shared MiniMax-H3 decoder. One sample at a time, the same BF16 / FP32 policy for every arm.
fv.result();cleanup();folder=base/'vae'
with init_empty_weights(include_buffers=False):dec=VAE.from_config(VAE.load_config(str(folder)))
dmap=index('vae');wanted=[n for n in dmap if n.startswith(('decoder','post_quant_conv'))]
for filename in sorted(set(dmap[n] for n in wanted)):
    with safe_open(str(folder/filename),framework='pt',device='cpu') as src:
        for n in wanted:
            if dmap[n]!=filename:continue
            precision=torch.float32 if any(t in n for t in ('norm','scale','proj_in','post_quant_conv')) else cast16
            place(dec,n,'cuda',value=src.get_tensor(n),dtype=precision)
for n,b in list(dec.named_buffers()):
    if n.startswith(('decoder','post_quant_conv')):place(dec,n,'cuda',value=b,dtype=b.dtype)
dec.eval().requires_grad_(False)
@torch.inference_mode()
def decode_native(z):
    raw=dec.decode(z.permute(1,0,2,3)[None].to('cuda')).sample.float()
    assert torch.isfinite(raw).all()
    avg=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1,1)
    scale=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1,1)
    rgb=((raw*scale+avg).clamp(0,1)*255).round()[0].permute(1,2,3,0).byte().cpu().numpy()
    assert rgb.shape==(39,288,480,3)
    return rgb[22:]
print('Ready to decode',len(wanted),'tensors',flush=True)
videos={};decode_info={}
for name,z in trials.items():
    t0=time.monotonic();rgb=decode_native(z);videos[name]=rgb;np.save(run/(name+'.npy'),rgb)
    old=parent/(name+'.npy');delta=float(np.abs(rgb.astype(float)-np.load(old)).mean()) if old.is_file() else None
    decode_info[name]=dict(seconds=round(time.monotonic()-t0,2),mae_vs_previous_rgb=delta,shape=rgb.shape,precision='BF16 + FP32')
    print(name,decode_info[name],flush=True);dump('decode.json',decode_info)
assert len(videos)==10
print('ALL DECODED')

# %%
# Score frozen RGB and export silent comparisons. Verify the two project scripts before importing.
import runpy
(run/'score0053.py').write_text('"""Same-input Physics-IQ 0053 audit. Call score0053(parent, run, videos) after freezing RGB."""\nfrom pathlib import Path\nimport hashlib\nimport json\n\nimport cv2\nimport numpy as np\nimport pandas as pd\nfrom scipy.optimize import linear_sum_assignment\nfrom scipy.spatial.distance import cdist\nfrom skimage.metrics import structural_similarity\n\n\ndef score0053(parent, run, videos):\n    parent, run = Path(parent), Path(run)\n    run.mkdir(parents=True, exist_ok=True)\n    assert \'off\' in videos and \'real\' not in videos\n    assert all(v.shape == (17,288,480,3) and v.dtype == np.uint8 for v in videos.values())\n    file = parent / \'task_0018_episode_0001.mp4\'\n    digest = hashlib.sha256(file.read_bytes()).hexdigest()\n    assert digest == \'3952b6c20d9c1c45ec5b124041448983230e856d05fa9954502bdc11fdeb5d60\'\n    cap = cv2.VideoCapture(str(file))\n    assert cap.get(5) == 30\n    frames = []\n    for i in range(107):\n        ok, bgr = cap.read()\n        assert ok\n        frames.append(cv2.resize(bgr,(960,540),interpolation=cv2.INTER_AREA)[80:464,160:800,::-1].copy())\n    cap.release()\n    ref = np.stack([cv2.resize(f,(480,288),interpolation=cv2.INTER_AREA) for f in frames[90:107]])\n    streams = {\'real\':ref, **videos}\n    def gray(x):\n        return cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype(\'float32\')\n    def expand(seq):\n        return np.stack([cv2.resize(f,(640,384),interpolation=cv2.INTER_CUBIC) for f in seq])\n    real = expand(ref)\n    # Frozen manual image-plane readings in the previous experiment. No model access.\n    labels = np.array([[209,127,308,127],[276,118,376,117],[335,105,435,105],\n              [382,92,483,90],[413,80,515,77],[430,75,531,72],[426,78,528,74],\n              [405,84,507,82],[365,96,468,95],[313,110,415,109],[250,120,352,120],\n              [182,127,283,127]],float).reshape(-1,2,2)*.5+[272,220]\n    y,x = np.mgrid[:288,:480]\n    flat = np.max(np.ptp(ref.astype(\'int16\'),axis=0),axis=2)<=14\n    def erode(mask):\n        return cv2.erode(mask.astype(\'uint8\'),np.ones((5,5),\'uint8\')).astype(bool)\n    roi = (y>=156)&(y<245)&(x>=227)&(x<446)\n    bg = erode(flat & ((y<140)|(x>438)|(x<45)))\n    nearby = erode(flat & roi)\n    assert bg.sum()>1000 and nearby.any()\n    Y,X = np.mgrid[:384,:640]\n    right = (X>440)&(X<586)&(Y>222)&(Y<313)\n    pole = np.abs(X-(499-.052*Y))<9\n    post = pole & (Y>=222)&(Y<=313)\n    base = (X>=300)&(X<456)&(Y>=336)&(Y<384)\n    templ = gray(frames[75])[260:307,289:336]\n    templates = [cv2.blur(templ,(s,1)) for s in [1,11,21,29]]\n    def detect(rgb):\n        # Match the old suppression order, rounding, crop and bounds exactly.\n        g = gray(rgb)[208:328,299:614]\n        corr = np.max([cv2.matchTemplate(g,t,cv2.TM_CCOEFF_NORMED) for t in templates],axis=0)\n        picks = []\n        while corr.max()>.24:\n            v,u = np.unravel_index(corr.argmax(),corr.shape)\n            a,b = int(u+322),int(v+231)\n            if a>=333 and 241<=b<=295:\n                picks.append((a,b,round(float(corr[v,u]),3)))\n            corr[:,max(u-36,0):u+37] = -1\n        return sorted(picks)\n    def centroid(f,b,thr):\n        w = np.clip(np.abs(f.astype(float)-b).mean(2)-thr,0,65)*right\n        area = w.sum()\n        return np.array([(X*w).sum()/max(area,1),(Y*w).sum()/max(area,1),area])\n    metrics, tracks, byframe, motion, counts, sites = [], [], [], [], [], []\n    detected = {}\n    for tag,seq in streams.items():\n        group,_,seed = tag.partition(\'_\')\n        key = dict(tag=tag,group=group,seed=seed)\n        large = expand(seq)\n        detected[tag] = ds = [detect(f) for f in large]\n        for thr in [.32,.38,.44]:\n            ns = [sum(a>440 and c>=thr for a,b,c in det) for det in ds[4:9]]\n            counts.append(dict(**key,threshold=thr,frames_94_98=ns,median=int(np.median(ns))))\n        row = dict(**key,exit_count=counts[-2][\'median\'])\n        errs = np.abs(seq.astype(\'float32\')-ref)\n        for i,d in enumerate(errs):\n            e = np.abs(large[i].astype(float)-real[i])\n            byframe.append(dict(**key,frame=i+90,full_mae=d.mean(),bg_mae=d[bg].mean(),\n                local_bg_mae=d[nearby].mean(),right_mae=d[roi].mean(),post_mae=e[post].mean(),\n                base_mae=e[base].mean(),full_ssim=structural_similarity(seq[i],ref[i],data_range=255,channel_axis=2)))\n        row.update(pd.DataFrame(byframe[-17:]).mean(numeric_only=True).drop(\'frame\').to_dict())\n        fp = 0\n        for i,pair in enumerate(labels,1):\n            cand = np.array([(a,b,c) for a,b,c in ds[i] if c>=.38],float).reshape(-1,3)\n            dist = cdist(pair,cand[:,:2])\n            aa,bb = linear_sum_assignment(dist)\n            assign = {a:b for a,b in zip(aa,bb) if dist[a,b]<=24.25}\n            fp += len(cand)-len(assign)\n            refgray, predgray = gray(real[i]), gray(large[i])\n            for k,(gx,gy) in enumerate(pair):\n                px,py,ncc = cand[assign[k]] if k in assign else (np.nan,)*3\n                disk = ((X-gx)**2+(Y-gy)**2<22**2)&~pole\n                p,r = predgray[disk],refgray[disk]\n                over = abs(gx-(499-.052*gy)) < 24.25+9\n                tracks.append(dict(**key,frame=i+90,ball=[\'inner\',\'outer\'][k],ref_x=gx,ref_y=gy,\n                    behind_post=over,matched=k in assign,x=px,y=py,ncc=ncc,error=np.hypot(gx-px,gy-py),\n                    visible_pixels=len(p),ball_luma_mae=np.abs(p-r).mean(),\n                    highlight_mae=np.abs(np.maximum(p-170,0)-np.maximum(r-170,0)).mean(),\n                    p95_error=abs(np.percentile(p,95)-np.percentile(r,95)),\n                    bright_area_error=abs((p>170).mean()-(r>170).mean())))\n            for site,u in enumerate([312,361,409],3):\n                s = np.s_[267:300,u-16:u+17]\n                ratio = predgray[s].std()/max(gray(large[0])[s].std(),1.)\n                sites.append(dict(**key,frame=i+90,site=site,contrast_ratio=ratio))\n            for thr in [12,24,36]:\n                xx,yy,m = centroid(large[i],large[0].astype(float),thr)\n                rx,ry,rm = centroid(real[i],real[0].astype(float),thr)\n                motion.append(dict(**key,frame=i+90,threshold=thr,x=xx,y=yy,mass=m,ref_x=rx,ref_y=ry,\n                                   ref_mass=rm,error=np.hypot(xx-rx,yy-ry),signal_ratio=m/max(rm,1)))\n        loc = pd.DataFrame(tracks[-24:])\n        pairhit = loc.groupby(\'frame\').matched.all().to_numpy()\n        pairbehind = loc.groupby(\'frame\').behind_post.any().to_numpy()\n        row.update(matched=int(loc.matched.sum()),unmatched_detections=fp,ade=loc.error.mean(),\n                   ade_miss_penalty=loc.error.fillna(48.5).mean(),pair_frames=int(pairhit.sum()),\n                   pair_frames_behind=int((pairhit & pairbehind).sum()),pair_frames_clear=int((pairhit & ~pairbehind).sum()),\n                   pair_adjacent=int((pairhit[1:] & pairhit[:-1]).sum()))\n        for field in [\'highlight_mae\',\'ball_luma_mae\',\'p95_error\',\'bright_area_error\']:\n            row[field] = loc[field].mean()\n        for part,subset in [(\'occluded\',loc[loc.behind_post]),(\'clear\',loc[~loc.behind_post])]:\n            row[part+\'_hits\'] = int(subset.matched.sum())\n            row[part+\'_total\'] = len(subset)\n            row[part+\'_coverage\'] = subset.matched.mean()\n            row[part+\'_penalty_px\'] = subset.error.fillna(48.5).mean()\n        apex = pd.DataFrame(sites[-36:]).query(\'94<=frame<=98\').groupby(\'site\').contrast_ratio.median()\n        for thr in [.35,.50,.65]:\n            row[\'vacated_%02d\'%round(thr*100)] = int((apex<thr).sum())\n        mov = pd.DataFrame(motion[-36:]).query(\'93<=frame<=100\')\n        for thr in [12,24,36]:\n            row[\'motion_px_%d\'%thr] = mov[mov.threshold==thr].error.mean()\n        row[\'motion_px\'] = row[\'motion_px_24\']\n        row[\'signal_ratio\'] = mov[mov.threshold==24].signal_ratio.mean()\n        metrics.append(row)\n    # Compute a common-observation diagnostic separately from the full miss-penalized score.\n    trackdf = pd.DataFrame(tracks)\n    common = trackdf.pivot(index=[\'frame\',\'ball\'],columns=\'tag\',values=\'error\').dropna()\n    table = pd.DataFrame(metrics)\n    table[\'common_ade\'] = table.tag.map(common.mean())\n    table[\'n_common\'] = len(common)\n    groups = table.groupby(\'group\',sort=False).mean(numeric_only=True)\n    groups[\'runs\'] = table.groupby(\'group\').size()\n    ranges = table.groupby(\'group\',sort=False)[list(table.select_dtypes(\'number\'))].agg([\'min\',\'max\'])\n    ranges.columns = [\'_\'.join(c) for c in ranges.columns]\n    for name,part in [(\'per_run\',table),(\'summary\',groups.reset_index()),(\'ranges\',ranges.reset_index()),\n                      (\'trajectories\',trackdf),(\'frame_metrics\',byframe),(\'motion_centroid\',motion),\n                      (\'count_sensitivity\',counts),(\'stationary_sites\',sites)]:\n        pd.DataFrame(part).to_csv(run/(name+\'.csv\'),index=False,float_format=\'%.8g\')\n    (run/\'detections.json\').write_text(json.dumps(detected,indent=2))\n    (run/\'score_notes.md\').write_text(f"""# Physics-IQ Verified 0053 · center take 1\n\nOne recorded impact, 30 fps. SHA-256 `{digest}`. Conditioning ends at frame 89.\nFrames 90–106 supply the 480 × 288 RGB reference, from a 640 × 384 crop after resizing to 960 × 540.\nAll pixel errors use the 0–255 scale. The frozen static masks contain {bg.sum()} remote and {nearby.sum()} local pixels.\nGroup means and ranges describe seed variability on this one clip. They do not estimate generalization.\n\n* Motion uses the original right-side change centroid relative to each stream\'s own frame 90. The primary score is mean Euclidean distance over 93–100 at threshold 24, in 640 × 384 pixels. Sensitivity columns use 12 and 36. This is an aggregate motion proxy.\n* Manual approximate inner and outer centers from 91–102 are positional references. Correlation peaks at 0.38 are assigned per frame by minimum total distance with a 24.25 px acceptance radius. Misses cost 48.5 px in the penalized score. Real-frame matches and false candidates show detector limitations. Paired frames and adjacent pairs count simultaneous visibility of two distinct slots, without tracking true identity through collisions.\n* Occlusion means the reference disk overlaps the right post at x = 499 − 0.052 y, half-width 9 px. Both the labels and post geometry are approximate. Post MAE covers y = 222–313. Base MAE samples x = 300–455, y = 336–383. These fixed regions include static content.\n* The specular measure is mean absolute error of excess grayscale brightness above 170 in reference-centered 22 px disks excluding the foreground post. All disks count even on detector misses. The measure combines alignment and appearance. The 95th percentile and bright-area fraction errors complement it.\n* Exit count is a correlation-peak proxy beyond x = 440. Vacated positions count original stationary sites with median contrast ratio below 0.50 over 94–98. Count sensitivity and alternate cutoffs show ambiguity. Neither measure proves how many physical balls moved.\n""",encoding=\'utf-8\')\n    print(groups[[\'runs\',\'motion_px\',\'right_mae\',\'bg_mae\',\'highlight_mae\',\'base_mae\',\'post_mae\',\n                  \'matched\',\'occluded_hits\',\'occluded_total\',\'clear_hits\',\'clear_total\',\'pair_frames\',\n                  \'pair_adjacent\',\'vacated_50\',\'ade_miss_penalty\']].T.round(4).to_string())\n    return table,groups\n\n\nif __name__ == \'__main__\' and all(k in globals() for k in (\'parent\',\'run\',\'videos\')):\n    metrics,groups = score0053(parent,run,videos)\n',encoding='utf8')
(run/'movies0053.py').write_text('"""Silent, synchronized Physics-IQ 0053 comparisons.\n\nIn Colab use exec(open(\'movies0053.py\').read()) with parent, run and videos set.\nFrom a shell use python movies0053.py /path/to/source /path/to/run\nwhere the latter directory contains the ten uncompressed <tag>.npy predictions.\n"""\nfrom pathlib import Path\nfrom functools import lru_cache\nimport hashlib\nimport json\nimport shutil\nimport subprocess\nimport numpy as np\nfrom PIL import Image, ImageDraw, ImageFont\n\n_SEEDS = (53, 54, 55)\n_LABELS = (\'Recording\', \'No denoising\', \'Small model\', \'H3 DiT   0.28\', \'H3 DiT   0.10\')\n_COLORS = (\'#65DBC1\', \'#E8EEF7\', \'#FFC57F\', \'#85B8FF\', \'#CAB3FF\')\n_INK, _TEXT, _DIM = \'#101722\', \'#F1F5FF\', \'#B5C4DA\'\n_CREDIT = \'Physics-IQ  /  Motamed et al.    •    Verified by Raedsch et al.    •    CC BY 4.0\'\n_ROI = (209, 148, 441, 264)  # x0, y0, x1, y1 on the 480 x 288 prediction grid\n\n\ndef _tags(seed):\n    return [\'real\', \'off\', f\'on_{seed}\', f\'dit28_{seed}\', f\'dit10_{seed}\']\n\n\ndef _footage(path):\n    import cv2\n    assert hashlib.sha256(path.read_bytes()).hexdigest() == \'3952b6c20d9c1c45ec5b124041448983230e856d05fa9954502bdc11fdeb5d60\'\n    cap = cv2.VideoCapture(str(path))\n    frames = []\n    try:\n        assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == 30\n        for idx in range(107):\n            assert cap.grab(), idx\n            if idx < 68:\n                continue\n            ok, bgr = cap.retrieve()\n            assert ok\n            # Preserve both INTER_AREA resizes and the crop used by rescore.py.\n            rgb = cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()\n            frames.append(cv2.resize(rgb[80:464, 160:800], (480, 288), interpolation=cv2.INTER_AREA))\n    finally:\n        cap.release()\n    return np.stack(frames)\n\n\n@lru_cache(None)\ndef _font(size, bold=False):\n    name = \'DejaVuSans\' + (\'-Bold\' if bold else \'\') + \'.ttf\'\n    try:\n        return ImageFont.truetype(name, size)\n    except OSError:\n        try:\n            from matplotlib import get_data_path\n            return ImageFont.truetype(str(Path(get_data_path()) / \'fonts\' / \'ttf\' / name), size)\n        except (ImportError, OSError):\n            return ImageFont.truetype(\'arialbd.ttf\' if bold else \'arial.ttf\', size)\n\n\ndef _text(d, x, y, s, size=20, color=_TEXT, bold=False, anchor=\'lm\'):\n    d.text((x, y), s, font=_font(size, bold), fill=color, anchor=anchor)\n\n\ndef _panel(seqs, frame, seed=53, both=False):\n    keys = _tags(seed)[:5 if both else 4]\n    w = 384 if both else 480\n    h = 230 if both else 288\n    zoom = w // 2\n    gap = 12\n    W = (w + gap) * len(keys) + gap\n    y0, y1 = 122, 122 + h + 12\n    H = y1 + zoom + 90\n    canvas = Image.new(\'RGB\', (W, H), _INK)\n    d = ImageDraw.Draw(canvas)\n    _text(d, 18, 31, \'PHYSICS-IQ   /   0053      Newton’s cradle\', 28, bold=True)\n    phase = \'Shared footage\' if frame < 90 else f\'Forecast   {frame - 89:02d} / 17\'\n    accent = _COLORS[0 if frame < 90 else 2]\n    _text(d, W // 2, 31, f\'Frame {frame:03d}     /     {phase}\', 21, accent, True, \'mm\')\n    _text(d, W - 18, 31, f\'5× slower     /     Seed {seed}\', 21, _DIM, True, \'rm\')\n    for j, key in enumerate(keys):\n        x = gap + j * (w + gap)\n        d.rectangle((x, 65, x + w - 1, 68), fill=_COLORS[j])\n        _text(d, x + 6, 94, _LABELS[j], 24, _COLORS[j], True)\n        im = Image.fromarray(seqs[key][frame - 68])\n        canvas.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x, y0))\n        canvas.paste(im.crop(_ROI).resize((w, zoom), Image.Resampling.BICUBIC), (x, y1))\n    _text(d, 16, H - 62, \'Detail above    /    Right upright, chrome reflections and ball separation\', 19, _DIM)\n    _text(d, W - 16, H - 62, \'Input ends at f089    /    Evaluation f090–106\', 19, _DIM, anchor=\'rm\')\n    _text(d, 16, H - 29, _CREDIT, 15, _DIM)\n    left, right = W // 2, W - 16\n    d.rectangle((left, H - 32, right, H - 27), fill=\'#33465D\')\n    d.rectangle((left, H - 32, left + round((right - left) * (frame - 67) / 39), H - 27), fill=accent)\n    tick = left + round((right - left) * 22 / 39)\n    d.line((tick, H - 37, tick, H - 22), fill=_TEXT, width=2)\n    return np.asarray(canvas)\n\n\ndef _contact(seqs, seed):\n    times = [89, 90, 91, 93, 95, 96, 98, 100, 102, 106]\n    w, h, gap = 336, 168, 10\n    W, H = 106 + 5 * (w + gap), 168 + len(times) * (h + gap)\n    canvas = Image.new(\'RGB\', (W, H), _INK)\n    d = ImageDraw.Draw(canvas)\n    _text(d, 18, 32, \'0053    /    Right upright and ball detail\', 28, bold=True)\n    _text(d, W - 16, 32, f\'Seed {seed}    /    Last input f089    /    Forecast from f090\', 20, _DIM, anchor=\'rm\')\n    for j, key in enumerate(_tags(seed)):\n        x = 106 + j * (w + gap)\n        d.rectangle((x, 64, x + w - 1, 67), fill=_COLORS[j])\n        _text(d, x + 3, 92, _LABELS[j], 22, _COLORS[j], True)\n        for i, f in enumerate(times):\n            y = 117 + i * (h + gap)\n            if j == 0:\n                _text(d, 18, y + h // 2, f\'f{f:03d}\', 22, _COLORS[0 if i == 0 else 1], True)\n            im = Image.fromarray(seqs[key][f - 68])\n            canvas.paste(im.crop(_ROI).resize((w, h), Image.Resampling.BICUBIC), (x, y))\n    _text(d, 18, H - 28, _CREDIT, 16, _DIM)\n    return canvas\n\n\ndef _write(path, images, fps, count):\n    import cv2\n    try:\n        import imageio_ffmpeg\n        exe = imageio_ffmpeg.get_ffmpeg_exe()\n    except ImportError:\n        exe = shutil.which(\'ffmpeg\')\n    it = iter(images)\n    first = next(it)\n    h, w = first.shape[:2]\n    cmd = [exe, \'-loglevel\', \'error\', \'-y\', \'-f\', \'rawvideo\', \'-pix_fmt\', \'rgb24\',\n           \'-s\', f\'{w}x{h}\', \'-r\', str(fps), \'-i\', \'pipe:0\', \'-an\', \'-c:v\', \'libx264\',\n           \'-threads\', \'4\', \'-crf\', \'15\', \'-preset\', \'veryfast\', \'-pix_fmt\', \'yuv420p\',\n           \'-movflags\', \'+faststart\', str(path)]\n    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:\n        try:\n            encoder.stdin.write(first.tobytes())\n            for fr in it:\n                assert fr.shape == first.shape and fr.dtype == np.uint8\n                encoder.stdin.write(fr.tobytes())\n        finally:\n            encoder.stdin.close()\n    assert encoder.returncode == 0, path\n    probe = cv2.VideoCapture(str(path))\n    try:\n        assert probe.isOpened()\n        rate = probe.get(cv2.CAP_PROP_FPS)\n        n = 0\n        while True:\n            ok, decoded = probe.read()\n            if not ok:\n                break\n            assert decoded.shape == first.shape\n            n += 1\n    finally:\n        probe.release()\n    assert n == count and abs(rate - fps) < .01, (path, n, rate)\n    data = path.read_bytes()\n    assert 0 < data.find(b\'moov\') < data.find(b\'mdat\')\n    return dict(frames=n, fps=rate, width=w, height=h, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())\n\n\ndef make_movies(parent, run, videos):\n    parent, run = Path(parent), Path(run)\n    assert parent.resolve() != run.resolve(), \'Use a new run directory\'\n    run.mkdir(exist_ok=True, parents=True)\n    recorded = _footage(parent / \'task_0018_episode_0001.mp4\')\n    seqs = {\'real\': recorded}\n    for seed in _SEEDS:\n        for tag in _tags(seed)[1:]:\n            arr = videos[tag]\n            assert arr.dtype == np.uint8 and arr.shape == (17, 288, 480, 3), tag\n            seqs[tag] = np.concatenate((recorded[:22], arr))\n    checked = {}\n    def save(name, frames, fps, count):\n        checked[name] = _write(run / (name + \'.mp4\'), frames, fps, count)\n        (run / \'video_checks.json\').write_text(json.dumps(checked, indent=2))\n        print(\'Verified\', name, count, \'frames at\', fps, \'fps\', flush=True)\n    for seed in _SEEDS:\n        _contact(seqs, seed).save(run / f\'contact_{seed}.png\')\n    Image.fromarray(_panel(seqs, 96, 53, True)).save(run / \'frame_096.png\')\n    save(\'0053_main_comparison\', (_panel(seqs, f) for f in range(68, 107)), 6, 39)\n    save(\'0053_3seeds_2strengths\', (_panel(seqs, f, s, True) for s in _SEEDS for f in range(68, 107)), 6, 117)\n    for tag, arr in seqs.items():\n        save(tag, arr, 30, 39)\n    (run / \'video_sources.json\').write_text(json.dumps(dict(\n        source=\'Physics-IQ Verified 0053 center take 1. Motamed et al. and Raedsch et al.\',\n        licence=\'https://creativecommons.org/licenses/by/4.0/\',\n        transformations=\'Silent RGB crop and resize, annotated side-by-side comparison at 1/5 speed, model outputs after f089.\',\n        source_file=\'task_0018_episode_0001.mp4\', shared_frames=[68, 89], test_frames=[90, 106],\n        detail_roi_xyxy=_ROI, seeds=_SEEDS, main_seed=53, main_strength=.28, secondary_strength=.10\n    ), indent=2))\n    return checked\n\n\nif all(k in globals() for k in (\'parent\', \'run\', \'videos\')):\n    video_checks = make_movies(parent, run, videos)\nelif __name__ == \'__main__\':\n    import sys\n    src_dir, dest_dir = map(Path, sys.argv[1:3])\n    preds = {k: np.load(dest_dir / (k + \'.npy\')) for s in _SEEDS for k in _tags(s)[1:]}\n    video_checks = make_movies(src_dir, dest_dir, preds)\n',encoding='utf8')
score=runpy.run_path(str(run/'score0053.py'))['score0053']
make_movies=runpy.run_path(str(run/'movies0053.py'))['make_movies']
metrics,groups=score(parent,run,videos)

# %%
# Independent H.264 readback validation, plus unmarked crops for visual inspection.
video_checks=make_movies(parent,run,videos)
print('MOVIES OK',len(video_checks),flush=True)
for fn in ['0053_main_comparison.mp4','0053_3seeds_2strengths.mp4','summary.csv','frame_096.png']:
    print(fn,(run/fn).stat().st_size,str(run/fn))
from IPython.display import display
from PIL import Image
still=Image.open(run/'frame_096.png');still.thumbnail((1250,760));display(still)