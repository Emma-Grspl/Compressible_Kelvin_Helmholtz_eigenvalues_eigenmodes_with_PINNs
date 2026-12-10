#!/usr/bin/env python3
"""PRIMARY -> PREFIT -> JOINT with exact historical physics functions and N720-only inputs.
No solver imports. No external checkpoint argument. Each stage reserves a new directory.
"""
from common import *
from preflight import ready
from source.runtime.modal_supervision import ModalReferenceBatch
import argparse,importlib,random

def seed_all(seed,primary):
    import torch,numpy as np
    torch.set_default_dtype(torch.float64 if primary else torch.float32)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def modules(family):
    name={'pq_legacy':'legacy','pq_etaaware':'eta','pQscaled':'scaled'}[family]
    return importlib.import_module('source.runtime.'+name),importlib.import_module('source.runtime.joint')

def make_field(cfg,stage,device):
    import torch
    mod,j=modules(cfg['family']);p=cfg[stage];d=cfg['domain']
    corners=[eta*math.sqrt(1-mach*mach) for eta in [d['eta_min'],d['eta_max']] for mach in [d['mach_min'],d['mach_max']]]
    return j.call_supported(mod.FieldPQNet,**d,alpha_min=min(corners),alpha_max=max(corners),**{k:p[k] for k in ['ymax','width','depth','n_freq']}).to(device=device,dtype=torch.float64)

def rng_state():
    import torch,numpy as np
    ns=np.random.get_state()
    return {'torch_cpu':torch.get_rng_state(),'torch_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],'python':random.getstate(),'numpy':[ns[0],ns[1].tolist(),ns[2],ns[3],ns[4]]}
def restore_rng(s):
    import torch,numpy as np
    torch.set_rng_state(s['torch_cpu'].cpu())
    if s['torch_cuda']:torch.cuda.set_rng_state_all([x.cpu() for x in s['torch_cuda']])
    random.setstate(s['python']);ns=s['numpy'];np.random.set_state((ns[0],np.array(ns[1],dtype=np.uint32),ns[2],ns[3],ns[4]))

def safe_stage_load(campaign,chart,stage,device):
    import torch
    p,r=verify_stage(campaign,chart,stage);v=torch.load(p,map_location=device,weights_only=True)
    require(v['chart']==chart and v['stage']==stage and v['campaign']==campaign,'Checkpoint embedded lineage mismatch')
    return v,r

def training_dataframe(by, ids):
    """Convert accepted TRAIN labels to numeric float64. No new labels."""
    import pandas as pd, numpy as np
    data = pd.DataFrame([by[i] for i in ids])
    require(len(data) == len(ids) and len(data) > 0,
            'Missing local TRAIN labels')
    require(data['anchor_id'].tolist() == ids,
            'Local TRAIN anchor IDs mismatch')
    for key in ('Mach', 'eta', 'alpha', 'ci'):
        data[key] = pd.to_numeric(
            data[key], errors='raise'
        ).astype('float64')
    require(bool(np.isfinite(
        data[['Mach','eta','alpha','ci']].to_numpy(dtype=np.float64)
    ).all()), 'Nonfinite numeric TRAIN label')
    require(bool((data['ci'] > 0).all()),
            'Nonpositive ci TRAIN label')
    return data.sort_values(['Mach','eta']).reset_index(drop=True)

def run(campaign,chart,stage,device_name):
    # Full preflight is required for every stage, including a fresh 720-label hash check.
    report,labels=ready();cfg=get_config(chart);chart=cfg['chart'];root=campaign_dir(campaign);cm=load(root/'CAMPAIGN.json')
    require(cm['campaign']==campaign and cm['package_lock_sha256']==report['package_lock_sha256'],'Campaign/source mismatch')
    require(cm['accepted_manifest_sha256']==report['accepted_manifest_sha256'],'Labels changed since campaign creation')
    require(cm['configs'][chart]==sha(BASE/f'configs/experts/{chart}.json'),'Campaign config changed')
    import torch,numpy as np,pandas as pd
    require(device_name in ['cpu','cuda'],'Unsupported device');require(device_name=='cpu' or torch.cuda.is_available(),'CUDA requested but unavailable')
    device=torch.device(device_name);mod,j=modules(cfg['family']);params=cfg['primary' if stage=='primary' else 'joint'];seed_all(params['seed'],stage=='primary')
    _,mapping,_=geometry();ids=[a['anchor_id'] for a in mapping[chart]];by={a['anchor_id']:a for a in labels}
    # Historical global CSV loader sorts (Mach, eta). Preserve that ordering for IDW and full-batch loss.
    data=training_dataframe(by,ids)
    field=make_field(cfg,'primary' if stage=='primary' else 'joint',device)
    predecessor=None
    if stage=='primary':
        ci=mod.CiGridIDW(data,eta_scale=params['ci_idw_eta_scale'],mach_scale=params['ci_idw_mach_scale'],power=params['ci_idw_power']).to(device=device,dtype=torch.float64)
    else:
        prior,p_receipt=safe_stage_load(campaign,chart,'primary' if stage=='prefit' else 'prefit',device)
        predecessor={'stage':'primary' if stage=='prefit' else 'prefit','sha256':p_receipt['checkpoint_sha256']}
        field.load_state_dict(prior['field_state_dict'],strict=True)
        ci=j.CiAtlasNet(**cfg['domain'],ci_init=float(data['ci'].mean()),width=params['ci_width'],depth=params['ci_depth']).to(device=device,dtype=torch.float64)
        if stage=='joint':ci.load_state_dict(prior['ci_state_dict'],strict=True);restore_rng(prior['rng'])
    # STRICT 720 TRAIN: supervised modes are mandatory during BOTH field-learning stages.
    modal_cfg=load(BASE/'configs/global/modal_supervision.json')
    mode_batch=None if stage=='prefit' else ModalReferenceBatch(
        labels,ids,profiles_per_step=modal_cfg['profiles_per_step'],
        y_per_profile=modal_cfg['y_per_profile'],central_ymax=modal_cfg['central_ymax'])
    out=new_dir(root/chart/stage)
    data[['anchor_id','Mach','eta','alpha','ci']].to_csv(out/'training_anchors.csv',index=False)
    dump_new(out/'START.json',{'campaign':campaign,'chart':chart,'stage':stage,'predecessor':predecessor,'device':str(device),'gpu':torch.cuda.get_device_name() if device_name=='cuda' else None,'package_lock_sha256':report['package_lock_sha256'],'config':cfg,'labels_manifest_sha256':report['accepted_manifest_sha256'],'modal_supervision':stage!='prefit','modal_config':modal_cfg if stage!='prefit' else None})
    optimizer_cfg=cfg['optimizer']
    if stage=='prefit':
        opt=torch.optim.AdamW(ci.parameters(),lr=params['ci_lr'],weight_decay=optimizer_cfg['prefit_weight_decay'],foreach=False);scheduler=None;steps=params['ci_prefit_steps'];learned=list(ci.parameters())
    elif stage=='primary':
        opt=torch.optim.AdamW(field.parameters(),lr=params['lr'],weight_decay=optimizer_cfg['primary_weight_decay'],foreach=False);steps=params['epochs'];scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=params['lr']*.05);learned=list(field.parameters())
    else:
        opt=torch.optim.AdamW([{'params':field.parameters(),'lr':params['field_lr']},{'params':ci.parameters(),'lr':params['ci_lr']}],weight_decay=optimizer_cfg['joint_weight_decay'],foreach=False);steps=params['epochs']
        def multiplier(epoch):return .05+.95*.5*(1+math.cos(math.pi*min(epoch/max(steps,1),1)))
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda=[multiplier,multiplier]);learned=list(field.parameters())+list(ci.parameters())
    def payload(epoch,loss):
        return {'campaign':campaign,'chart':chart,'stage':stage,'field_state_dict':field.state_dict(),'ci_state_dict':ci.state_dict() if stage!='primary' else None,'rng':rng_state(),'optimizer_state_dict':opt.state_dict(),'scheduler_state_dict':scheduler.state_dict() if scheduler else None,'epoch':epoch,'loss_preupdate':loss,'config_sha256':sha(BASE/f'configs/experts/{chart}.json'),'anchor_ids':data['anchor_id'].tolist(),'predecessor':predecessor}
    best=float('inf');best_epoch=-1;history=[];coupling=None
    for epoch in range(1,steps+1):
        field.train();ci.train();opt.zero_grad(set_to_none=True);terms={};parity=torch.zeros((),device=device,dtype=torch.float64)
        if stage=='prefit':loss=j.ci_anchor_loss(ci,data,device)
        else:
            y,alpha,mach,_=mod.sample_batch_eta(n=params['n_train'],ymax=params['ymax'],central_ymax=params['central_ymax'],**cfg['domain'],device=device)
            fn=mod.physics_losses_scaledQ if cfg['family']=='pQscaled' else mod.physics_losses
            terms=fn(field=field,ci_net=ci,y=y,alpha=alpha,mach=mach,ymax=params['ymax'],detach_ci=False)
            if params['w_parity']>0:parity=mod.parity_loss_eta(field=field,n=params['n_sym'],sym_ymax=params['sym_ymax'],**cfg['domain'],device=device)
            modal=sum(params['w_'+k]*terms[k] for k in ['compat','ode','bc','gauge','q_center'])+params['w_parity']*parity
            lp,lq=mode_batch.loss(field,cfg['family'],device)
            loss=modal+modal_cfg['w_p']*lp+modal_cfg['w_q']*lq
            if stage=='joint':
                if coupling is None:
                    coupling=j.gradient_norm(torch.autograd.grad(modal,tuple(ci.parameters()),retain_graph=True,allow_unused=True));require(math.isfinite(coupling) and coupling>0,'ci branch disconnected from physics')
                spectral=j.ci_anchor_loss(ci,data,device);loss=loss+params['w_ci']*spectral
        require(bool(torch.isfinite(loss)),'Nonfinite loss');loss.backward()
        require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in learned),'Nonfinite gradient')
        if stage!='prefit':torch.nn.utils.clip_grad_norm_(learned,cfg['clip_norm'])
        value=float(loss.detach().cpu());opt.step()
        if scheduler:scheduler.step()
        row={'epoch':epoch,'loss':value,'parity':float(parity.detach().cpu()),**{k:float(v.detach().cpu()) for k,v in terms.items()},'lr':opt.param_groups[0]['lr']}
        if stage!='prefit':row.update(modal_p=float(lp.detach().cpu()),modal_q=float(lq.detach().cpu()))
        if stage=='joint':row.update(ci_anchor=float(spectral.detach().cpu()),modal_loss=float(modal.detach().cpu()),ci_lr=opt.param_groups[1]['lr'])
        history.append(row)
        # As historical source: criterion before update, tensors after update.
        if value<best:best=value;best_epoch=epoch;torch.save(payload(epoch,value),out/'model_best.pt')
        if epoch==1 or epoch==steps or epoch%100==0:print(chart,stage,epoch,value,flush=True)
    torch.save(payload(steps,value),out/'model_terminal.pt')
    selected=out/('model_terminal.pt' if stage=='prefit' else 'model_best.pt')
    # Copy bytes instead of loading again; PREFIT always continues from its last update.
    import shutil
    shutil.copyfile(selected,out/'model_state.pt');write_rows_new(out/'history.csv',history)
    outputs={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    dump_new(out/'COMPLETE.json',{'campaign':campaign,'chart':chart,'stage':stage,'checkpoint_sha256':sha(out/'model_state.pt'),'config_sha256':sha(BASE/f'configs/experts/{chart}.json'),'campaign_manifest_sha256':sha(root/'CAMPAIGN.json'),'package_lock_sha256':report['package_lock_sha256'],'predecessor':predecessor,'outputs':outputs,'best_epoch':best_epoch,'epochs':steps,'selection':'terminal prefit' if stage=='prefit' else 'minimum pre-update loss, post-update weights','pde_collocation_samples':0 if stage=='prefit' else steps*params['n_train'],'classically_supervised_ids':ids,'coupling_gradient_norm':coupling,'modal_supervision':stage!='prefit','modal_configuration':modal_cfg if stage!='prefit' else None})
    print('COMPLETE',out)

def main(stage_override=None):
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',required=True);ap.add_argument('--chart',required=True);ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    if stage_override is None:ap.add_argument('--stage',choices=['primary','prefit','joint'],required=True)
    a=ap.parse_args();run(a.campaign,a.chart,stage_override or a.stage,a.device)
if __name__=='__main__':main()
