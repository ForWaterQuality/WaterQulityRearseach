from pathlib import Path
import sys,json,importlib.util
sys.dont_write_bytecode=True
O=Path(__file__).resolve().parents[1];R=O.parents[1];P=R/'releases/v68-2026-10-10'
import numpy as np
from threadpoolctl import threadpool_limits
s=importlib.util.spec_from_file_location('ablation_native',O/'scripts/01_native_base.py');base=importlib.util.module_from_spec(s);s.loader.exec_module(base);h=base.h
def load():
 d=base.load();d['coordinate_cache']={};return d
def coordinates(d,phase,f):
 key=(phase,f)
 if key in d['coordinate_cache']:return d['coordinate_cache'][key]
 tr=d['folds'][phase]!=f;N,w,n,g,pg=base.native(d,'DUAL_NATIVE_SAFE',phase,f);p=P/'input_maps'/(phase+'_'+str(f)+'_BG_SHAPE_SAFE.json');a=json.loads(p.read_text(encoding='utf-8'));assert a['train_groups']==d['groups'][tr].tolist() and a['geometry_sha256']==h.sha(pg)
 Z=(N-np.array(a['native_mean']))/np.array(a['native_std'])*w;Bs=[];Ss=[];offset=0
 for rule,channel in zip(a['background_rules'],g['channels']):
  assert rule['channel']==channel['channel'] and rule['pixels']==channel['pixels'];V=np.array(rule['basis']);n=V.shape[1]
  for role in range(10):
   zz=Z[:,offset:offset+n];B=zz@V.T;Bs.append(B);Ss.append(zz-B@V);offset+=n
 assert offset==Z.shape[1];B=np.column_stack(Bs);S=np.column_stack(Ss);U=np.array(a['left_basis']);ev=np.array(a['eigenvalues'])
 with threadpool_limits(limits=1):Q=(S@S[tr].T)@U/np.sqrt(ev)
 out=(B,Q,Z,S,a,p,g);d['coordinate_cache'][key]=out;return out
def feature(d,target,v,phase,f,*unused):
 B,Q,Z,S,a,p,g=coordinates(d,phase,f);A=base.base.anchor(d,target,phase,f);assert A.shape[1]=={'NH3-N':264,'COD':831,'TP':260,'TN':512}[target];extra=B if v=='BACKGROUND_ONLY' else Q
 meta=dict(variant=v,anchor_columns=A.shape[1],extra_columns=extra.shape[1],frozen_input_map_path=str(p),frozen_input_map_sha256=h.sha(p),target_free_basis=True,input_dictionary_refits=0,not_absorbance=True,original_parameters_retained=True,unwhitened=True)
 if target=='COD':
  tr=d['folds'][phase]!=f;mu=A[tr].mean(0);sd=A[tr].std(0);sd=np.where(sd>0,sd,1);A=(A-mu)/sd;meta.update(no_second_scaler=True,weights_after_standardization=True,column_weights=np.ones(A.shape[1]+extra.shape[1]).tolist(),anchor_mean=mu.tolist(),anchor_std=sd.tolist())
 return np.column_stack([A,extra]),meta,None
