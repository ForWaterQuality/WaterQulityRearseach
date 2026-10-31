from pathlib import Path
import sys,json,importlib.util
sys.dont_write_bytecode=True
O=Path(__file__).resolve().parents[1];R=O.parents[1]
import numpy as np
from threadpoolctl import threadpool_limits
s=importlib.util.spec_from_file_location('role_native_base',O/'scripts/01_native_base.py');base=importlib.util.module_from_spec(s);s.loader.exec_module(base);h=base.h
def load():
 d=base.load();d['coordinate_cache']={};return d
def original(v):return 'DUAL_NATIVE_SAFE' if v=='BG_SHAPE_SAFE' else 'DUAL_NATIVE_FULL'
def split_background(d,Z,g):
 Bs=[];Ss=[];rules=[];offset=0
 for j,b in enumerate(g['channels']):
  ix=np.array(b['pixels']);wl=d['wl'][:,j];r=base.quadrature(wl)[ix];u0=np.sqrt(r);u0/=np.linalg.norm(u0);u1=np.sqrt(r)*(wl[ix]-np.sum(r*wl[ix])/r.sum());u1/=np.linalg.norm(u1);V=np.stack([u0,u1]);n=len(ix)
  for role in range(10):
   zz=Z[:,offset:offset+n];B=zz@V.T;Ss.append(zz-B@V);Bs.append(B);offset+=n
  rules.append(dict(channel=b['channel'],pixels=ix.tolist(),basis=V.tolist(),label_used=False))
 assert offset==Z.shape[1];return np.column_stack(Bs),np.column_stack(Ss),rules
def coordinates(d,v,phase,f):
 key=(v,phase,f)
 if key in d['coordinate_cache']:return d['coordinate_cache'][key]
 tr=d['folds'][phase]!=f;N,w,n,g,pg=base.native(d,original(v),phase,f);p=O/'input_maps'/(phase+'_'+str(f)+'_'+v+'.json');cf=O/'data_checks/input_map_checkpoint.json';cp=json.loads(cf.read_text(encoding='utf-8')) if cf.exists() else dict(attempts=0,maps={},failures=[],pending=None)
 if not p.exists():
  assert cp['attempts']==len(cp['maps']) and cp['attempts']<20 and cp['pending'] is None;cp['attempts']+=1;cp['pending']=str(key);h.dump(cf,cp)
  try:
   mu=N[tr].mean(0);sd=N[tr].std(0);sd=np.where(sd>0,sd,1);Z=(N-mu)/sd*w;B,S,rules=split_background(d,Z,g)
   with threadpool_limits(limits=1):G=S[tr]@S[tr].T;ev,U=np.linalg.eigh((G+G.T)/2)
   tol=np.finfo(float).eps*max(S[tr].shape)*ev.max();ix=np.flatnonzero(ev>tol)[::-1];ev=ev[ix];U=U[:,ix]
   for j in range(len(ev)):
    if U[np.argmax(abs(U[:,j])),j]<0:U[:,j]*=-1
   a=dict(variant=v,phase=phase,fold=f,train_groups=d['groups'][tr].tolist(),native_mean=mu.tolist(),native_std=sd.tolist(),eigenvalues=ev.tolist(),left_basis=U.tolist(),rank=40+len(ev),shape_rank=len(ev),background_count=40,background_rules=rules,threshold=float(tol),rank_policy='eps*maxshape*maxeig',geometry_sha256=h.sha(pg),target_labels_used=False,date_ID_used=False,whitened=False);h.dump(p,a);cp['maps'][str(key)]=dict(path=str(p.relative_to(O)),sha256=h.sha(p),rank=a['rank']);cp['pending']=None;h.dump(cf,cp)
  except Exception as e:cp['failures'].append(dict(key=str(key),error=str(e)));h.dump(cf,cp);raise
 a=json.loads(p.read_text(encoding='utf-8'));assert a['train_groups']==d['groups'][tr].tolist() and a['geometry_sha256']==h.sha(pg);Z=(N-np.array(a['native_mean']))/np.array(a['native_std'])*w;B,S,rules=split_background(d,Z,g);assert rules==a['background_rules'];U=np.array(a['left_basis']);ev=np.array(a['eigenvalues'])
 with threadpool_limits(limits=1):Q=(S@S[tr].T)@U/np.sqrt(ev)
 out=(np.column_stack([B,Q]),Z,a,p,g);d['coordinate_cache'][key]=out;return out
def feature(d,target,v,phase,f,*unused):
 Q,Z,a,p,g=coordinates(d,v,phase,f);A=base.base.anchor(d,target,phase,f);meta=dict(variant=v,anchor_columns=A.shape[1],rank=a['rank'],shape_rank=a['shape_rank'],feature_names=['anchor_'+str(j) for j in range(A.shape[1])]+['fixed_role_background'+str(j) for j in range(40)]+['complete_TRAIN_shape'+str(j) for j in range(a['shape_rank'])],input_map_file=str(p.relative_to(O)),input_map_sha256=h.sha(p),target_free_basis=True,not_absorbance=True,original_parameters_retained=True)
 if target=='COD':
  Xold,oldmeta,_=base.feature(d,target,original(v),phase,f);A=Xold[:,:A.shape[1]];meta.update(no_second_scaler=True,complete_coordinate_unwhitened=True)
 return np.column_stack([A,Q]),meta,None
def cod_rotation(d,v,phase,f):
 Q,Z,a,p,g=coordinates(d,v,phase,f);tr=d['folds'][phase]!=f;X,m,_=feature(d,'COD',v,phase,f);src=R/'releases/v66-2026-10-10/numeric_audits'/('COD_'+phase+'_'+original(v)+'_'+str(f)+'.json');old=json.loads(src.read_text(encoding='utf-8'));bb=np.array(old['raw_coefficients']);k=m['anchor_columns'];b=bb[k:];bg=[];bs=[];offset=0
 for rule in a['background_rules']:
  V=np.array(rule['basis']);n=V.shape[1]
  for role in range(10):
   z=b[offset:offset+n];c=V@z;bg.extend(c.tolist());bs.extend((z-V.T@c).tolist());offset+=n
 B,S,rules=split_background(d,Z,g);U=np.array(a['left_basis']);ev=np.array(a['eigenvalues'])
 with threadpool_limits(limits=1):rot=U.T@(S[tr]@np.array(bs))/np.sqrt(ev)
 coeff=np.r_[bg,rot];pp=old['raw_intercept']+X[:,:k]@bb[:k]+Q@coeff;Xold,_,_=base.feature(d,'COD',original(v),phase,f);baseline=old['raw_intercept']+Xold@bb;err=float(abs(pp-baseline).max());assert err<=1e-6,('COD split premise',v,phase,f,err)
 out=dict(kind='FrozenPLSRotation',variant=v,phase=phase,fold=f,source_path=str(src),source_sha256=h.sha(src),input_map_sha256=h.sha(p),anchor_coefficients=bb[:k].tolist(),coordinate_coefficients=coeff.tolist(),intercept=old['raw_intercept'],max_full369_prediction_error=err,new_target_parameter_estimation=False);rp=O/'rotation_audits'/(phase+'_'+str(f)+'_'+v+'.json')
 if rp.exists():assert json.loads(rp.read_text(encoding='utf-8'))==out
 else:h.dump(rp,out)
 return out
