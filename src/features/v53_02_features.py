from pathlib import Path
import sys,importlib.util
sys.dont_write_bytecode=True
O=Path(__file__).resolve().parents[1]
import numpy as np
s=importlib.util.spec_from_file_location('fullstatebase',O/'scripts/01_own_log_features.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old);h=old.h
def load():
 d=old.load();d['global_block_cache']={};return d
def roles(signal,tt):
 S=signal[:,0];return np.stack([S,signal[:,1]-S,signal[:,8]-signal[:,4],signal[:,8]-S,np.trapezoid(signal,x=tt,axis=1)/360-S],axis=-1)
def block(d,v,phase,f):
 key=(v,phase,f)
 if key in d['global_block_cache']:return d['global_block_cache'][key]
 tr=d['folds'][phase]!=f;ci=d['channels'].index('透射');wl=d['wl'][:,ci];D=d['D'][:,:,:,ci];bad=(D[tr]==65535).any((0,1))|(d['Ref'][tr,:,ci]==65535).any(0);mask=(wl>=200)&(wl<=830)&~bad;bins=[(k,b[mask[b]]) for k,b in enumerate(d['bins']) if mask[b].any()];parts=[];w=[];names=[];duplicates=[];sets=[];scalers=[];islog='_LOG_' in v;pixel=v.endswith('PIXEL')
 for b,ix in bins:
  z=D[:,:,ix] if pixel else D[:,:,ix].mean(-1,keepdims=True);z=np.log1p(z) if islog else z;m=roles(z,d['times']);mu=m[tr].mean(0);sd=m[tr].std(0);sd=np.where(sd>0,sd,1);zz=(m-mu)/sd;products=zz[:,:,0,None]*zz[:,:,1:];scalers.append(dict(bin=b,mean=mu.tolist(),std=sd.tolist()));sets.append(dict(bin=b,pixels=ix.tolist(),min_nm=float(wl[ix].min()),max_nm=float(wl[ix].max())))
  fields=np.concatenate([m,products],axis=-1);weight=1/np.sqrt(len(ix)) if pixel else 1.;parts.append(fields.reshape(369,-1));w.extend([weight]*(fields.shape[1]*9));names.extend([('pixel'+str(p) if pixel else 'bin'+str(b))+'_role'+str(r) for p in (ix if pixel else [b]) for r in range(9)])
  start=sum(x.shape[1] for x in parts[:-1]);full=not pixel and len(ix)==16 and np.array_equal(ix,d['bins'][b])
  if not islog and full:
   duplicates.append(dict(index=start+3,kind='raw_delta_main',bin=b))
   mapping={(8,6):0,(11,5):1,(6,7):2,(8,8):3}
   for r in range(5,9):
    if (b,r) in mapping:duplicates.append(dict(index=start+r,kind='known_COD_product',I=mapping[b,r],bin=b))
 out=(np.column_stack(parts),np.array(w),names,dict(variant=v,band_sets=sets,TRAIN_main_scalers=scalers,raw_anchor_retained=True,own_wavelength_axis=True,mask_uses_TRAIN_only=True,not_absorbance=True,reference_physical_meaning_unknown=True,duplicates=duplicates,pixel_density_compensation=pixel,weight_meaning='COD input metric only; no XGB density effect claim',input_transform='log1p ADC fixed1count' if islog else 'ADC'))
 d['global_block_cache'][key]=out;return out
def feature(d,target,v,phase,f,*unused):
 tr=d['folds'][phase]!=f;extra,w,names,info=block(d,v,phase,f);keep=np.ones(extra.shape[1],bool);I=d['arrays'][phase,f,'STRUCTURE_INTERACTION'][:,-4:];removed=[]
 for item in info['duplicates']:
  if item['kind']=='raw_delta_main' and target in ['COD','NH3-N']:
   assert np.max(abs(extra[:,item['index']]-d['base'][target][:,item['bin']*4+1]))<1e-7;keep[item['index']]=False;removed.append(item)
  elif item['kind']=='known_COD_product' and target=='COD':
   assert np.max(abs(extra[:,item['index']]-I[:,item['I']]))<1e-7;keep[item['index']]=False;removed.append(item)
 extra=extra[:,keep];w=w[keep];anchor=d['base'][target]
 if target=='TN':anchor=old.old.tn.matrix(d,'TN_LOG_GRADIENT',phase,f)[0]
 X=np.column_stack([anchor,I,extra]) if target=='COD' else np.column_stack([anchor,extra]);meta=dict(**info,removed_exact_duplicates=removed,extra_feature_count=extra.shape[1],extra_feature_names=[n for n,k in zip(names,keep) if k])
 if target=='COD':
  mu=X[tr].mean(0);sd=X[tr].std(0);sd=np.where(sd>0,sd,1);weights=np.r_[np.ones(264),w];meta.update(raw_transform_mean=mu.tolist(),raw_transform_std=sd.tolist(),column_weights=weights.tolist(),no_second_scaler=True,preserve_original_column_budgets=True);return (X-mu)/sd*weights,meta,X
 return X,meta,None
