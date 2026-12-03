# Final locked METR-LA test evaluator
# Save this file in the DCRNN_Official repository root and run:
# python d1_final_locked_test_evaluation.py
import csv, hashlib, json, pickle, platform, time, warnings
from datetime import datetime
from pathlib import Path
import h5py, numpy as np, pandas as pd, torch
from torch import nn
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning

R=Path(__file__).resolve().parent
DATA=R/'data/metr-la.h5'; TRAIN=R/'split_ids/train_ids.csv'; VAL=R/'split_ids/validation_ids.csv'; TEST=R/'split_ids/test_ids.csv'
GRAPH=R/'data/sensor_graph/adj_mx.pkl'
LSTM=R/'experiments_d1_controlled/lstm_seed22_best.pt'
GAT=R/'experiments_d1_controlled/gat_gcngru/gat_gcngru_seed22_best.pt'
CNN=R/'experiments_d1_cpu/cnn2d_best.pt'
GCN=R/'T14_D1_Submission/post_freeze_evaluation/recovered_checkpoints/no_attention_gcngru_best.pt'
OUT=R/'T14_D1_Submission/post_freeze_evaluation/final_locked_20261202'
FREEZE='a94866a2b8b1ecbebff074e842bbef981f804604'
LOCK='0e613a4d8a0a4d0a911210eaec3101d7afc06237'
H=(3,6,12); HM=(15,30,60); HISTORY=12; DEVICE='cpu'

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def ids(p):
    a=np.genfromtxt(p,delimiter=',',names=True,dtype=None,encoding='utf-8')
    return np.atleast_1d(a)['issue_row'].astype(int)

class LSTMNet(nn.Module):
    def __init__(self):
        super().__init__(); self.lstm=nn.LSTM(2,32,batch_first=True); self.head=nn.Linear(32,3)
    def forward(self,x):
        b,t,n,f=x.shape; z=x.permute(0,2,1,3).reshape(b*n,t,f); z,_=self.lstm(z)
        return self.head(z[:,-1]).reshape(b,n,3).permute(0,2,1)

class GCNNet(nn.Module):
    def __init__(self,A):
        super().__init__(); self.register_buffer('A',A); self.gc=nn.Linear(2,32); self.gru=nn.GRU(32,64,batch_first=True); self.head=nn.Linear(64,3)
    def forward(self,x):
        b,t,n,f=x.shape; z=torch.einsum('ij,btjf->btif',self.A,x); z=torch.relu(self.gc(z))
        z=z.permute(0,2,1,3).reshape(b*n,t,32); z,_=self.gru(z)
        return self.head(z[:,-1]).reshape(b,n,3).permute(0,2,1)

class CNNNet(nn.Module):
    def __init__(self,n):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(2,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((1,n))); self.head=nn.Conv1d(16,3,1)
    def forward(self,x): return self.head(self.net(x.permute(0,3,1,2)).squeeze(2))

class GATNet(nn.Module):
    def __init__(self,A,M):
        super().__init__(); self.register_buffer('A',A); self.register_buffer('A_mask',M.bool())
        self.q=nn.Linear(2,16); self.k=nn.Linear(2,16); self.gc=nn.Linear(2,32); self.gru=nn.GRU(32,64,batch_first=True); self.head=nn.Linear(64,3)
    def forward(self,x):
        b,t,n,f=x.shape; q=self.q(x); k=self.k(x)
        s=q@k.transpose(-1,-2)/(16**0.5)+torch.log(self.A.clamp_min(1e-12)).view(1,1,n,n)
        s=s.masked_fill(~self.A_mask.view(1,1,n,n),-1e4); a=torch.softmax(s,-1)
        z=torch.relu(self.gc(torch.einsum('btij,btjf->btif',a,x)))
        z=z.permute(0,2,1,3).reshape(b*n,t,32); z,_=self.gru(z)
        return self.head(z[:,-1]).reshape(b,n,3).permute(0,2,1)

def infer(model,x,mean,std):
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(x),64):
            out.append(model(torch.from_numpy(x[i:i+64])).numpy())
    return np.concatenate(out)*std[None,None,:]+mean[None,None,:]

def score(pred,y,mask):
    out=[]
    for j,m in enumerate(HM):
        ok=mask[:,j,:]; e=pred[:,j,:][ok]-y[:,j,:][ok]; actual=y[:,j,:][ok]; pos=actual>0
        out.append(dict(horizon_minutes=m,MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt((e*e).mean())),
          MAPE_percent=float((np.abs(e[pos]/actual[pos]).mean()*100) if pos.any() else float('nan')),
          observed_support=int(ok.sum()),positive_target_support=int(pos.sum())))
    return out

def save(name,pred,y,mask,issue,target):
    np.savez_compressed(OUT/f'{name}_predictions.npz',predictions=pred.astype('float32'),truth=y.astype('float32'),
      observed_mask=mask.astype('uint8'),issue_ids=issue.astype('int32'),target_rows=target.astype('int32'),
      horizons=np.array(H),horizon_minutes=np.array(HM))
    return score(pred,y,mask)

def main():
    required=[DATA,TRAIN,VAL,TEST,GRAPH,LSTM,GAT,CNN,GCN]
    miss=[str(p.relative_to(R)) for p in required if not p.is_file()]
    if miss: raise FileNotFoundError('\n'.join(miss))
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    OUT.mkdir(parents=True); start=time.time(); torch.set_num_threads(10)
    print('Loading data and locked artifacts...',flush=True)
    with h5py.File(DATA,'r') as f: raw=f['df']['block0_values'][:].astype('float32')
    nr,n=raw.shape; obs=raw!=0; tr_end=int(.7*nr); va_end=int(.8*nr)
    tr,va,te=ids(TRAIN),ids(VAL),ids(TEST)
    if (len(tr),len(va),len(te))!=(3995,285,571): raise ValueError('Split counts mismatch')
    target=np.stack([[t+h for h in H] for t in te])
    if np.any(te<va_end) or np.any(target<va_end) or np.any(target>=nr): raise ValueError('Test partition boundary check failed')
    to=obs[:tr_end]; cnt=np.maximum(to.sum(0),1); mean=((raw[:tr_end]*to).sum(0)/cnt).astype('float32')
    var=(((raw[:tr_end]-mean)**2)*to).sum(0)/cnt; std=np.sqrt(var).astype('float32'); std[std<1e-6]=1
    scaled=np.where(obs,(raw-mean)/std,0).astype('float32')
    inp=np.stack([scaled,obs.astype('float32')],-1)
    x=np.stack([inp[t-HISTORY+1:t+1] for t in te]).astype('float32')
    y=raw[target].astype('float32'); mask=obs[target]
    with open(GRAPH,'rb') as f: _,_,ar=pickle.load(f,encoding='latin1')
    ar=np.asarray(ar,dtype='float32')
    if ar.shape!=(n,n): raise ValueError('Graph sensor shape mismatch')
    A=ar/np.maximum(ar.sum(1,keepdims=True),1e-8); At=torch.from_numpy(A); Mt=torch.from_numpy(ar>0)
    lo=torch.load(LSTM,map_location='cpu',weights_only=False); go=torch.load(GAT,map_location='cpu',weights_only=False)
    co=torch.load(CNN,map_location='cpu',weights_only=False); gs=torch.load(GCN,map_location='cpu',weights_only=False)
    if not np.allclose(lo['mean'],mean,rtol=1e-5,atol=1e-5) or not np.allclose(go['mean'],mean,rtol=1e-5,atol=1e-5): raise ValueError('Checkpoint scaler mismatch')
    if (lo['seed'],lo['epoch'],go['seed'],go['best_epoch'],co['seed'],co['best_epoch'])!=(22,23,22,26,22,30): raise ValueError('Checkpoint metadata mismatch')
    models=[('lstm_r023',LSTMNet(),lo['model_state_dict']),('gcn_gru_no_attention',GCNNet(At),gs),
      ('cnn_r018',CNNNet(n),co['model_state_dict']),('gat_gcn_gru_r024',GATNet(At,Mt),go['model_state_dict'])]
    preds={}; ckhash={}
    for name,model,state in models:
        model.load_state_dict(state,strict=True); model.eval()
        print('Inference:',name,flush=True); preds[name]=infer(model,x,mean,std)
    # Corrected validation-selected fusion: alpha_GCN=0, alpha_LSTM=1.
    preds['corrected_fusion']=preds['lstm_r023'].copy()
    allrows=[]
    for name,pred in preds.items():
        for row in save(name,pred,y,mask,te,target): allrows.append({'system':name,**row})

    print('Historical Average...',flush=True)
    idx=pd.read_hdf(DATA).index
    if len(idx)!=nr: raise ValueError('Datetime index length mismatch')
    slot=idx.dayofweek.to_numpy()*288+idx.hour.to_numpy()*12+idx.minute.to_numpy()//5
    ha=np.empty((7*288,n),dtype='float32')
    for s in range(7*288):
        ix=np.flatnonzero(slot[:tr_end]==s)
        if len(ix):
            m=obs[ix]; ha[s]=(raw[ix]*m).sum(0)/np.maximum(m.sum(0),1)
        else: ha[s]=mean
    # Per-sensor fallback for slots with no observations.
    for s in range(7*288):
        ix=np.flatnonzero(slot[:tr_end]==s)
        if len(ix):
            m=obs[ix].sum(0)==0; ha[s,m]=mean[m]
    hpred=np.stack([ha[slot[target[:,j]]] for j in range(3)],axis=1)
    for row in save('historical_average',hpred,y,mask,te,target): allrows.append({'system':'historical_average',**row})

    print('Fitting ARIMA(2,0,1) training bank once per sensor...',flush=True)
    arpred=np.empty((len(te),3,n),dtype='float32'); failed=[]; states=[None]*n
    for s in range(n):
        series=raw[:tr_end,s].astype('float64').copy(); series[~obs[:tr_end,s]]=float(mean[s])
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fit=ARIMA(series,order=(2,0,1),trend='c').fit()
                if any(issubclass(w.category,ConvergenceWarning) for w in caught): raise RuntimeError('ConvergenceWarning')
            states[s]=fit
        except Exception: failed.append(s)
        if (s+1)%25==0: print(f'  fitted {s+1}/{n}',flush=True)
    print('Rolling ARIMA states forward without refitting...',flush=True)
    for s,state in enumerate(states):
        if state is None: continue
        last=tr_end-1
        try:
            for i,issue in enumerate(te):
                if issue>last:
                    v=raw[last+1:issue+1,s].astype('float64').copy()
                    v[~obs[last+1:issue+1,s]]=float(mean[s])
                    state=state.append(v,refit=False); last=int(issue)
                fc=np.asarray(state.forecast(steps=12))
                arpred[i,:,s]=fc[np.asarray(H)-1]
        except Exception:
            failed.append(s); states[s]=None
        if (s+1)%25==0: print(f'  rolled {s+1}/{n}',flush=True)
    failed=sorted(set(failed))
    for s in failed: arpred[:,:,s]=hpred[:,:,s]
    print('ARIMA fallback sensors:',failed,flush=True)
    for row in save('arima_201',arpred,y,mask,te,target): allrows.append({'system':'arima_201',**row})

    fields=['system','horizon_minutes','MAE','RMSE','MAPE_percent','observed_support','positive_target_support']
    with (OUT/'test_metrics_all_systems.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(allrows)
    meta={'timestamp':datetime.now().astimezone().isoformat(),'status':'POST_FREEZE_LOCKED_TEST_EVALUATION',
      'freeze_commit':FREEZE,'evaluation_lock_commit':LOCK,'data_sha256':digest(DATA),
      'train_ids_sha256':digest(TRAIN),'validation_ids_sha256':digest(VAL),'test_ids_sha256':digest(TEST),'graph_sha256':digest(GRAPH),
      'checkpoint_sha256':{'lstm_r023':digest(LSTM),'gat_gcn_gru_r024':digest(GAT),'cnn_r018':digest(CNN),'gcn_gru_no_attention':digest(GCN)},
      'test_issue_count':len(te),'issue_row_min':int(te.min()),'issue_row_max':int(te.max()),'horizons_steps':H,'horizons_minutes':HM,
      'neural_retraining':False,'test_based_model_selection':False,'fusion_weights':{'gcn_gru':0.0,'lstm_r023':1.0},
      'fusion_identical_to_lstm':True,'arima_order':[2,0,1],'arima_fit_once_on_training':True,'arima_refit_during_roll':False,
      'arima_fallback_sensor_indices':failed,'arima_fallback':'historical average','python':platform.python_version(),
      'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,'elapsed_seconds':round(time.time()-start,2)}
    (OUT/'evaluation_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('\nEVALUATION COMPLETE:',OUT,flush=True)
    print('Metrics:',OUT/'test_metrics_all_systems.csv',flush=True)
    print('Metadata:',OUT/'evaluation_metadata.json',flush=True)

if __name__=='__main__': main()
