"""PyTorch 학습·검증 및 체크포인트 저장을 수행하도록 했음. Test는 학습에 전달하지 않도록 했음."""
import time, random
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from .mlp_config import CONFIG
from .models.mlp import MLP
from .evaluate import metrics, select_threshold

# 난수 생성과 CPU 스레드 수, CUDA 실행 조건을 설정하도록 했음.
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)

# 평가 모드에서 logit을 sigmoid로 이탈 확률로 변환하도록 했음.
def predict(model,x,device='cpu',batch_size=1024):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([torch.sigmoid(model(torch.as_tensor(a,dtype=torch.float32,device=device))).cpu().numpy()
                              for a in np.array_split(x,max(1,(len(x)+batch_size-1)//batch_size))])

def train_model(xtr,ytr,xv,yv,hidden_dims,checkpoint,device='cpu',cfg=CONFIG,initial=None):
    seed_all(cfg.seed)
    model = MLP(xtr.shape[1],hidden_dims,cfg.dropout).to(device)
    if initial is not None:
        model.load_state_dict(initial)
    ytr,yv = np.asarray(ytr,dtype=np.float32),np.asarray(yv,dtype=np.float32)
    if len(np.unique(ytr)) != 2 or len(np.unique(yv)) != 2:
        raise ValueError('학습/검증 모두 양쪽 클래스 필요')
    pw = torch.tensor([(len(ytr)-ytr.sum())/ytr.sum()],device=device,dtype=torch.float32) if cfg.weighted_loss else None
    # Churn은 0/1 이진 분류이므로 모델이 확률 대신 logit 하나를 출력하도록 했음.
    # sigmoid와 Binary Cross Entropy를 결합한 BCEWithLogitsLoss를 사용했음.
    # 학습 중 sigmoid를 별도로 적용하지 않고 예측할 때만 적용하도록 했음.
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    # Adam을 사용하고 weight_decay를 기본 1e-4로 고정했음.
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = DataLoader(TensorDataset(torch.from_numpy(xtr),torch.from_numpy(ytr)),batch_size=cfg.batch_size,
                        shuffle=True,generator=torch.Generator().manual_seed(cfg.seed))
    # Validation AP 기준으로 최적 가중치와 Early Stopping 상태를 기록하도록 했음.
    best_score,best_state,best_epoch,stale = -1,None,0,0
    history=[]
    start=time.perf_counter()
    for epoch in range(1,cfg.max_epochs+1):
        model.train()
        total=0.
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y)
            loss.backward(); opt.step()
            total+=loss.item()*len(x)
        model.eval()
        with torch.inference_mode():
            logits=model(torch.as_tensor(xv,device=device))
            val_loss=nn.functional.binary_cross_entropy_with_logits(logits,torch.as_tensor(yv,device=device)).item()
            prob=torch.sigmoid(logits).cpu().numpy()
        m=metrics(yv,prob)
        history.append(dict(epoch=epoch,train_loss=total/len(xtr),val_loss=val_loss,val_pr_auc=m['pr_auc'],val_f1_at_05=m['f1']))
        if m['pr_auc'] > best_score+cfg.min_delta:
            best_score,best_epoch,stale=m['pr_auc'],epoch,0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=cfg.patience:
                break
    elapsed=time.perf_counter()-start
    # 마지막 epoch 대신 검증 성능이 가장 좋았던 가중치를 복원하도록 했음.
    model.load_state_dict(best_state)
    p=predict(model,xv,device)
    threshold=select_threshold(yv,p)
    checkpoint=Path(checkpoint); checkpoint.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state_dict=best_state,input_dim=xtr.shape[1],hidden_dims=list(hidden_dims),
                    dropout=cfg.dropout,threshold=threshold,config=asdict(cfg),best_epoch=best_epoch),checkpoint)
    return model,dict(**metrics(yv,p,threshold),threshold=threshold,best_epoch=best_epoch,
                      epochs=len(history),train_seconds=elapsed,params=sum(p.numel() for p in model.parameters()),
                      checkpoint=str(checkpoint)),history

def load_model(path,device='cpu'):
    # 직접 생성한 신뢰 가능한 checkpoint만 로드하도록 했음.
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    model=MLP(ckpt['input_dim'],ckpt['hidden_dims'],ckpt['dropout'])
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device).eval(),ckpt
