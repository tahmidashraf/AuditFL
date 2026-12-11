"""From-scratch 2-layer MLP (numpy) with softmax cross-entropy. Flat param vector API."""
import numpy as np

class MLP:
    def __init__(self, d_in, d_hidden=64, d_out=2, seed=0):
        rng = np.random.default_rng(seed)
        # He init
        self.W1 = (rng.standard_normal((d_in,d_hidden))*np.sqrt(2/d_in)).astype(np.float32)
        self.b1 = np.zeros(d_hidden, np.float32)
        self.W2 = (rng.standard_normal((d_hidden,d_out))*np.sqrt(2/d_hidden)).astype(np.float32)
        self.b2 = np.zeros(d_out, np.float32)
        self.shapes = [self.W1.shape,self.b1.shape,self.W2.shape,self.b2.shape]
    def get(self):
        return np.concatenate([self.W1.ravel(),self.b1,self.W2.ravel(),self.b2])
    def set(self,v):
        i=0
        for name,sh in zip(["W1","b1","W2","b2"],self.shapes):
            n=int(np.prod(sh)); setattr(self,name,v[i:i+n].reshape(sh).astype(np.float32)); i+=n
    def forward(self,X):
        z1=X@self.W1+self.b1; a1=np.maximum(z1,0)
        z2=a1@self.W2+self.b2
        z2=z2-z2.max(1,keepdims=True); e=np.exp(z2); p=e/e.sum(1,keepdims=True)
        return p,a1
    def grad(self,X,y):
        n=X.shape[0]; p,a1=self.forward(X)
        dz2=p.copy(); dz2[np.arange(n),y]-=1; dz2/=n
        dW2=a1.T@dz2; db2=dz2.sum(0)
        da1=dz2@self.W2.T; dz1=da1*(a1>0)
        dW1=X.T@dz1; db1=dz1.sum(0)
        return np.concatenate([dW1.ravel(),db1,dW2.ravel(),db2])
    def loss(self,X,y):
        p,_=self.forward(X); n=X.shape[0]
        return -np.log(np.clip(p[np.arange(n),y],1e-9,1)).mean()

def local_train(global_vec, X, y, d_in, lr=0.1, steps=3, seed=0):
    """Full-batch GD from the global model; returns the model DELTA (local-global)."""
    m=MLP(d_in,seed=seed); m.set(global_vec.copy())
    for _ in range(steps):
        g=m.grad(X,y); m.set(m.get()-lr*g)
    return m.get()-global_vec

def evaluate(global_vec, X, y, d_in):
    m=MLP(d_in,seed=0); m.set(global_vec)
    p,_=m.forward(X); pred=p.argmax(1)
    tp=int(((pred==1)&(y==1)).sum()); fp=int(((pred==1)&(y==0)).sum())
    fn=int(((pred==0)&(y==1)).sum()); tn=int(((pred==0)&(y==0)).sum())
    acc=(tp+tn)/len(y)
    prec=tp/(tp+fp) if tp+fp else 0.0
    rec=tp/(tp+fn) if tp+fn else 0.0
    f1=2*prec*rec/(prec+rec) if prec+rec else 0.0
    return dict(acc=acc,precision=prec,recall=rec,f1=f1)
