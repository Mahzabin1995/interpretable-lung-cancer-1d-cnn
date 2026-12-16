"""NumPy implementations of a differentiable Table-3 1D CNN.

Input convention B,L,C. All trainable arrays use float32. Layers expose
parameters and analytic gradients: no external deep-learning runtime needed.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

class Layer:
    def parameters(self):
        return {}
    def buffers(self):
        return {}

class Conv1D(Layer):
    def __init__(self, channels_in, channels_out, rng):
        self.w = (rng.standard_normal((channels_in*3, channels_out)) *
                  np.sqrt(2/(channels_in*3))).astype(np.float32)
        self.b = np.zeros(channels_out, np.float32)

    def forward(self, x, training):
        padded = np.pad(x, ((0,0),(1,1),(0,0)))
        cols = sliding_window_view(padded, 3, axis=1).reshape(*x.shape[:2], -1)
        if training:
            self.xshape = x.shape
            self.cols = cols
        return cols @ self.w + self.b

    def backward(self, grad):
        g = grad.reshape(-1, grad.shape[-1])
        c = self.cols.reshape(-1, self.w.shape[0])
        self.dw = c.T @ g
        self.db = g.sum(0)
        dx_cols = (g @ self.w.T).reshape(*self.xshape,3)
        b,l,ch = self.xshape
        dx = np.zeros((b,l+2,ch), np.float32)
        for k in range(3):
            dx[:,k:k+l,:] += dx_cols[...,k]
        return dx[:,1:-1,:]

    def parameters(self):
        return {"w":(self.w, getattr(self,"dw",None)),
                "b":(self.b, getattr(self,"db",None))}

class Dense(Layer):
    def __init__(self, channels_in, channels_out, rng):
        self.w = (rng.standard_normal((channels_in,channels_out)) *
                  np.sqrt(2/channels_in)).astype(np.float32)
        self.b = np.zeros(channels_out,np.float32)
    def forward(self,x,training):
        if training:
            self.x=x
        return x @ self.w + self.b
    def backward(self,g):
        self.dw=self.x.T @ g
        self.db=g.sum(0)
        return g @ self.w.T
    def parameters(self):
        return {"w":(self.w,getattr(self,"dw",None)),
                "b":(self.b,getattr(self,"db",None))}

class BatchNorm(Layer):
    def __init__(self, channels, eps=1e-5, momentum=.1):
        self.gamma=np.ones(channels,np.float32)
        self.beta=np.zeros(channels,np.float32)
        self.mean=np.zeros(channels,np.float32)
        self.var=np.ones(channels,np.float32)
        self.eps=eps
        self.momentum=momentum
    def forward(self,x,training):
        axes=tuple(range(x.ndim-1))
        if training:
            mean=x.mean(axis=axes)
            var=x.var(axis=axes)
            self.mean *= 1-self.momentum
            self.mean += self.momentum*mean
            self.var *= 1-self.momentum
            self.var += self.momentum*var
            inv=1/np.sqrt(var+self.eps)
            xhat=(x-mean)*inv
            self.axes,self.inv,self.xhat=axes,inv,xhat
        else:
            xhat=(x-self.mean)/np.sqrt(self.var+self.eps)
        return self.gamma*xhat+self.beta
    def backward(self,g):
        self.dgamma=(g*self.xhat).sum(axis=self.axes)
        self.dbeta=g.sum(axis=self.axes)
        z=g*self.gamma
        return self.inv*(z-z.mean(axis=self.axes)-self.xhat*(z*self.xhat).mean(axis=self.axes))
    def parameters(self):
        return {"gamma":(self.gamma,getattr(self,"dgamma",None)),
                "beta":(self.beta,getattr(self,"dbeta",None))}
    def buffers(self):
        return {"running_mean":self.mean,"running_var":self.var}

class ReLU(Layer):
    def forward(self,x,training):
        if training:
            self.mask=x>0
        return np.maximum(x,0)
    def backward(self,g):
        return g*self.mask

class Dropout(Layer):
    def __init__(self, rate, rng):
        if not 0<=rate<1:
            raise ValueError("Dropout must be in [0,1)")
        self.rate=rate
        self.rng=rng
    def forward(self,x,training):
        if not training:
            return x
        self.mask=(self.rng.random(x.shape)>=self.rate).astype(np.float32)/(1-self.rate)
        return x*self.mask
    def backward(self,g):
        return g*self.mask

class Pool(Layer):
    def forward(self,x,training):
        b,l,c=x.shape
        windows=x[:,:2*(l//2),:].reshape(b,l//2,2,c)
        if training:
            self.indices=windows.argmax(2,keepdims=True)
            self.shape=x.shape
        return windows.max(2)
    def backward(self,g):
        b,l,c=self.shape
        w=np.zeros((b,l//2,2,c),np.float32)
        np.put_along_axis(w,self.indices,g[:,:,None,:],axis=2)
        dx=np.zeros(self.shape,np.float32)
        dx[:,:2*(l//2),:]=w.reshape(b,2*(l//2),c)
        return dx

class GAP(Layer):
    def forward(self,x,training):
        if training:
            self.shape=x.shape
        return x.mean(1)
    def backward(self,g):
        return np.broadcast_to(g[:,None,:]/self.shape[1],self.shape).copy()

def softmax(logits):
    z=logits-logits.max(1,keepdims=True)
    p=np.exp(z)
    return p/p.sum(1,keepdims=True)

def loss_and_grad(logits,y):
    """Stable categorical cross entropy from logits and integer labels."""
    shifted=logits-logits.max(1,keepdims=True)
    loss=float(np.mean(np.log(np.exp(shifted).sum(1))-shifted[np.arange(len(y)),y]))
    grad=softmax(logits)
    grad[np.arange(len(y)),y]-=1
    return loss,grad/len(y)

class CNN:
    def __init__(self, seed=42, width=1):
        if width not in (1, 8):
            raise ValueError("width is 1 (paper widths) or 8 (compact smoke variant)")
        rng=np.random.default_rng(seed)
        a,b,c=128//width,256//width,512//width
        self.width=width
        self.layers=[
            Conv1D(1,a,rng),BatchNorm(a),ReLU(),
            Conv1D(a,a,rng),ReLU(),Pool(),Dropout(.2,rng),
            Conv1D(a,b,rng),BatchNorm(b),ReLU(),
            Conv1D(b,b,rng),ReLU(),Pool(),Dropout(.2,rng),
            Conv1D(b,c,rng),BatchNorm(c),ReLU(),Dropout(.2,rng),
            Conv1D(c,b,rng),ReLU(),GAP(),
            Dense(b,b,rng),BatchNorm(b),ReLU(),Dropout(.2,rng),
            Dense(b,a,rng),ReLU(),Dropout(.2,rng),
            Dense(a,64//width,rng),ReLU(),Dropout(.2,rng),
            Dense(64//width,2,rng),
        ]
    def forward(self,x,training=False,trace=None):
        x=np.asarray(x,np.float32)
        if x.ndim!=3 or x.shape[1:]!=(15,1) or not np.isfinite(x).all():
            raise ValueError("Expected finite B×15×1 input")
        for i,layer in enumerate(self.layers):
            x=layer.forward(x,training)
            if trace is not None:
                trace.append((i,type(layer).__name__,list(x.shape)))
        return x
    def backward(self,g):
        for layer in reversed(self.layers):
            g=layer.backward(g)
        return g
    def parameters(self):
        for i,layer in enumerate(self.layers):
            for k,(p,g) in layer.parameters().items():
                yield f"{i}.{k}",p,g
    def state_refs(self):
        r={k:p for k,p,_ in self.parameters()}
        for i,layer in enumerate(self.layers):
            r.update({f"{i}.{k}":v for k,v in layer.buffers().items()})
        return r
    def snapshot(self):
        return {k:v.copy() for k,v in self.state_refs().items()}
    def restore(self,state):
        refs=self.state_refs()
        if set(state)!=set(refs):
            raise ValueError("Checkpoint does not match architecture")
        for k,v in refs.items():
            a=state[k]
            if a.shape!=v.shape or not np.isfinite(a).all():
                raise ValueError("Invalid checkpoint array")
        for k,v in refs.items():
            v[...] = state[k]
    def parameter_count(self):
        return sum(p.size for _,p,_ in self.parameters())
    def predict(self,x,batch=128):
        if len(x)==0:
            raise ValueError("Empty prediction input")
        return np.concatenate([softmax(self.forward(x[i:i+batch]))[:,1]
                               for i in range(0,len(x),batch)])

class Adam:
    def __init__(self,lr=.001,beta1=.9,beta2=.999,eps=1e-8):
        if not np.isfinite(lr) or lr<=0:
            raise ValueError("Positive learning rate required")
        self.lr,self.b1,self.b2,self.eps=lr,beta1,beta2,eps
        self.m={}
        self.v={}
        self.t=0
    def step(self,model):
        self.t+=1
        for k,p,g in model.parameters():
            if g is None or not np.isfinite(g).all():
                raise FloatingPointError("Missing/nonfinite gradient")
            m=self.m.setdefault(k,np.zeros_like(p))
            v=self.v.setdefault(k,np.zeros_like(p))
            m*=self.b1
            m+=(1-self.b1)*g
            v*=self.b2
            v+=(1-self.b2)*g*g
            p-=self.lr*(m/(1-self.b1**self.t))/(np.sqrt(v/(1-self.b2**self.t))+self.eps)
