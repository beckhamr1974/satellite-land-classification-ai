"""Inference architecture compatible with the IBM capstone checkpoint.
Independent implementation of the architecture described in the course notebook.
"""
import torch
from torch import nn
import numpy as np
from PIL import Image, ImageOps

LABELS = ['Non-agricultural', 'Agricultural']
WEIGHTS = 'pytorch_cnn_vit_ai_capstone_model_state_dict.pth'

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a,b in zip([3,32,64,128,256,512],[32,64,128,256,512,1024]):
            layers += [nn.Conv2d(a,b,5,padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(b)]
        self.features = nn.Sequential(*layers)

class Patch(nn.Module):
    def __init__(self):
        super().__init__(); self.proj = nn.Conv2d(1024,768,1)
    def forward(self,x): return self.proj(x).flatten(2).transpose(1,2)

class Attention(nn.Module):
    def __init__(self):
        super().__init__(); self.qkv=nn.Linear(768,2304); self.proj=nn.Linear(768,768)
    def forward(self,x):
        b,n,d=x.shape
        q,k,v=[t.reshape(b,n,6,128).transpose(1,2) for t in self.qkv(x).chunk(3,-1)]
        y=((q@k.transpose(-2,-1))/128**0.5).softmax(-1)@v
        return self.proj(y.transpose(1,2).reshape(b,n,d))

class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.norm1=nn.LayerNorm(768); self.attn=Attention(); self.norm2=nn.LayerNorm(768)
        self.mlp=nn.Sequential(nn.Linear(768,3072),nn.GELU(),nn.Dropout(.1),nn.Linear(3072,768),nn.Dropout(.1))
    def forward(self,x):
        x=x+self.attn(self.norm1(x)); return x+self.mlp(self.norm2(x))

class ViT(nn.Module):
    def __init__(self):
        super().__init__(); self.patch=Patch(); self.cls=nn.Parameter(torch.zeros(1,1,768)); self.pos=nn.Parameter(torch.zeros(1,50,768)); self.blocks=nn.ModuleList([Block() for _ in range(3)]); self.norm=nn.LayerNorm(768); self.head=nn.Linear(768,2)
    def forward(self,x):
        x=self.patch(x); x=torch.cat([self.cls.expand(x.shape[0],-1,-1),x],1); x=x+self.pos[:,:x.shape[1]]
        for block in self.blocks: x=block(x)
        return self.head(self.norm(x)[:,0])

class Hybrid(nn.Module):
    def __init__(self):
        super().__init__(); self.cnn=CNN(); self.vit=ViT()
    def forward(self,x): return self.vit(self.cnn.features(x))

def load_model(path):
    model=Hybrid(); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True); return model.eval()

def preprocess(image):
    image=ImageOps.exif_transpose(image).convert('RGB').resize((64,64),Image.Resampling.BILINEAR)
    x=torch.from_numpy(np.array(image).copy()).permute(2,0,1).float()/255
    return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]

@torch.inference_mode()
def predict(model,image):
    return model(preprocess(image).unsqueeze(0)).softmax(1)[0].tolist()
