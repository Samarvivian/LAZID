from model import *
import torch
model = ModifiedResNet([3,4,6,3],32,8)

img = torch.randn(1,3,224,224)

a,b = model(img)

for i in b:
    print(i.shape)
