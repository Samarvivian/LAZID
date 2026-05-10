from net.CLIPEncoder_util import ModifiedResNet

class ModifiedResNet_RemoveFinalLayer(ModifiedResNet):
   
    def __init__(self, layers, in_chn=3, width=64):
        super().__init__(layers, in_chn, width)

    def forward(self, x):

        out = []  # store multi-scale dense features
        x = x.type(self.conv1.weight.dtype); out.append(x)
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.relu3(self.bn3(self.conv3(x))); out.append(x)  #scale-1 F1
        x = self.avgpool(x)
        x = self.layer1(x); out.append(x)   #scale-2 F2
        x = self.layer2(x); out.append(x)   #scale-3 F3
        x = self.layer3(x); out.append(x)   #scale-4 F4
        x = self.layer4(x); out.append(x)         #scale-4 F5

        return out


