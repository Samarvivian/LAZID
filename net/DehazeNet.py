import torch
from torch import nn
from thop import profile
import time

class PALayer(nn.Module):
    def __init__(self, channel):
        super(PALayer, self).__init__()
        self.pa = nn.Sequential(
            nn.Conv2d(channel, channel // 8, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // 8, 1, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.pa(x)
        return x * y


class CALayer(nn.Module):
    def __init__(self, channel):
        super(CALayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.ca = nn.Sequential(
            nn.Conv2d(channel, channel // 8, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // 8, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.ca(y)
        return x * y


class Edge_Attention_Layer(nn.Module):
    def __init__(self, channel, pre_channel, scale, emb_channel = 1024):
        super(Edge_Attention_Layer, self).__init__()

        self.pre_process = nn.Sequential(
            nn.Conv2d(pre_channel, channel, 1, stride=1, padding=0),
            nn.Upsample(scale_factor=scale, mode='nearest'),
            nn.InstanceNorm2d(channel),
            PALayer(channel)
        )

        self.text_prj = nn.Sequential(
            nn.Linear(emb_channel, channel),
            nn.ReLU(),
            nn.Linear(channel,channel)
        )

        self.XConv = nn.Sequential(
            nn.Conv2d(channel, channel // 8, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // 8, 1, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            #nn.Sigmoid(),
        )
        self.YConv = nn.Sequential(
            nn.Conv2d(channel, channel // 8, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // 8, 1, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            # nn.Sigmoid(),
        )
        self.InfoConv = nn.Sequential(
            nn.Conv2d(channel, channel, 3, padding=1, bias=True),
            nn.InstanceNorm2d(channel),
            # Relu可以注释掉
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, channel, 3, padding=1, bias=True),
            nn.InstanceNorm2d(channel),
            nn.ReLU(inplace=True),
            PALayer(channel)
        )

    def forward(self, input, feature, text):

        feature = self.pre_process(feature)
        text_emb = self.text_prj(text).unsqueeze(-1).unsqueeze(-1)
        text_fusion = feature * text_emb
        x = self.XConv(text_fusion)
        y = self.YConv(text_fusion)
        ea = x + y
        info = self.InfoConv(input)
        return input + info*ea

#改成两个3×3卷积为了扩大感受野 可采用

class JNet(torch.nn.Module):
    def __init__(self, out_channel = 3):
        super().__init__()

        self.conv1 = torch.nn.Sequential(
            # torch.nn.Conv2d(3, out_channel, 5, 1, 2),
            torch.nn.Conv2d(3, 64, 3, 1, 1),
            torch.nn.Conv2d(64, 64, 3, 1, 1),
            torch.nn.BatchNorm2d(64),
            torch.nn.LeakyReLU(inplace=True)
        )

        self.jblock1 = Edge_Attention_Layer(64, 1024, 16)
        self.jblock2 = Edge_Attention_Layer(64, 512, 8)
        self.jblock3 = Edge_Attention_Layer(64, 256, 4)
        self.jblock4 = Edge_Attention_Layer(64, 64, 4)

        self.final = torch.nn.Sequential(
            #torch.nn.Conv2d(out_channel, out_channel, 5, 1, 2),
            torch.nn.Conv2d(64, 64, 3, 1, 1),
            torch.nn.Conv2d(64, out_channel, 3, 1, 1),
            torch.nn.Sigmoid()
        )

    def forward(self, out, text):

        data = self.conv1(out[0])
        data = self.jblock1(data, out[5], text[0])
        data = self.jblock2(data, out[4], text[1])
        data = self.jblock3(data, out[3], text[2])
        data = self.jblock4(data, out[2], text[3])
        data = self.final(data)
        return data


class TNet(torch.nn.Module):
    def __init__(self, out_channel = 1):
        super().__init__()
        self.conv1 = torch.nn.Sequential(
            #torch.nn.Conv2d(3, out_channel, 5, 1, 2),
            torch.nn.Conv2d(3,out_channel,3,1,1),
            torch.nn.Conv2d(out_channel, out_channel, 3, 1, 1),
            torch.nn.BatchNorm2d(out_channel),
            torch.nn.LeakyReLU(inplace=True)
        )
        self.conv2 = torch.nn.Sequential(
            #torch.nn.Conv2d(out_channel, out_channel, 5, 1, 2),
            torch.nn.Conv2d(out_channel, out_channel, 3, 1, 1),
            torch.nn.Conv2d(out_channel, out_channel, 3, 1, 1),
            torch.nn.BatchNorm2d(out_channel),
            torch.nn.LeakyReLU(inplace=True)
        )
        self.conv3 = torch.nn.Sequential(
            #torch.nn.Conv2d(out_channel, out_channel, 5, 1, 2),
            torch.nn.Conv2d(out_channel, out_channel, 3, 1, 1),
            torch.nn.Conv2d(out_channel, out_channel, 3, 1, 1),
            torch.nn.BatchNorm2d(out_channel),
            torch.nn.LeakyReLU(inplace=True)
        )
        self.conv4 = torch.nn.Sequential(
            #torch.nn.Conv2d(out_channel, out_channel, 5, 1, 2),
            torch.nn.Conv2d(out_channel, out_channel, 3, 1, 1),
            torch.nn.Conv2d(out_channel, out_channel, 3, 1, 1),
            torch.nn.BatchNorm2d(out_channel),
            torch.nn.LeakyReLU(inplace=True)
        )
        self.final = torch.nn.Sequential(
            #torch.nn.Conv2d(out_channel, out_channel, 5, 1, 2),
            torch.nn.Conv2d(out_channel, out_channel, 3, 1, 1),
            torch.nn.Conv2d(out_channel, out_channel, 3, 1, 1),
            torch.nn.Sigmoid()
        )

    def forward(self, data):
        #print(data.size())
        data = self.conv1(data)
        #print(data.size())
        data = self.conv2(data)
        #print(data.size())
        data = self.conv3(data)
        #print(data.size())
        data = self.conv4(data)
        #print(data.size())
        data = self.final(data)
        #print(data.size())
        return data

class DehazeNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.J = JNet()
        self.T = TNet()

    def forward(self, out, text):
        j = self.J(out,text)
        t = self.T(out[0])
        return j,t

if __name__ == '__main__':

    a = [torch.randn(1,3,224,224), torch.randn(1, 32, 112, 112), torch.randn(1, 64, 56, 56), torch.randn(1, 256, 56, 56), torch.randn(1, 512, 28, 28), torch.randn(1, 1024, 14, 14),torch.randn(1,2048,7,7)]
    text = [torch.randn(1,1024),torch.randn(1,1024),torch.randn(1,1024),torch.randn(1,1024)]
    model = DehazeNet()
    start_time = time.time()
    flops, params = profile(model, inputs=(a,text,))
    end_time = time.time()
    print(f"macs = {2*flops/1e9}G")
    print(f"params = {params/1e6}M")
    print("flops:{}G".format(flops/1e9))
    print("time_cost:{}s".format((end_time-start_time)))









