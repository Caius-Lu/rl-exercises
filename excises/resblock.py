from torch import *
import  torch.nn  as nn
import torch.nn.functional as F
import torch.utils

class ResBlk(nn.Module):
    def __init__(self,ch_in, ch_out):
        self.conv1 = nn.Conv2d(ch_in,ch_out,kernel_size=3,stride=1,padding=1)
        self.bn1 = nn.BatchNorm2d(ch_out)
        self.conv2 = nn.Conv2d(ch_out,ch_out,kernel_size=3,stride=1,padding=1)
        self.bn2 = nn.BatchNorm2d(ch_out)

        self.extra = nn.Sequential()
        if ch_out!=ch_in :
            # [b,ch_in, h, w]=> [b,ch_out, h, w]
            self.extra = nn.Sequential(
                nn.Conv2d(ch_in,ch_out ,kernel_size=1, stride=1),
                nn.BatchNorm2d(ch_out)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.extra+out
        return out

class MyLinear(nn.Moudle):

    def __init__(self, inp, outp):
        super(MyLinear,self).__init__()

        # requires_grad = True
        self.w = nn.Parameter(randn(outp, inp))  # 使用nn.Parameter 方法 可以使 上面的向量自动加到nn
        self.b = nn.Parameter(randn(outp)) # 吧需要的信息需要梯度为True   ，

    def forward(self, x):
        x = x @ self.w.t()+self.b
        return x



# 旋转操作
train_loader = torch.utils.data.Dataloader(
    dataset.MNIST("../data",train=True,download=True,
                  transform = transforms.Compose([
                      transforms.RandomHorizotalFlip(),
                      transforms.RandomVerticalFlip(),
                      transforms.ToTensor(),
                      # transforms.Normalize
                  ])),
    batch_zize = batch_size,shuffle = True)
)