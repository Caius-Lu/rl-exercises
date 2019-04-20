import torch
from torch.utils.data import DataLoader
from torchvision  import datasets
from torchvision  import  transforms
#from lenet5 import Lenet5
from torch import nn,optim
from resnet import ResNet18


def main():
    batchsz = 256
    cifar_train = datasets.CIFAR10('cifar', True,transform=transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor()
    ]), download=True)
    cifar_train = DataLoader(cifar_train, batch_size=batchsz,shuffle=True)

    cifar_test = datasets.CIFAR10('cifar', False, transform=transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor()
    ]), download=True)
    cifar_test = DataLoader(cifar_test, batch_size=batchsz, shuffle=True)
    x, label = iter(cifar_train).next()
    print('x:', x.shape,'label: ',label.shape)
    print(torch.cuda.is_available())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #  model = Lenet5().to(device)
    model = ResNet18().to(device)
    print(model)
    criteon = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(1000):
        model.train()
        for batchidx, (x,label) in enumerate(cifar_train):
            # [b,3,32,32]
            # [b]
            x,label = x.to(device),label.to(device)

            logits = model(x)
            # logits[b,10]
            # label:[b]
            # predict 与logits的区别 ，前者经过softmax
            # loss : tensor  scalar
            loss = criteon(logits, label)

            # back pro
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        #
        print('epoch: ',epoch,'loss:',loss.item())

        model.eval()
        with torch.no_grad():
            # test
            total_correct = 0
            total_num =0
            for x,label in cifar_test:
                # [b,3,32,32]
                # [b]
                x, label = x.to(device),label.to(device)
                # [b,10]
                logits = model(x)
                #
                pred = logits.argmax(dim=1)
                total_correct += torch.eq(pred, label).float().sum().item()
                total_num += x.size(0)
            acc = total_correct/total_num
            print(epoch, acc)

if __name__ == '__main__':
    main()