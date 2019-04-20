# -*- coding: UTF-8 -*-
# 一些术语的概念
# Btach size ： 批次（样本）数目。一次迭代（Forward 运算（用于得到损失函数）以及 BackPropagation 运算（用于更新神经网络参数））所用的样本数目。Batchsize越大，所需的内存就越大
# Iteration： 迭代。，每一次迭代更新一次权重（网络参数），每一次权重更新需要 Batch size个数据进行Forward计算，再进行BP运算
# Epoch： 纪元/时代。所有的样本训练完成一次迭代

# 假如：  训练集有1000个样本，Batch size = 10
# 那么：   训练完整个样本集需要： 100次 Iteration，1个Epoch 
# 但一般我们都不止训练一个Epoch
'''
训练神经网络，将参数（weight) 存入hdf5 文件
'''

import numpy as np 
import tensorflow as tf 

from utils import *
from network import *
import keras
def prepare_sequences(notes, numpitch):
    '''
    为神经网络准备好供训练的数据
    '''

    sequence_length = 100  # 序列的长度

    #  得到所有不同音调的名字
    pitch_name = sorted(set(item for item in notes))

    # 创建一个字典，dict 用于映射音调 和 整数
    pitch_to_int = dict((pitch, num) for num, pitch in enumerate(pitch_name))   # 生成一个字典。对应的一个整数

    # 创建神经网络的输入序列和输出序列
    network_input =[]
    network_output= [] # 期望输出

    for i in range(0,len(notes) - sequence_length, 1): # 每隔一个音符取下一个100的序列
        sequence_in = notes[i:i+sequence_length]
        sequence_out = notes[i+sequence_length]
        
        network_input.append([pitch_to_int[char] for char in sequence_in])  # 将字符串转为int
        network_output.append(pitch_to_int[sequence_out])  # 期望的值


    n_patterns = len(network_input)  # 总长度

    # 将输入的序列的形状进行 转成LSTM 模型 可以接受的
    network_input = np.reshape(network_input,(n_patterns,sequence_length,1))

    # 将输入标准化/归一化
    network_input = network_input/float(numpitch)

    # 将期望输出转换成{0,1} 组成的布尔矩阵 ， 为了配合神经网络中的交叉熵损失算法使用
    network_output = keras.utils.to_categorical(network_output)

    return (network_input,network_output)


        # c
def train():
    notes = get_notes()

    # 得到所有不重复的音调数目
    num_pitch = len(set(notes))
    network_input, network_output = prepare_sequences(notes, num_pitch)

    model = network_model(network_input, num_pitch)
    filepath = 'weigths-{epoch:02d}-{loss:.4f}.hdf5'
    # 使用checkpoint(检查点) 文件 在每一个epoch 结束时保存模型的参数（weigts）不怕训练过程中丢失模型参数，可以在我们队loss损失满意的时候停止训练

    checkpoint = keras.callbacks.ModelCheckpoint(filepath, # 保存的文件路径
                    monitor='loss',
                    verbose=0,
                    save_best_only=True,  # 假如监视的loss 最好的模型的参数loss 不会被覆盖掉True不会被覆盖
                    mode='min'    # 最小的
                    )
    callback_list = [checkpoint]

    # 用fit 方法来训练模型
    model.fit(network_input,network_output, epochs=100, batch_size=64,callbacks=callback_list)

    
if __name__ == '__main__':
    train()
    
