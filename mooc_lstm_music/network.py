# -*- coding: UTF-8 -*-

'''
RNN-LSTM 循环神经网络
'''

import tensorflow as tf 
from keras.models import Sequential
import keras

# 神经网络的模型
def network_model(inputs, num_pitch, weights_file=None):
    model = Sequential()
    model.add(keras.layers.LSTM(
        512, # LSTM 神经元的数目是512， 也是LSTM层输出的维度。
        input_shape=(inputs.shape[1],inputs.shape[2]), # 输入的形状对第一个lstm必须设置
        # return_sequences=True
        # True 返回所有输出的序列
        # False： 返回序列的最后一个输出
        # 在堆叠LSTM层必须设置，最后一层LSTM不用设置
        return_sequences=True # 返回所有的输出序列
    ))

    model.add(keras.layers.Dropout(0.3)) # 丢弃30% 神经元，防止过拟合
    model.add(keras.layers.LSTM(
        512, # LSTM 神经元的数目是512， 也是LSTM层输出的维度。
        # return_sequences=True
        # True 返回所有输出的序列
        # False： 返回序列的最后一个输出
        # 在堆叠LSTM层必须设置，最后一层LSTM不用设置
        return_sequences=True # 返回所有的输出序列
    ))
    model.add(keras.layers.Dropout(0.3)) # 丢弃30% 神经元，防止过拟合
    model.add(keras.layers.LSTM(512))  # 只返回输处序列的最后一个
    model.add(keras.layers.Dense(256)) # 256 的全连接层
    model.add(keras.layers.Dropout(0.3)) # 丢弃30% 神经元，防止过拟合
    model.add(keras.layers.Dense(num_pitch))  # 表示输出的数目等于所有不重复的音调的数目
    model.add(keras.layers.Activation('softmax')) # 用softmax激活函数去计算每个音符的概率
    # 交叉熵计算误差,使用对循环神经网络来说比较优秀的优化器rmsprop优化器

    model.compile(loss='categorical_crossentropy',optimizer='rmsprop')

    if weights_file is  not None: # 如果生成 音乐 时
        # 从 HDF5 文件加载所有神经网络层的参数（weights）
        model.load_weights(weights_file)

    return model