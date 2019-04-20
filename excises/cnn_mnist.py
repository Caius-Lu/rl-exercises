# _*_ coding: UTF-8 -*-

import numpy as np
import tensorflow  as tf 

# 下载 并载入MNIST手写数据库（55000*28*28）

from tensorflow.examples.tutorials.mnist import input_data

mnist = input_data.read_data_sets('mnist_data',one_hot=True)
# one_hot 独热码的编码 （encoding） 形式
# 0,1,2,3,4,5,6,8,9,10
# 0:10000000000
# 1:01000000000
# ...

# None 表示张量（Tensor） 的第一个维度可以是任何长度
input_x = tf.placeholder(tf.float32,[None,28*28])/255. # 
output_y = tf.placeholder(tf.int32,[None,10]) # 输出：10 个数字的预测
# tf.nn.conv2d  tf.layer.conv2d->tf.nn.conv
input_x_images = tf.reshape(input_x,[-1,28,28,1]) # 改变形状之后输入

# 从test里选取3000个手写数字的图片和标签
test_x = mnist.test.images[:3000] # 图片
test_y = mnist.test.labels[:3000] # 标签

# 构建卷积神经网络
# 第一层卷积
conv1 = tf.layers.conv2d(inputs=input_x_images,  # 形状为28*28*1
                        filters=32,             # 32 个过滤器，输出的深度depth为32
                        kernel_size = [5,5],     # 过滤器在2维的大小
                        strides= 1,
                        padding='same',           # same 表示补0 跟原图一样  valid
                        activation=tf.nn.relu    # 激活函数是relu
                      ) #  [28 28 32]

# 第一层池化
pool1 = tf.layers.max_pooling2d(
    inputs=conv1,   
    pool_size=[2,2], # 过滤器大小
    strides=2
)# 形状 [14,14,32]

# 第二层卷积
conv2 = tf.layers.conv2d(inputs=pool1,  # 形状为14*14*32
                        filters=64,             # 64 个过滤器，输出的深度depth为32
                        kernel_size = [5,5],     # 过滤器在2维的大小
                        strides= 1,
                        padding='same',           # same 表示补0 跟原图一样  valid
                        activation=tf.nn.relu    # 激活函数是relu
                      ) #  [14 14 64 ]

# 第2层池化
pool2 = tf.layers.max_pooling2d(
    inputs=conv2,   
    pool_size=[2,2], # 过滤器大小
    strides=2
)# 形状 [7,7,64] 

# 平坦化
flat = tf.reshape(pool2,[-1,7*7*64]) # 形状[7*7*64,]

# 1024 个神经元的全连接层
dense = tf.layers.dense(inputs = flat,units=1024,activation=tf.nn.relu)

# Droupout: 丢失 50% ，rate =0.5
dropout = tf.layers.dropout(inputs=dense,rate=0.5)

# 10 个神经元的全连接层，这里不用激活函数来做非线性化
logits = tf.layers.dense(inputs=dropout,units=10) # 输出形状 [1,1,10]

# 计算loss（计算 Cross entropy（交叉熵） ，再用softmax 计算百分比的概率）
loss = tf.losses.softmax_cross_entropy(onehot_labels=output_y,logits=logits)

# 用Adam优化器来最小化误差, 学习率为0.001
train_op = tf.train.AdamOptimizer(learning_rate=0.001).minimize(loss)  # 使之最小化，让误差最小化

# 计算预测值 和实际标签的匹配程度
# 返回 accuracy还有upadta_op ，会创建两个局部变量 ,
accuracy = tf.metrics.accuracy(labels=tf.argmax(output_y,axis=1),
                                 predictions=tf.argmax(logits, axis=1),)[1]

# 创建会话
sess = tf.Session()
# 初始化变量: 全局 和 局部
# 上述两个是局部变量
init = tf.group(tf.global_variables_initializer(),tf.local_variables_initializer())
sess.run(init)

for i in range(20000):
    batch = mnist.train.next_batch(50)  # 从train 训练数据集中取50个样本
    train_loss, train_op_ = sess.run([loss, train_op], {input_x: batch[0], output_y: batch[1]})
    # train_loss, train_op = sess.run([loss,train_op],{input_x:batch[0],output_y:batch[1]})

    if i%100==0:
        test_accuracy = sess.run(accuracy,{input_x:test_x,output_y:test_y})
        print("第 {} 步的 训练损失={:.4f}, 测试精度={:.2f}".format(i, train_loss, test_accuracy))


# 打印20个预测值和真实值的对
test_output = sess.run(logits,{input_x:test_x[:20],output_y:test_y[:20]})
inferenced_y = np.argmax(test_output,1)
print(inferenced_y,'Inferenced numbers')  # 推测的数字
print(np.argmax(test_y[:20],1),'Real numbers') # 真实的数字

# 关闭会话
sess.close()