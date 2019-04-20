# -*- coding: UTF-8 -*-
# (batch_size 默认是20. 取比较小的batch_size更有利于sgd ，防止被困在局部极小值)
from utils import *
from network import *


def train(train_data,vocab_size, num_layers,num_epochs,batch_size,model_save_name, learning_rate=1.0,max_lr_epoch=10,lr_decay=0.93,print_iter=50):
    # 训练的输入
    training_input = Input(batch_size=batch_size, num_steps=35, data=train_data)

    # 创建训练的模型
    m = Model(training_input, is_training=True,hidden_size=650,vocab_size=vocab_size,num_layers=num_layers)

    # 初始化变量的操作
    init_op = tf.global_variables_initializer() 

    # 初始的学习率(learning rate)   的衰减率
    orig_decay = lr_decay

    with tf.Session()  as sess:
        sess.run(init_op)  # 初始化所有的变量

        # Coordinator (协调器)， 用于协调线程的运行
        coord = tf.train.Coordinator()
        # 启动线程
        threads = tf.train.start_queue_runners(coord=coord)

        # 为了用Saver 来保存模型变量
        saver = tf.train.Saver(max_to_keep=10) # 只保存最近的5个模型参数文件

        # 开始Epoch训练
        for epoch in range(num_epochs):

            # 只有epoch 大于 max_lr_epoch (设置为10)后，才会使得学习率衰减
            # 也就是说钱10个epoch的学习率是1，之后每个epoch学习率都会衰减
            new_lr_decay = orig_decay ** max(epoch+1-max_lr_epoch,0.0)

            m.assign_lr(sess,learning_rate*new_lr_decay)

            # 当前的状态
            # 第二维是2 是因为每一个LSTM单元都有两个来自上一单元的输入

            # 一个是前一时刻LSTM的输出h(t-1)
            # 一个是 前一时刻的单元状态C(t-1)
            current_state = np.zeros((num_layers,2,batch_size,m.hidden_size))
            # 获取当前时间，以便打印日志使用

            curr_time = datetime.datetime.now()

            for step in range(training_input.epoch_size):
                # trian_op 操作：计算被修剪（clipping) 过的梯度，并且最小化cost （误差）
                # state 操作： 返回时间维度展开的最后LSTM单元的输出((c(t) 和 h(t)))  ，作为下一个batch的输入状态
                if step % print_iter != 0:
                        cost, _, current_state = sess.run([m.cost, m.train_op, m.state], feed_dict={m.init_state: current_state})
                else:
                    seconds = (float((datetime.datetime.now() - curr_time).seconds) / print_iter)
                    curr_time = datetime.datetime.now()
                    cost, _, current_state, acc = sess.run([m.cost, m.train_op, m.state, m.accuracy], feed_dict={m.init_state: current_state})
                    # 每 print_iter（默认是 50）打印当下的 Cost（误差/损失）和 Accuracy（精度）
                    print("Epoch {}, 第 {} 步, 损失: {:.3f}, 精度: {:.3f}, 每步所用秒数: {:.2f}".format(epoch, step, cost, acc, seconds))

            # 保存一个模型的变量的 checkpoint 文件
            saver.save(sess, save_path + '/' + model_save_name, global_step=epoch)
        # 对模型做一次总的保存
        saver.save(sess, save_path + '/' + model_save_name + '-final')

        # 关闭线程
        coord.request_stop()
        coord.join(threads)


if __name__ == "__main__":
    if args.data_path:
        data_path = args.data_path
    train_data, valid_data, test_data, vocab_size, id_to_word = load_data(data_path)

    train(train_data, vocab_size, num_layers=2, num_epochs=70, batch_size=20,model_save_name='train-checkpoint')
