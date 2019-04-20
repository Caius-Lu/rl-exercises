# -*- coding:UTF-8 -*-
'''
Q Learning 算法。 做決策部分，相當於機器人的大腦
'''


import numpy as np 
import pandas as pd

class QLearning:
    def __init__(self, actions, learning_rate = 0.01, discount_factor =0.9,e_greedy=0.1):

        self.actions = actions        # action 列表
        self.lr = learning_rate       # 學習速率
        self.gamma = discount_factor  # 折扣因子
        self.epsilon = e_greedy       # 貪婪度
        self.q_table = pd.DataFrame(columns=self.actions,dtype=np.float32)  # Q 表
        # self.q_table = pd.DataFrame(columns=self.actions, dtype=np.float32)  # Q 表


    # 檢測 q_table 中有沒有這個state
    # 如果沒有當前的state ，那我們就插入一組全0的數據， 作為這個state的所有action的初試值
    
    def check_state_exist(self,state):
        if state not in self.q_table.index:
            # 插入一組全0 的數據
            # self.q_table = self.q_table.append(
            #     pd.Series([0]*len(self.actions),index = self.q_table.columns, name=state,)
            # )
            # 插入一组全 0 数据
            self.q_table = self.q_table.append(
                pd.Series(
                    [0] * len(self.actions),
                    index=self.q_table.columns,
                    name=state,
                )
            )
        
    #  根據 state 來選擇 action
    def choose_action(self,state):
        self.check_state_exist(state) # 檢測此 state 是否在 q_table 中
        # 選行為， 用exploration 方法
        if np.random.uniform()<self.epsilon:
            # 隨機選擇 action
            action = np.random.choice(self.actions)
        
        else: # 選擇Q值最高的action
            
            state_action = self.q_table.loc[state,:]
            
            # 同一個 state , 可能會有多個相同的Q action值，所以我們亂序一下
            state_action = state_action.reindex(np.random.permutation(state_action.index))
    
            action = state_action.idxmax()
        
        
        return action

    # 學習， 更新Q表中的值
    def learn(self, s, a, r, s_):
        self.check_state_exist(s_)  # 檢測q_table中是否存在s_

        q_predict = self.q_table.loc[s,a]  # 根據Q表得到的估計(predict) 值

        if s_ != 'terminal' : # 下個state 不是終止符
            # q_target = r + self.gamma * self.q_table[s_,:].max()
            q_target = r + self.gamma * self.q_table.loc[s_, :].max() # r ->reward gama 折扣因子
        else:
            q_target = r # 下個state是終止符

        
        # 更新Q表中的 state-action值
        self.q_table.loc[s,a] += self.lr * (q_target-q_predict)