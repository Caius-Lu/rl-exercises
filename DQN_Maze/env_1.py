#-*- coding: UTF-8 -*-


'''
Q Learning 例子的MAze(迷宫) 环境
黄色圆形 ： 机器人
红色方形 ： 炸弹    [reward = -1]
绿色方形 ： 宝藏    [reward = +1]
其他方形 ： 平地    [reward = 0]
'''

import sys
import time

import numpy as np

if sys.version_info.major == 2: # 如果python的版本为2
    import Tkinter as  tk
else:
    import tkinter as  tk


WIDTH = 4 # 迷宫的宽度
HEIGHT = 3 # 迷宫的高度
UNIT = 40 # 每个方块的大小(像素值)



class Maze(tk.Tk, object):
    def __init__(self):
        super(Maze,self).__init__()
        self.action_space = ['u','d','l','r']  # 上，下，左，右 四个action（动作）

        self.n_actions = len(self.action_space)  # action的数目
        self.n_features = 2 # state/observation里的特征数目 
        self.title('Q Learning')
        self.geometry('{0}x{1}'.format(WIDTH*UNIT, HEIGHT*UNIT))

        # Tkinter 的几何形状
        self.build_maze()
    # 创建迷宫
    def build_maze(self):
        # 创建画布
        self.canvas = tk.Canvas(self, bg='white',
                                width=WIDTH*UNIT+40,
                                height=HEIGHT*UNIT)

        # 绘制横纵方格线
        for c in range(0,WIDTH*UNIT, UNIT):
            x0,y0,x1,y1 = c,0,c, HEIGHT*UNIT
            self.canvas.create_line(x0,y0,x1,y1) # 畫豎線
        
        for r in range(0,HEIGHT*UNIT,UNIT):
            x0,y0,x1,y1 = 0,r,WIDTH*UNIT,r
            self.canvas.create_line(x0,y0,x1,y1) # 畫橫線
        
        # 零點（左上角）
        origin = np.array([20,20])
        
        # 創建我們的探索者，機器人 （robot）
        robot_center = origin+np.array([0,UNIT*2])
        self.robot = self.canvas.create_oval(robot_center[0]-15, robot_center[1]-15,
                                            robot_center[0]+15,robot_center[1]+15,fill='yellow')
        # 炸彈 1
        bomb1_center = origin + UNIT

        self.bomb1 = self.canvas.create_rectangle(
                                        bomb1_center[0]-15, bomb1_center[1]-15,
                                        bomb1_center[0]+15,bomb1_center[1]+15,
                                        fill='red'
        )
        # 炸彈 2
        bomb2_center = origin + np.array([UNIT * 3,UNIT])

        self.bomb2 = self.canvas.create_rectangle(
                                        bomb2_center[0]-15, bomb2_center[1]-15,
                                        bomb2_center[0]+15,bomb2_center[1]+15,
                                        fill='red'
        )
        # 寶藏
        treasure_center = origin + np.array([UNIT*3,0])
    
        self.treasure = self.canvas.create_rectangle(
                                        treasure_center[0]-15, treasure_center[1]-15,
                                        treasure_center[0]+15,treasure_center[1]+15,
                                        fill='green'
        )
        self.canvas.pack()
        
    # 重置 （遊戲重新開始，將機器人放到左下角）

    def reset(self):
        self.update()
        time.sleep(0.5)
        self.canvas.delete(self.robot)  # 刪去機器人clear
        # 重新創建機器人
        # 零點（左上角）
        origin = np.array([20,20])
        
        # 創建我們的探索者，機器人 （robot）
        robot_center = origin+np.array([0,UNIT*2])
        self.robot = self.canvas.create_oval(robot_center[0]-15, robot_center[1]-15,
                                            robot_center[0]+15,robot_center[1]+15,
                                            fill='yellow')

        # 返回觀測（observation)

        return (np.array(self.canvas.coords(self.robot)[:2])-np.array(self.canvas.coords(self.treasure)[:2]) /(HEIGHT*UNIT))
    # 走一步
    def step(self,action):
        s = self.canvas.coords(self.robot)
        base_action = np.array([0,0])
        if action == 0: # 上
            if s[1] > UNIT:
                base_action[1] -= UNIT
        elif action == 1: # 下
            if s[1] <(HEIGHT-1)* UNIT:
                base_action[1] += UNIT
        elif action == 2: #向右
            if s[0] <(WIDTH-1)* UNIT:
                base_action[0] += UNIT
        elif action == 3: # 左
            if s[0] >UNIT:
                base_action[0] -= UNIT
        # 移動機器人
        self.canvas.move(self.robot, base_action[0],base_action[1])

        s_ = self.canvas.coords(self.robot) # 下一個state

        # 獎勵機制

        if s_ == self.canvas.coords(self.treasure):
    
            reward = 1 # 找到寶藏，獎勵為1
            done = True
            s_ = 'terminal'  # 終止
            print('找到寶藏， 好棒！！！')
        elif s_ == self.canvas.coords(self.bomb1):
            print('s_ == self.canvas.coords(self.treasure) : %s' %(s_ == self.canvas.coords(self.bomb1)))
            reward = -1 # 踩到炸彈， 獎勵為-1
            done = True
            s_ = 'terminal'  # 終止
            print("炸彈 1 爆炸 ...")
        elif s_ == self.canvas.coords(self.bomb2):
            print('s_ == self.canvas.coords(self.treasure) : %s' %(self.canvas.coords(self.bomb2)))
            reward = -1 # 踩到炸彈， 獎勵為-1
            done = True
            s_ = 'terminal'  # 終止
            print("炸彈 2 爆炸 ...")
        else :
            reward =0
            done = False

        s_ = (np.array(s_[:2])-np.array(self.canvas.coords(self.treasure)[:2])) / (HEIGHT*UNIT)
        #s_ = (np.array(state_[:2]) - np.array(self.canvas.coords(self.treasure)[:2])) / (HEIGHT * UNIT)
        return s_, reward, done
    # 更新方法
    def render(self):
        time.sleep(0.1)
        self.update()
    



