# -*- coding:UTF-8 -*-
'''
遊戲的主程序，調用機器人的Q Learning 決策大腦和Maze 環境

'''
from env import Maze
from q_learning import QLearning


def update():
    for episode in range(100):
        # 初始化 state狀態
        state = env.reset()
        print('state:',state)
        step_count = 0 # 記錄走過的步數

        while True:
            # 更新可視化環境
            env.render()
            # RL 大腦根據 state 挑選 action
            action = RL.choose_action(str(state))
            # 探索者在環境中實施這個action，併得到環境返回的下一個state，reward和done (是否踩到炸彈或者找到寶藏)
            state_, reward ,done = env.step(action)

            step_count += 1 # 增加步數
            
            # RL 這個序列（state,action,reward,state_)中學習
            RL.learn(str(state), action, reward, str(state_))


            # 將下一個state 的值傳到下一次循環
            state = state_

            # 如果踩到炸彈或者找到寶藏，這回合就結束啦
            if done:
                print('回合{} 結束 .總步數 :{} \n '.format(episode+1,step_count))
                break
        print('\n Q表 ：')
        print(RL.q_table)
        
    #  結束遊戲併關閉窗口
    print("遊戲結束")
    env.destroy()


if __name__ == "__main__":
    # 創建環境 env和 RL
    env = Maze()
    RL = QLearning(actions=list(range(env.n_actions)))


    # 開始可視化環境
    env.after(100,update)
    env.mainloop()

    print('\n Q表 ：')
    print(RL.q_table)