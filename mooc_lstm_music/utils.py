# -*- coding: utf-8 -*-
'''

'''
import os
import subprocess
from music21 import converter, instrument, note, chord # 音符和和弦的类

import pickle # 
import glob  # 用于读取文件




def convertMidi2Mp3():
    '''
    将神经网络生成的MIDI文件 转为MP3文件
    '''
    input_file = '1.mid'
    output_file = 'output.mp3'

    assert os.path.exists(input_file)

    print("Converting %s to Mp3" % input_file)

    # 用timidity软件生成mp3文件

    command = 'timidity {} -0w -o - |  ffmpeg -i - -acodec libmp3lame - ab 64k {}'.format(input_file,output_file)

    # 运行这个命令
    subprocess.call(command,shell=True)

    print("Convert.  Generate File  is  %s" % output_file)


def get_notes():
    '''
    从 music _midi 目录中所有MIDI文件里读取note(音符) 和chord(和弦)
    Note 样例： A,B, A#, B#, G#, E,...
    Chord 样例： [B4,B5,G#5],[c5 E5]...
    因为 Chord 就是多个 Note的集合， 所以我们把他们简单的统称为“NOTE”

    '''
    notes = []

    # glob : 匹配所有符合条件的文件，并且以list的形式返回
    for file in glob.glob("music_midi/*.mid"):
        stream = converter.parse(file)

        # 获取所有乐器部分
        parts = instrument.partitionByInstrument(stream)

        if parts: # 如果有乐器部分, 取第一个乐器部分
            notes_to_parse = parts.parts[0].recurse()
        
        else:
            notes_to_parse = stream.flat.notes
        
        # 打印出每一个元素
        for element in notes_to_parse:

            # 如果是Note 类型， 那么取它的音调（pitch）
            if isinstance(element, note.Note): # 判断是不是它的类
                # 格式例如： E6
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                # 将音符转为数字格式例如： 4.15.7
                notes.append('.'.join(str(n) for n in element.normalOrder))

        # 将数据写入  data/notes 文件
        with open('data/notes','wb')  as filepath:
            pickle.dump(notes,filepath)
        
        return notes

def create_music(prediction):
    '''
    用神经网络“预测” 的音乐数据来生成MIDI文件，在转成MP3文件
    '''

    offset = 0 # 偏移
    output_notes=[]
    # 生成 Note(音符) 或者Chord(和弦) 对象
    for data in prediction:
        # 是 Chord 格式，例如：4.15.7
        if('.' in data ) or data.isdigit():
            notes_in_chord = data.split('.')
            notes = []

            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano() # 乐器 用钢琴

                notes.append(new_note)
            new_chord = chord.Chord(notes)
            new_chord.offset=offset
            output_notes.append(new_chord)
        # 是 note
        else:

            new_note = note.Note(data) 
            new_note.offset = offset
            new_note.storedInstrument =instrument.Piano()
            output_notes.append(new_note)
        
        # 每次迭代 都将偏移增加， 这样才不会交叠覆盖
        offset+=0.5

    # 创建音乐流（stream)
    midi_stream = stream.Stream(output_notes)

    # 写入MIDI文件
    midi_stream.write('midi', fp='output.mid')
    # 将生成的文件转化为Mp3




    