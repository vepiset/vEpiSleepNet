import numpy as np
from os import path, makedirs
import mne
import os

####################################################################################################
# Path and channels setting
path_RawData   = './data/ISRUC_S3/RawData/'
path_output    = './data/ISRUC_S3/PerSegment_C4A1/'
single_channel = 'C4_A1'  # 指定使用单个通道
channels = ['C3_A2', 'C4_A1', 'F3_A2', 'F4_A1', 'O1_A2', 'O2_A1', 'LOC_A2', 'ROC_A1','X1', 'X2']
####################################################################################################

# 创建输出目录
if not os.path.exists(path_output):
    makedirs(path_output)

def read_psg(path_RawData, sub_id, channel_name, resample_freq=100, ignore=30):
    # 使用单个通道名称
    channel_name = channel_name.replace("_", "-")  # 将下划线替换为连字符
    
    # 读取EDF文件，仅加载指定通道
    data = mne.io.read_raw_edf(
        path.join(path_RawData, f'{sub_id}', f'{sub_id}.edf'),
        preload=True,
        include=[channel_name]
    )
    
    # 应用滤波器
    data.notch_filter(50)  # 50Hz陷波滤波器
    data.filter(0.3, 50)   # 0.3-50Hz带通滤波器
    
    # 重采样到100Hz
    data.resample(resample_freq)
    
    # 获取数据并重塑为适合处理的形状
    data_select = data.get_data(picks=[channel_name])
    
    # 每30秒(3000个点)一个epoch
    n_epochs = data_select.shape[1] // 3000
    data_select_re = data_select[:, :n_epochs*3000].reshape(1, n_epochs, 3000)
    data_select_final = data_select_re[:, :-ignore]  # 忽略最后30个epoch
    
    print(f"Channel {channel_name} shape: {data_select.shape} -> {data_select_re.shape} -> {data_select_final.shape}")
    return data_select_final.squeeze(0) * 1e6  # 转换为微伏并压缩空维度


def read_label(path_RawData, sub_id, ignore=30):
    label = []
    file_path = path.join(path_RawData, f'{sub_id}', f'{sub_id}_1.txt')
    
    try:
        with open(file_path) as f:
            for line in f:
                if line.strip():  # 跳过空行
                    label.append(int(line.strip()))
            # 确保标签数量与数据epoch数量匹配
            return np.array(label[:len(label)-ignore])
    except FileNotFoundError:
        print(f"Error: Label file not found at {file_path}")
        return np.array([])
    except Exception as e:
        print(f"Error reading label file: {e}")
        return np.array([])


####################################################################################################
'''
处理流程:
1. 每个受试者只提取C4_A1通道数据
2. 保存每个30秒片段为单独的npy文件
3. 文件名格式: ISRUC_S3_sub{subject_id}_{segment_id:03d}__{label}.npy
'''

for sub in range(1, 11):  # 处理前10个受试者
    print('#'*80)
    print(f'Processing subject {sub}')
    
    # 读取标签
    label = read_label(path_RawData, sub)
    if len(label) == 0:
        print(f"Skipping subject {sub} due to label reading error")
        continue
    
    # 读取PSG数据 (仅C4_A1通道)
    psg = read_psg(path_RawData, sub, single_channel)
    
    # 标签映射: 0-Wake, 1-N1, 2-N2, 3-N3, 5-REM → 5变为4(REM)
    label[label == 5] = 4
    
    print(f'Subject {sub}: Label count={len(label)}, PSG epochs={len(psg)}')
    
    # 确保标签和PSG片段数量匹配
    if len(label) != len(psg):
        min_len = min(len(label), len(psg))
        print(f"Warning: Mismatch in label ({len(label)}) and PSG ({len(psg)}) lengths. Using min length {min_len}.")
        label = label[:min_len]
        psg = psg[:min_len]
    
    # 处理每个片段
    for i in range(len(psg)):
        # 构造文件名
        fname = f"ISRUC_S3_sub{sub}_{i+1:03d}__{int(label[i])}.npy"
        save_path = path.join(path_output, fname)
        
        # 保存当前片段 - 形状为(3000,)的一维数组
        np.save(save_path, psg[i])
    
    print(f'Subject {sub} complete. Saved {len(psg)} segments to {path_output}')

print('All processing completed!')