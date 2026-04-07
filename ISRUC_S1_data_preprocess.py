import numpy as np
from os import path, makedirs
import mne
import os

# 路径设置
path_RawData = './data/ISRUC_S1/RawData/'
path_output = './data/ISRUC_S1/PerSegment_8ch/'
# 定义两种可能的通道命名方案
channel_variants = [
    ['C3_A2', 'C4_A1', 'F3_A2', 'F4_A1', 'O1_A2', 'O2_A1', 'LOC_A2', 'ROC_A1'],  # A参考方案
    ['C3_M2', 'C4_M1', 'F3_M2', 'F4_M1', 'O1_M2', 'O2_M1', 'LOC_M2', 'ROC_M1']   # M参考方案
]
target_sfreq = 200
epoch_length = 30
samples_per_epoch = target_sfreq * epoch_length
ignore_last = 30

# 创建输出目录
os.makedirs(path_output, exist_ok=True)

def find_available_channels(raw):
    """检查并返回存在的通道命名方案"""
    available_channels = raw.ch_names
    # 检查A参考方案有多少通道存在
    a_match_count = sum(1 for ch in channel_variants[0] 
                       if ch in available_channels or 
                          ch.replace('_', '-') in available_channels)
    
    # 检查M参考方案有多少通道存在
    m_match_count = sum(1 for ch in channel_variants[1] 
                       if ch in available_channels or 
                          ch.replace('_', '-') in available_channels)
    
    # 选择匹配数量最多的命名方案
    if a_match_count >= m_match_count and a_match_count > 0:
        print(f"Using A-reference channels ({a_match_count}/8 exist)")
        return channel_variants[0]
    elif m_match_count > 0:
        print(f"Using M-reference channels ({m_match_count}/8 exist)")
        return channel_variants[1]
    else:
        print("Warning: No channel variant fully present, using A-reference as default")
        return channel_variants[0]  # 默认使用A参考

def get_channel_name_with_variants(raw, base_name):
    """
    根据可能的变体获取通道名称
    尝试不同分隔符(_/-)和不同参考电极(A1/M1, A2/M2)
    """
    # 可能的命名变体
    variants = [
        base_name,                     # 原始名称
        base_name.replace("_", "-"),   # 下划线变连字符
        base_name.replace("A1", "M1").replace("A2", "M2"),   # A参考变M参考
        base_name.replace("A1", "M1").replace("A2", "M2").replace("_", "-")  # 同时变参考和分隔符
    ]
    
    # 检查哪些变体实际存在于数据中
    for variant in variants:
        if variant in raw.ch_names:
            return variant
    
    # 如果找不到任何匹配，尝试部分匹配（不区分大小写）
    lower_names = [name.lower() for name in raw.ch_names]
    for variant in variants:
        if variant.lower() in lower_names:
            return raw.ch_names[lower_names.index(variant.lower())]
    
    return None  # 没有找到匹配项

def read_psg(path_RawData, sub_id, target_sfreq, ignore=30):
    """
    读取PSG数据并返回片段，自动处理A/M参考和分隔符变体
    """
    edf_file = path.join(path_RawData, f'{sub_id}', f'{sub_id}.edf')
    
    try:
        raw = mne.io.read_raw_edf(edf_file, preload=True, verbose=False)
    except Exception as e:
        print(f"Error reading EDF for subject {sub_id}: {e}")
        return None
    
    # 检查并调整采样率
    if abs(raw.info['sfreq'] - target_sfreq) > 1:
        print(f"Subject {sub_id}: Resampling from {raw.info['sfreq']}Hz to {target_sfreq}Hz")
        raw.resample(target_sfreq)
    
    # 确定使用哪种通道命名方案
    selected_scheme = find_available_channels(raw)
    
    # 获取实际存在的通道名称（处理不同变体）
    actual_channels = []
    for base_name in selected_scheme:
        actual_name = get_channel_name_with_variants(raw, base_name)
        if actual_name:
            actual_channels.append(actual_name)
        else:
            actual_channels.append(base_name)  # 保持原始名称用于错误报告
            print(f"Subject {sub_id}: Channel '{base_name}' not found in any variant")
    
    # 获取所有可用通道名称
    available_channels = raw.ch_names
    
    # 收集通道数据，对缺失通道填充0
    all_channels_data = []
    for i, ch_name in enumerate(actual_channels):
        if ch_name in available_channels:
            ch_data, _ = raw[raw.ch_names.index(ch_name)]
        else:
            # 对于缺失通道，创建全0数据
            ch_data = np.zeros((1, raw.n_times))
            print(f"Subject {sub_id}: Filling missing channel '{selected_scheme[i]}' (as '{ch_name}') with zeros")
        all_channels_data.append(ch_data)
    
    # 合并所有通道数据
    data = np.vstack(all_channels_data)
    
    # 应用滤波器
    raw_filtered = mne.io.RawArray(data, mne.create_info(actual_channels, raw.info['sfreq'], 'eeg'))
    raw_filtered.notch_filter(50)  # 50Hz陷波滤波器
    raw_filtered.filter(0.3, 50)    # 0.3-50Hz带通滤波器
    data_filtered, _ = raw_filtered.get_data(return_times=True)
    
    # 计算完整的epoch数量
    n_epochs = data_filtered.shape[1] // samples_per_epoch
    
    # 重构为(通道数, epoch数量, 每个epoch样本数)
    if n_epochs <= ignore:
        print(f"Warning: Subject {sub_id} has only {n_epochs} epochs, which is <= ignore count {ignore}")
        data_reshaped = np.zeros((len(selected_scheme), 0, samples_per_epoch))
    else:
        data_reshaped = data_filtered[:, :n_epochs * samples_per_epoch].reshape(
            len(selected_scheme), n_epochs, samples_per_epoch
        )
        # 忽略最后30个epoch
        data_reshaped = data_reshaped[:, :-ignore]
    
    # 转置为(epoch数量, 通道数, 每个epoch样本数)
    return data_reshaped.transpose(1, 0, 2) * 1e6  # 转换为微伏

def read_label(path_RawData, sub_id, ignore=30):
    """
    读取睡眠阶段标签
    """
    file_path = path.join(path_RawData, f'{sub_id}', f'{sub_id}_1.txt')
    
    if not os.path.exists(file_path):
        # 尝试备选文件名
        alt_file_path = path.join(path_RawData, f'{sub_id}', f'label_{sub_id}.txt')
        if os.path.exists(alt_file_path):
            file_path = alt_file_path
        else:
            print(f"Error: Label file not found for subject {sub_id}")
            return None
    
    try:
        with open(file_path) as f:
            # 读取所有行并转换为整数，忽略空行和非数值行
            label = []
            for line in f:
                stripped_line = line.strip()
                if stripped_line and stripped_line != '':  # 跳过空行
                    try:
                        label.append(int(stripped_line))
                    except ValueError:
                        # 尝试处理可能的小数情况
                        try:
                            label.append(int(float(stripped_line)))
                        except:
                            print(f"Warning: Invalid label value '{stripped_line}' in {file_path}")
            label = np.array(label)
            
            # 确保标签数量与数据epoch数量匹配
            if len(label) > ignore:
                return label[:-ignore]
            else:
                print(f"Warning: Subject {sub_id} has only {len(label)} labels, which is <= ignore count {ignore}")
                return None
    except Exception as e:
        print(f"Error reading label file for subject {sub_id}: {e}")
        return None

# 主处理流程
for sub in range(1, 101):  # 处理所有受试者
    print('#' * 80)
    print(f'Processing subject {sub}')
    
    # 读取标签
    label = read_label(path_RawData, sub, ignore_last)
    if label is None or len(label) == 0:
        print(f"Skipping subject {sub} due to label issues")
        continue
    
    # 读取PSG数据，自动检测命名方案
    psg = read_psg(path_RawData, sub, target_sfreq, ignore_last)
    if psg is None or len(psg) == 0:
        print(f"Skipping subject {sub} due to PSG reading issues")
        continue
    
    # 标签映射: 0-Wake, 1-N1, 2-N2, 3-N3, 5-REM → 5变为4(REM)
    label[label == 5] = 4
    
    # 确保标签和PSG片段数量匹配
    if len(label) != len(psg):
        min_len = min(len(label), len(psg))
        print(f"Warning: Mismatch in label ({len(label)}) and PSG ({len(psg)}) lengths. Using min length {min_len}.")
        label = label[:min_len]
        psg = psg[:min_len]
    
    print(f'Subject {sub}: Label count={len(label)}, PSG epochs={len(psg)}')
    
    # 处理每个片段
    for i in range(len(psg)):
        # 构造文件名
        fname = f"ISRUC_S3_sub{sub}_{i+1:03d}__{int(label[i])}.npy"
        save_path = path.join(path_output, fname)
        
        # 保存当前片段 - 形状为(8, 6000)的多通道数据
        np.save(save_path, psg[i])
    
    print(f'Subject {sub} complete. Saved {len(psg)} segments to {path_output}')

print('All processing completed!')