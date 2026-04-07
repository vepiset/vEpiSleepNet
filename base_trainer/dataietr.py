import random
import copy
import numpy as np

from utils.logger import logger
import csv
import os


class AlaskaDataIter():
    def __init__(self, df,
                 training_flag=True, shuffle=True):

        self.training_flag = training_flag
        self.shuffle = shuffle
        self.raw_data_set_size = None


        self.df = df
        logger.info(' contains%d samples' % len(self.df))
        logger.info(' contains %d wake samples' % (np.sum(self.df['target'] == 0)))
        logger.info(' contains %d n1 samples' % (np.sum(self.df['target'] == 1)))
        logger.info(' contains %d n2 samples' % (np.sum(self.df['target'] == 2)))
        logger.info(' contains %d n3 samples' % (np.sum(self.df['target'] == 3)))
        logger.info(' contains %d rem samples' % (np.sum(self.df['target'] == 4)))

        if training_flag:
            # sample there
            self.df = self.filter(self.df)

        logger.info(' After filter contains%d samples' % len(self.df))
        logger.info(' contains %d wake samples' % (np.sum(self.df['target'] == 0)))
        logger.info(' contains %d n1 samples' % (np.sum(self.df['target'] == 1)))
        logger.info(' contains %d n2 samples' % (np.sum(self.df['target'] == 2)))
        logger.info(' contains %d n3 samples' % (np.sum(self.df['target'] == 3)))
        logger.info(' contains %d rem samples' % (np.sum(self.df['target'] == 4)))

        self.leads_nm = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5',
                         'T6',
                         'Fz', 'Cz', 'Pz',
                         'PG1', 'PG2', 'A1', 'A2',
                         'EKG1', 'EKG2', 'EMG1',
                         'EMG2', 'EMG3', 'EMG4']
        
        self.leads_nm_21 = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5',
                    'T6','Fz', 'Cz', 'Pz','A1', 'A2']

        self.leads_dict = {value: index for index, value in enumerate(self.leads_nm)}


        self.left_brain = ['Fp1', 'F3', 'C3', 'P3', 'O1', 'T5', 'T3', 'F7']
        self.right_brain = ['Fp2', 'F4', 'C4', 'P4', 'O2', 'T6', 'T4', 'F8']
        self.centre_line = ['Fz','Cz','Pz']

    def filter(self, df):
        # df = copy.deepcopy(df)
        # wake_indx = df['target'] == 0
        # n1_indx = df['target'] == 1
        # n2_indx = df['target'] == 2
        # n3_indx = df['target'] == 3
        # wake_df = df[wake_indx]
        # n1_df = df[n1_indx]
        # n1_df = n1_df.sample(n=1.2*len(n1_df),replace=True)
        # n2_df = df[n2_indx]
        # n3_df = df[n3_indx]
        # n3_df = n3_df.sample(n=1.2*len(n3_df),replace=True)

        
        # dst_df = wake_df
        # for i in range(1):
        #     dst_df = dst_df._append(n1_df)
        #     dst_df = dst_df._append(n2_df)
        #     dst_df = dst_df._append(n3_df)
        # dst_df.reset_index()
        # return dst_df
        return df

    def __getitem__(self, item):
        return self.single_map_func(self.df.iloc[item], self.training_flag)

    def __len__(self):
        return len(self.df)

    def norm(self, wave):

        # leads_nm_21 = self.leads_nm_21
        # lead_indx_21 = [self.leads_dict[x] for x in leads_nm_21]
        # waves_21 = wave[lead_indx_21]
        # waves_21 = waves_21 / 1e-6
        #     return waves_21
        wave[:23, ...] = wave[:23, ...] / 1e-6
        # wave[23:, ...] = wave[23:, ...] * 1e-3

        # # 心电和肌电
        # heart_wave = wave[23, :] - wave[24, :]
        # muscle_wave1 = wave[25, :] - wave[26, :]
        # muscle_wave2 = wave[27, :] - wave[28, :]
        # heart_muscle = np.stack([heart_wave, muscle_wave1, muscle_wave2], axis=0)
        # wave_26 = np.concatenate([wave[:23, ...], heart_muscle], axis=0)
        wave_23 = wave[:23, :]

        return wave_23

    def roll(self, waves, strength=2000 // 2):

        start = random.randint(-strength, strength)
        waves = np.roll(waves, start, axis=1)

        return waves

    def xshuffle(self, wave):

        # 获取数组的形状
        n_channels, n_samples = wave.shape

        # 创建一个包含0到n_channels-1的数组，表示通道的索引
        channel_indices = np.arange(n_channels)

        # 将通道索引数组进行shuffle
        np.random.shuffle(channel_indices)

        # 对原始数组进行0通道shuffle
        shuffled_wave = wave[channel_indices]

        return shuffled_wave

    def avg_lead(self, waves):

        # copy一份，防止原地修改
        waves = copy.deepcopy(waves)

        meadn = np.mean(waves[21:23, :], axis=0)
        data = waves[:19, :] - meadn
        data = data/1e-6

        return data

    def union_polor_lead(self, waves):
        waves = copy.deepcopy(waves)

        left_leads = self.left_brain
        right_leads = self.right_brain
        a1_lead = ['A1']
        a2_lead = ['A2']

        left_lead_indx = [self.leads_dict[x] for x in left_leads]
        right_leads_indx = [self.leads_dict[x] for x in right_leads]
        a1_lead_indx = [self.leads_dict[x] for x in a1_lead]
        a2_lead_indx = [self.leads_dict[x] for x in a2_lead]
        left_lead = waves[left_lead_indx] - waves[a1_lead_indx]
        right_lead = waves[right_leads_indx] - waves[a2_lead_indx]

        data = np.concatenate([left_lead, right_lead], axis=0)
        return data

    def bipolar_lead(self, waves):
        waves = copy.deepcopy(waves)

        left_leads = self.left_brain
        right_leads = self.right_brain

        leads = []
        for i in range(len(left_leads)):
            if i < len(left_leads) - 1:
                tmp_lead = waves[self.leads_dict[left_leads[i]]] - waves[self.leads_dict[left_leads[i + 1]]]
            else:
                tmp_lead = waves[self.leads_dict[left_leads[i]]] - waves[self.leads_dict[left_leads[0]]]
            leads.append(tmp_lead)

        for i in range(len(right_leads)):
            if i < len(right_leads) - 1:
                tmp_lead = waves[self.leads_dict[right_leads[i]]] - waves[self.leads_dict[right_leads[i + 1]]]
            else:
                tmp_lead = waves[self.leads_dict[right_leads[i]]] - waves[self.leads_dict[right_leads[0]]]
            leads.append(tmp_lead)

        data = np.concatenate([leads], axis=0)

        return data

    def lead(self, waves):

        avg_lead = self.avg_lead(waves)
        union_polor_lead = self.union_polor_lead(waves)
        bipolor_lead = self.bipolar_lead(waves)

        return avg_lead, union_polor_lead, bipolor_lead
    
    def minus_lead_of_a1_a2(self,waves):
        waves = copy.deepcopy(waves)
        left_leads = self.left_brain
        right_leads = self.right_brain
        middle_leads = self.centre_line
        a1_lead = ['A1']
        a2_lead = ['A2']

        left_lead_indx = [self.leads_dict[x] for x in left_leads]
        right_leads_indx = [self.leads_dict[x] for x in right_leads]
        middle_leads_indx = [self.leads_dict[x] for x in middle_leads]
        a1_lead_indx = [self.leads_dict[x] for x in a1_lead]
        a2_lead_indx = [self.leads_dict[x] for x in a2_lead]
        left_lead = waves[left_lead_indx] - waves[a1_lead_indx]
        right_lead = waves[right_leads_indx] - waves[a2_lead_indx]
        middle_lead = waves[middle_leads_indx] - waves[a1_lead_indx]

        data = np.concatenate([left_lead, right_lead,middle_lead], axis=0)
        return data


    def single_map_func(self, dp, is_training):
        """Data augmentation function."""
        fname = dp['file_path']
        label = dp['target']
        try:
            waves = np.load(fname)
            # age_feature = np.array(dp['age'], dtype=float)
            # age_feature = np.expand_dims(age_feature, axis=0)
        except:
            print("=====fname:", fname)
            # waves = np.zeros(shape=[29, 2500])
            # label = 0
            #base_feature = np.array([-1.0] * 6, dtype=float)
            #video_feature = np.array([0.0] * 6, dtype=float)

        waves = self.norm(waves)  ##23导联
        standard_channel_minus_a1_a2 = self.minus_lead_of_a1_a2(waves)

        # avg_lead = self.avg_lead(waves)
        # waves = avg_lead

        # avg_lead, union_polor_lead, bipolor_lead = self.lead(waves)

        # if is_training and random.uniform(0, 1) < 1.:
        #     waves[:19, :] = self.xshuffle(waves[:19, :])
        #     avg_lead = self.xshuffle(avg_lead)
        #     union_polor_lead = self.xshuffle(union_polor_lead)
        #     bipolor_lead = self.xshuffle(bipolor_lead)
        waves_19 = waves[:19, :]
        waves = np.concatenate([waves_19, standard_channel_minus_a1_a2], axis=0)

        #if is_training:

           # if random.uniform(0, 1) < 1.:
            #    waves = self.roll(waves)

        label = np.expand_dims(label, -1)

        C, L = waves.shape

        if L < 15000:
            waves = np.pad(waves, ((0, 0), (0, 15000 - L)), 'constant', constant_values=0)
        elif L > 15000:
            waves = waves[:, :15000]

        ### select 10 channel（Fp1、Fp2、Fz、Cz、C4、A1、A2、C3、O1、O2）
        # selected_channels = ['F3','F4','C4','A1','A2','C3','O1','O2']
        # selected_waveforms = waves[[self.leads_nm.index(ch) for ch in selected_channels], :]
        # waves = selected_waveforms
        waves = np.ascontiguousarray(waves)
        return waves, label
