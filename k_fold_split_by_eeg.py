from sklearn.model_selection import StratifiedKFold,GroupKFold
import pandas as pd

source_csv_path = r'D:\胡鹏\睡眠分期模型论文\sleep_recheck_data_aug_n1_add_rem_for_paper_5_fold_20250909_add_base_info.csv'
target_csv_path = r'D:\胡鹏\睡眠分期模型论文\sleep_recheck_data_aug_n1_add_rem_for_paper_5_fold_20250909_add_base_info1.csv'


def get_fold(n_fold=5):

    data = pd.read_csv(source_csv_path)
    ### 帮我看看这里存在了NaN
    print(data.isnull().sum())

    folds = data.copy()
    group_kfold  = GroupKFold(n_splits=n_fold)
    for n, (train_index, val_index) in enumerate(group_kfold.split(folds, groups=folds['name'])):
            folds.loc[val_index, 'fold'] = int(n)
    return folds

data = get_fold(5)
data.to_csv(target_csv_path, index=False)