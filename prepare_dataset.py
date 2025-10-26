import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
import logging


def prepare_datasets():
    train_csv = '../breast_data/metadata/train.csv'
    val_csv = '../breast_data/metadata/val.csv'
    test_csv = '../breast_data/metadata/test.csv'

    # Load CSVs
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    # Drop rows with NaN or invalid birads
    for df, name in [(train_df, 'train'), (val_df, 'val'), (test_df, 'test')]:
        initial_len = len(df)
        df.dropna(subset=['birads'], inplace=True)
        df = df[df['birads'].apply(lambda x: isinstance(x, (int, float)) and not np.isnan(x))]
        logging.info(f"{name}.csv: Dropped {initial_len - len(df)} rows with NaN/invalid birads")

    # Add data_split column
    train_df['data_split'] = 'train'
    val_df['data_split'] = 'val'
    test_df['data_split'] = 'test'

    # Merge all datasets
    combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # Filter out BIRADS 1, 3, 4
    initial_len = len(combined_df)
    combined_df = combined_df[~combined_df['birads'].isin([1, 3, 4])]
    logging.info(f"Filtered out BIRADS 1, 3, 4: Dropped {initial_len - len(combined_df)} rows")

    # Remap BIRADS labels: 2→0, 5→1, 6→2
    label_map = {2: 0, 5: 1, 6: 2}
    combined_df['birads'] = combined_df['birads'].map(label_map)

    # 5-fold cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_data = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(combined_df, combined_df['birads'])):
        train_df = combined_df.iloc[train_idx].reset_index(drop=True)
        val_df = combined_df.iloc[val_idx].reset_index(drop=True)
        fold_data.append((train_df, val_df))

    return fold_data

# def prepare_datasets():
#     train_csv = '/data/new/br_data/metadata/train.csv'
#     val_csv = '/data/new/br_data/metadata/val.csv'
#     test_csv = '/data/new/br_data/metadata/test.csv'

#     # Load CSVs
#     train_df = pd.read_csv(train_csv)
#     val_df = pd.read_csv(val_csv)
#     test_df = pd.read_csv(test_csv)

#     # Drop rows with NaN or invalid birads
#     for df, name in [(train_df, 'train'), (val_df, 'val'), (test_df, 'test')]:
#         initial_len = len(df)
#         df.dropna(subset=['birads'], inplace=True)
#         df = df[df['birads'].apply(lambda x: isinstance(x, (int, float)) and not np.isnan(x))]
#         logging.info(f"{name}.csv: Dropped {initial_len - len(df)} rows with NaN/invalid birads")

#     # Add data_split column
#     train_df['data_split'] = 'train'
#     val_df['data_split'] = 'val'
#     test_df['data_split'] = 'test'

#     # Merge all datasets
#     combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

#     # Remap BIRADS labels: 1→0, 2→1, 3→2, 4→3, 5→4, 6→5
#     label_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
#     combined_df['birads'] = combined_df['birads'].map(label_map)

#     # Filter out BIRADS 3 and 4 (classes 2 and 3)
#     initial_len = len(combined_df)
#     combined_df = combined_df[~combined_df['birads'].isin([2, 3])]
#     logging.info(f"Filtered out BIRADS 3 and 4: Dropped {initial_len - len(combined_df)} rows")

#     # 5-fold cross-validation
#     skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
#     fold_data = []

#     for fold, (train_idx, val_idx) in enumerate(skf.split(combined_df, combined_df['birads'])):
#         train_df = combined_df.iloc[train_idx].reset_index(drop=True)
#         val_df = combined_df.iloc[val_idx].reset_index(drop=True)
#         fold_data.append((train_df, val_df))

#     return fold_data