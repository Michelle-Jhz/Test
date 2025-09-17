import gc
import warnings
warnings.filterwarnings('ignore')
import scipy as sp
import numpy as np
import pandas as pd
pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)
from tqdm.auto import tqdm
import itertools
trainData_parquet = 'Sample_Data/train_sample.parquet'
trainLabel_parquet = 'Sample_Data/train_sample_label.parquet'
from dateutil.relativedelta import relativedelta

def get_difference(data, num_features):
    df1 = []
    customer_ids = []
    for customer_id, df in tqdm(data.groupby(['customer_ID'])):
        # Get the differences
        diff_df1 = df[num_features].diff(1).iloc[[-1]].values.astype(np.float32)
        # Append to lists
        df1.append(diff_df1)
        customer_ids.append(customer_id)
    # Concatenate
    df1 = np.concatenate(df1, axis = 0)
    # Transform to dataframe
    df1 = pd.DataFrame(df1, columns = [col + '_diff1' for col in df[num_features].columns])
    # Add customer id
    df1['customer_ID'] = customer_ids
    return df1

# For 3M and 6M, we do not need to calculate std and min max last???
# Categorical data better approach
# Nah in some columns

def calc_data_stats(df, num_features, cat_features, name = ''):
    print('calc stats')
    df_num_agg = df.groupby("customer_ID")[num_features].agg(['mean', 'std', 'min', 'max', 'skew', 'last'])
    df_num_agg.columns = ['_'.join(x) + name for x in df_num_agg.columns]
    '''for f in tqdm(num_features):
        df_num_agg[f + '_' + 'kurt'] = df.groupby('customer_ID')[f].apply(pd.DataFrame.kurt)
    '''
    df_num_agg.reset_index(inplace = True)
    df_cat_agg = df.groupby("customer_ID")[cat_features].agg(['count', 'last', 'nunique'])
    df_cat_agg.columns = ['_'.join(x) + name  for x in df_cat_agg.columns]
    df_cat_agg.reset_index(inplace = True)
    
    # Transform float64 columns to float32
    cols = list(df_num_agg.dtypes[df_num_agg.dtypes == 'float64'].index)
    for col in tqdm(cols):
        df_num_agg[col] = df_num_agg[col].astype(np.float32)
    # Transform int64 columns to int32
    cols = list(df_cat_agg.dtypes[df_cat_agg.dtypes == 'int64'].index)
    for col in tqdm(cols):
        df_cat_agg[col] = df_cat_agg[col].astype(np.int32)
    return df_num_agg, df_cat_agg



def read_preprocess_data():
    train = pd.read_parquet(trainData_parquet)
    train_labels = pd.read_parquet(trainLabel_parquet)

    # Drop highly correlated features
    # S_7 and S_3(0.91), S_24 and S_22(0.96)
    # R_2 and R_4(0.78), R_8 and R_5(0.8), R_13 and R_6(0.7)
    highCorr_features = ['S_7', 'S_24', 'R_4', 'R_8', 'R_13']
    train = train.drop(columns = highCorr_features)
    low_importance_features = ['B_29', 'B_31', 'B_39', 'B_42', 'D_49', 'D_73', 'D_76', 'D_82', 'D_87','D_88','D_106',\
                            'D_108', 'D_110', 'D_111', 'D_132', 'D_134', 'D_135',\
                            'D_136', 'D_137', 'D_138', 'D_142', 'R_9', 'R_26']
    train = train.drop(columns = low_importance_features)
    features = train.drop(['customer_ID', 'S_2'], axis = 1).columns.to_list()
    cat_features = [
        "B_30",
        "B_38",
        "D_114",
        "D_116",
        "D_117",
        "D_120",
        "D_126",
        "D_63",
        "D_64",
        "D_66",
        "D_68",
    ]
    num_features = [col for col in features if col not in cat_features]
    
    '''
    # Convert S_2 to datetime dtype
    S_Date = 'S_2'
    train[S_Date] = pd.to_datetime(train[S_Date])
    last_date_df = train.groupby("customer_ID")[S_Date].agg(['last'])
    last_date_df = last_date_df.reset_index()
    last_date_dict = dict(last_date_df.values)
    # print(last_date_df.columns)
    # print(dict(last_date_df.values))
    # relativedelta(months=3)
    # print(last_date_dict[train["customer_ID"].iloc[0]])
    
    train_3m = train[train.apply(lambda x: x[S_Date] >= (last_date_dict[x["customer_ID"]] - relativedelta(months = 3)), axis = 1)]
    # print(train_3m.head(1))
    

    train_6m = train[train.apply(lambda x: x[S_Date] >= (last_date_dict[x["customer_ID"]] - relativedelta(months = 6)), axis = 1)]
    '''
    print('Starting training feature engineer...')

    train_num_agg, train_cat_agg = calc_data_stats(train, num_features, cat_features)
    '''
    train_3m_num_agg, train_3m_cat_agg = calc_data_stats(train_3m, num_features, cat_features, '3M')
    # print(train_3m_cat_agg.head(1))
    train_6m_num_agg, train_6m_cat_agg = calc_data_stats(train_6m, num_features, cat_features, '6M')
    '''
    # Get the difference
    train_diff = get_difference(train, num_features)
    train = train_num_agg.merge(train_cat_agg, how = 'inner', on = 'customer_ID')\
                        .merge(train_diff, how = 'inner', on = 'customer_ID')\
                        .merge(train_labels, how = 'inner', on = 'customer_ID')
                        # .merge(train_3m_num_agg, how = 'inner', on = 'customer_ID')\
                        # .merge(train_3m_cat_agg, how = 'inner', on = 'customer_ID')\
                        # .merge(train_6m_num_agg, how = 'inner', on = 'customer_ID')\
                        # .merge(train_6m_cat_agg, how = 'inner', on = 'customer_ID')
                        

    del train_num_agg, train_cat_agg, train_diff 
    '''train_3m_num_agg, train_3m_cat_agg, train_6m_num_agg, train_6m_cat_agg'''
    # train['noise'] = np.random.normal(0, 0.5, len(train))

    gc.collect()
    train.to_parquet('Sample_Data/train_fe_skew.parquet')
'''
def preprocess_test_date():
    test = pd.read_csv('amex-default-prediction/test_data.csv')
    print('Starting test feature engineer...')
    highCorr_features = ['S_7', 'S_24', 'R_4', 'R_8', 'R_13']
    test = test.drop(columns = highCorr_features)
    features = train.drop(['customer_ID', 'S_2'], axis = 1).columns.to_list()
    cat_features = [
        "B_30",
        "B_38",
        "D_114",
        "D_116",
        "D_117",
        "D_120",
        "D_126",
        "D_63",
        "D_64",
        "D_66",
        "D_68",
    ]
    num_features = [col for col in features if col not in cat_features]

    S_Date = 'S_2'
    train[S_Date] = pd.to_datetime(train[S_Date])
    last_date_df = test.groupby("customer_ID")[S_Date].agg(['last'])
    last_date_df = last_date_df.reset_index()
    last_date_dict = dict(last_date_df.values)

    test_3m = train[train.apply(lambda x: x[S_Date] >= (last_date_dict[x["customer_ID"]] - relativedelta(months = 3)), axis = 1)]
    test_3m.columns = [ x + '_3M' for x in test_3m.columns]

    test_6m = train[train.apply(lambda x: x[S_Date] >= (last_date_dict[x["customer_ID"]] - relativedelta(months = 6)), axis = 1)]
    test_6m.columns = [ x + '_6M' for x in test_6m.columns]

    test_num_agg, test_cat_agg = calc_data_stats(test, num_features, cat_features)


    test_3m_num_agg, test_3m_cat_agg = calc_data_stats(test_3m, num_features, cat_features, '3M')
    # print(train_3m_cat_agg.head(1))
    test_6m_num_agg, test_6m_cat_agg = calc_data_stats(test_6m, num_features, cat_features, '6M')

    test_diff = get_difference(test, num_features)
    test = test_num_agg.merge(test_cat_agg, how = 'inner', on = 'customer_ID')\
                        .merge(test_diff, how = 'inner', on = 'customer_ID')\
                        .merge(test_3m_num_agg, how = 'inner', on = 'customer_ID')\
                        .merge(test_3m_cat_agg, how = 'inner', on = 'customer_ID')\
                        .merge(test_6m_num_agg, how = 'inner', on = 'customer_ID')\
                        .merge(test_6m_cat_agg, how = 'inner', on = 'customer_ID')

    gc.collect()
    train['noise'] = np.random.normal(0, 0.5, len(train))

    del test_num_agg, test_cat_agg, test_diff, test_3m_num_agg, test_3m_cat_agg, test_6m_num_agg, test_6m_cat_agg
    test.to_parquet('Sample_Data/test_fe_3m_6m_noise.parquet')
'''

# preprocess_test_date()

read_preprocess_data()


# data_df = pd.read_parquet('Sample_Data/train_fe.parquet')
# print(data_df)

