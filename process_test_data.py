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
from dateutil.relativedelta import relativedelta


test_parquet = ''
output_dir = ''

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


def calc_data_stats(df, num_features, cat_features, name = ''):
    df_num_agg = df.groupby("customer_ID")[num_features].agg(['mean', 'std', 'min', 'max', 'last'])
    df_num_agg.columns = ['_'.join(x) + '_' + name for x in df_num_agg.columns]
    df_num_agg.reset_index(inplace = True)
    df_cat_agg = df.groupby("customer_ID")[cat_features].agg(['count', 'last', 'nunique'])
    df_cat_agg.columns = ['_'.join(x) + '_' + name  for x in df_cat_agg.columns]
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


def preprocess_test_date():
    test = pd.read_parquet(test_parquet)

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
    test_6m = train[train.apply(lambda x: x[S_Date] >= (last_date_dict[x["customer_ID"]] - relativedelta(months = 6)), axis = 1)]

    test_num_agg, test_cat_agg = calc_data_stats(test, num_features, cat_features, 'all')
    test_3m_num_agg, test_3m_cat_agg = calc_data_stats(test_3m, num_features, cat_features, '3M')
    test_6m_num_agg, test_6m_cat_agg = calc_data_stats(test_6m, num_features, cat_features, '6M')

    test_diff = get_difference(test, num_features)
    test = test_num_agg.merge(test_cat_agg, how = 'inner', on = 'customer_ID')\
                        .merge(test_diff, how = 'inner', on = 'customer_ID')\
                        .merge(test_3m_num_agg, how = 'inner', on = 'customer_ID')\
                        .merge(test_3m_cat_agg, how = 'inner', on = 'customer_ID')\
                        .merge(test_6m_num_agg, how = 'inner', on = 'customer_ID')\
                        .merge(test_6m_cat_agg, how = 'inner', on = 'customer_ID')

    gc.collect()
    del test_num_agg, test_cat_agg, test_diff, test_3m_num_agg, test_3m_cat_agg, test_6m_num_agg, test_6m_cat_agg
    test.to_parquet(output_dir + '/test_fe_3m_6m.parquet')


preprocess_test_date()


