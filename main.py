# src/data_preprocessing.py
import pandas as pd
import numpy as np

df = pd.read_csv('data/raw/cash_flow.csv')

def load_and_clean_data(file_path):

    df = pd.read_csv(file_path)

    # Handle missing values
    df = df.fillna(0)

    # Sort by ticker and date
    df = df.sort_values(['ticker', 'Date'])

    return df

load_and_clean_data('data/raw/cash_flow.csv')

df = df.astype({
    'net cash flow-net cash flow'                    : 'float32',
    'net cash flow growth'                           : 'float32',
    'operating cash flow-net operating cash flow'    : 'float32',
    'operating cash flow-cash flow ratio'            : 'float32',
    'investment cash flow-net investment cash flow'  : 'float32',
    'investment cash flow-cash flow ratio'           : 'float32',
    'Cash flow from financing-net cash flow'         : 'float32',
    'Cash flow from financing-cash flow ratio'       : 'float32'
})

