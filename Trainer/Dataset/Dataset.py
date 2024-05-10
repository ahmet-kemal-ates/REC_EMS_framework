import pandas as pd
import json

class Dataset:

    def __init__(self):
        self.dataset = None
        self.training_set = None
        self.test_set = None
        self.load_dataset()

    """
    Returns training and test sets starting from raw data
    :param start_tr: The training set starting point
    :type start_tr: int
    :param end_tr: The training set ending point
    :type end_tr: int
    :param start_ts: The test set starting point
    :type start_ts: int
    :param end_ts: The test set ending point
    :type end_ts: int
    :return training_set, test_set
    :rtype list, list
    """
    def get_training_test_sets(self, start_tr, end_tr, start_ts, end_ts):
        self.training_set = []
        for i in range(len(self.dataset)):
            t_series = self.dataset[i]
            self.training_set.append(t_series[start_tr : end_tr])
        self.test_set = []
        for i in range(len(self.dataset)):
            t_series = self.dataset[i]
            self.test_set.append(t_series[start_ts : end_ts])
        return self.training_set, self.test_set

    '''
    Loads raw data.
    '''
    def load_dataset(self):
        df = pd.read_csv("data/raw_data.csv",  sep=';', header=None)
        n_mg = df.shape[1]
        self.dataset = []
        for i in range(int(n_mg/2)):
            self.dataset.append(df.iloc[:, i].tolist())
        for i in range(int(n_mg/2), n_mg):
            self.dataset.append(df.iloc[:, i].tolist())