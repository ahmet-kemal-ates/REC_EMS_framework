import json
import os
from .MG.MG import MG

class Community:

    def __init__(self, is_test):
        self.CPR = None,
        self.max_BTAU_m = None,
        self.TRAS_e = None,
        self.Pz = None,
        self.TP_CE = None,
        self.PR_3 = None,
        self.P_pur = None,
        self.VAT = None,
        self.u_pv = None,
        self.bill_fixed_costs = None,
        self.n_MGs = None,
        self.delta_t = None,
        self.nodes = None,
        self.is_test = is_test
        self.create()

    '''
    Creates the whole REC
    '''
    def create(self):
        file_path = None
        if self.is_test == 0:
            file_path = os.path.abspath('data/data.json')
        elif self.is_test == 1:
            file_path = os.path.abspath('./data/data.json')
        else:
            raise ValueError('*CIPAR* Wrong is_test param setting!')
        with open(file_path, 'r') as file:
            data = json.load(file)
        self.delta_t = data['simulation']['delta_t']
        self.CPR = data['economic_params']['CPR']
        self.max_BTAU_m = data['economic_params']['max_BTAU_m']
        self.TRAS_e = data['economic_params']['TRAS_e']
        self.Pz = data['economic_params']['Pz']
        self.TP_CE = data['economic_params']['TP_CE']
        self.PR_3 = data['economic_params']['PR_3']
        self.P_pur = data['economic_params']['P_pur']
        self.VAT = data['economic_params']['VAT']
        self.u_pv = data['economic_params']['u_pv']
        self.bill_fixed_costs = data['economic_params']['bill_fixed_costs']
        self.n_MGs = len(data['architecture'])
        mgs = []
        simulation_data = data['simulation']
        for i in range(self.n_MGs):
            mg_name = 'mg'+str(i)
            mg_data = data['architecture'][mg_name]
            mg = MG(data['economic_params'], simulation_data, mg_data)
            mgs.append(mg)
        self.nodes = mgs




