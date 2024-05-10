import unittest
import os
import json
from EMS.Community.Community import Community
import logging


class UnitTestCommunity(unittest.TestCase):

    def test_comm_creat(self):
        community = Community(1)
        file_path = os.path.abspath('./data/data.json')
        with open(file_path, 'r') as file:
            data = json.load(file)
        saved_data = [
            data['simulation']['delta_t'],
            data['economic_params']['CPR'],
            data['economic_params']['max_BTAU_m'],
            data['economic_params']['TRAS_e'],
            data['economic_params']['Pz'],
            data['economic_params']['TP_CE'],
            data['economic_params']['PR_3'],
            data['economic_params']['P_pur'],
            data['economic_params']['VAT'],
            data['economic_params']['u_pv'],
            data['economic_params']['bill_fixed_costs'],
            len(data['architecture']),
            data['architecture']['mg0']['pv_plant']['pv_price'],
            data['architecture']['mg0']['ESS']['model'],
            data['architecture']['mg0']['ESS']['Q'],
            data['architecture']['mg0']['ESS']['P_S_max'],
            data['architecture']['mg0']['ESS']['a'],
            data['architecture']['mg0']['ESS']['b'],
            data['architecture']['mg0']['ESS']['B'],
            data['architecture']['mg0']['ESS']['eta'],
            data['architecture']['mg0']['ESS']['SoE_0'],
            data['architecture']['mg0']['ESS']['V_n'],
            data['architecture']['mg0']['ESS']['SoE_min'],
            data['architecture']['mg0']['ESS']['SoE_max'],
            data['architecture']['mg0']['ESS']['Q_n']
        ]
        community_data = [
            community.delta_t,
            community.CPR,
            community.max_BTAU_m,
            community.TRAS_e,
            community.Pz,
            community.TP_CE,
            community.PR_3,
            community.P_pur,
            community.VAT,
            community.u_pv,
            community.bill_fixed_costs,
            community.n_MGs,
            community.nodes[0].PV.pv_price,
            community.nodes[0].ESS.model,
            community.nodes[0].ESS.Q,
            community.nodes[0].ESS.p_S_max,
            community.nodes[0].ESS.a,
            community.nodes[0].ESS.b,
            community.nodes[0].ESS.B,
            community.nodes[0].ESS.eta,
            community.nodes[0].ESS.SoE_0,
            community.nodes[0].ESS.V_n,
            community.nodes[0].ESS.SoE_min,
            community.nodes[0].ESS.SoE_max,
            community.nodes[0].ESS.Q_n
        ]
        self.assertEqual(saved_data, community_data, 'Unit test failed!')

    def test_siml(self):
        logging.basicConfig(level=logging.DEBUG)
        community = Community(1)
        min_2_h = 0.0166
        delta_t = community.delta_t * min_2_h
        mg = community.nodes[0]
        alpha = 1
        p_max = [1, 3]
        caps = [2, 6]
        for pm in p_max:
            mg.ESS.p_S_max = pm
            for q in caps:
                mg.ESS.Q = q
                logging.debug(f'----- pm = {pm} q = {q} -----')
                Q_res = round(q * (mg.ESS.SoE_max - mg.ESS.SoE), 2)
                e_S_res = round(q * (mg.ESS.SoE - mg.ESS.SoE_min), 2)
                prod = [0, 3, 1]
                cons = [0, 1, 3]
                for p, c in zip(prod, cons):
                    dataset = [
                        [p],
                        [c]
                    ]
                    pgl = p-c
                    if pgl == 0:
                        logging.debug('No exchange  (exp)')
                    elif pgl > 0:
                        if pgl * delta_t <= Q_res and pgl <= pm:
                            logging.debug('Excess - under Qres - under Pmax  (exp)')
                        elif pgl * delta_t > Q_res and pgl <= pm:
                            logging.debug('Excess - over Qres - under Pmax  (exp)')
                        elif ((pgl * delta_t > Q_res and pgl > pm) or
                              (pgl * delta_t <= Q_res and pgl > pm)):
                            logging.debug('Excess - over Qres - over Pmax OR - under Qres - over Pmax  (exp)')
                        else:
                            raise ValueError('Case not covered!  (exp)')
                    elif pgl < 0:
                        if abs(pgl * delta_t) <= e_S_res and abs(pgl) <= pm:
                            logging.debug('Lack - under e_S_res - under Pmax  (exp)')
                        elif abs(pgl * delta_t) > e_S_res and abs(pgl) < pm:
                            logging.debug('Lack - over e_S_res - under Pmax  (exp)')
                        elif abs(pgl * delta_t) > e_S_res and abs(pgl) > pm:
                            logging.debug('Lack - over e_S_res - over Pmax  (exp)')
                        elif abs(pgl * delta_t) <= e_S_res and abs(pgl) > pm:
                            logging.debug('Lack - under e_S_res - over Pmax  (exp)')
                        else:
                            raise ValueError('Case not covered!  (exp)')
                    cost = mg.simulate(dataset, alpha)
                    if pgl == 0:
                        self.assertEqual(0, cost, 'Unit test failed!')
                    mg.ESS.SoE = mg.ESS.SoE_0
                    mg.SoE_values = []
                    mg.alpha_values = []
                    mg.cost_values = []
            logging.debug(f'------------------------------')
        logging.basicConfig(level=logging.WARNING)


if __name__ == '__main__':
    unittest.main()

