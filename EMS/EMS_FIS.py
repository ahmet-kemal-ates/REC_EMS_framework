from .EMS import EMS
import json
from skfuzzy import control as ctrl
import skfuzzy as fuzz
import numpy as np

class EMS_FIS(EMS):

    def __init__(self, community):
        self.community = community
        self.fis_data = None

    '''
    The hierarchical inference proces.
    :param community: The REC architecture.
    :type community: object
    :param encoded_model: The encoded model.
    :type encoded_model: list
    :param SoE_input_vector: Self-consumption SoE values
    :type SoE_input_vector: list
    :return alpha_vector: EMS decisions
    :rtype alpha_vector: list
    '''
    def infer(self, encoded_model, soe_input_vector):
        self.load_fis_data()
        self.decode(encoded_model)
        alpha_vector = self.get_output(soe_input_vector)
        return alpha_vector

    '''
    Loads FIS base data.
    '''
    def load_fis_data(self):
        self.fis_data = []
        with open("data/data.json") as file:
            self.data = json.load(file)
            self.fis_data = self.data["fuzzy_params"]
        return self.fis_data

    '''
    Decodes the GA individual.
    :param individual: The GA individual.
    :type individual: list
    '''
    def decode(self, individual):
        # input MFs
        n_MF_i = self.fis_data["n_MF_i"]
        for mf_input in range(n_MF_i):
            gene_1 = individual[mf_input * 2]
            gene_2 = individual[mf_input * 2 + 1]
            # trapezoidal MFs
            if mf_input == 0 or mf_input == 4:
                gamma = gene_1
                omega = gene_2
                if mf_input == 0:
                    abscissa_1 = self.fis_data["abscissas_MF_1_i"][0]
                    abscissa_2 = self.fis_data["abscissas_MF_1_i"][1]
                    b0 = self.fis_data["abscissas_MF_1_i"][3]
                    b = gamma * b0
                    a = omega * b
                    self.fis_data["abscissas_MF_1_i"][2] = round(a, 2)
                    self.fis_data["abscissas_MF_1_i"][3] = round(b, 2)
                if mf_input == 4:
                    b0 = self.fis_data["abscissas_MF_5_i"][0]
                    a0 = self.fis_data["abscissas_MF_5_i"][1]
                    abscissa_3 = self.fis_data["abscissas_MF_5_i"][2]
                    abscissa_4 = self.fis_data["abscissas_MF_5_i"][3]
                    b = gamma * (1 - b0)
                    a = b + omega * (1 - b)
                    self.fis_data["abscissas_MF_5_i"][0] = round(b, 2)
                    self.fis_data["abscissas_MF_5_i"][1] = round(a, 2)
            # triangular MFs
            tri_ref_len = 0.30
            if mf_input == 1 or mf_input == 2 or mf_input == 3:
                alfa = gene_1
                beta = gene_2
                MF_index = str(mf_input + 1)
                if alfa >= 1:
                    a0 = self.fis_data["abscissas_MF_" + MF_index + "_i"][0]
                    c0 = self.fis_data["abscissas_MF_" + MF_index + "_i"][1]
                    b0 = self.fis_data["abscissas_MF_" + MF_index + "_i"][2]
                    a = a0 - (tri_ref_len * alfa / 2 - tri_ref_len / 2)
                    b = b0 + (tri_ref_len * alfa / 2 - tri_ref_len / 2)
                    c = a + beta * (b - a) / 2
                    self.fis_data["abscissas_MF_" + MF_index + "_i"][0] = round(a, 2)
                    self.fis_data["abscissas_MF_" + MF_index + "_i"][1] = round(c, 2)
                    self.fis_data["abscissas_MF_" + MF_index + "_i"][2] = round(b, 2)
                if alfa >= 0.01 and alfa < 1:
                    a0 = self.fis_data["abscissas_MF_" + MF_index + "_i"][0]
                    c0 = self.fis_data["abscissas_MF_" + MF_index + "_i"][1]
                    b0 = self.fis_data["abscissas_MF_" + MF_index + "_i"][2]
                    a = a0 + (-tri_ref_len * alfa / 2 + tri_ref_len / 2)
                    b = b0 - (-tri_ref_len * alfa / 2 + tri_ref_len / 2)
                    c = a + beta * (b - a) / 2
                    self.fis_data["abscissas_MF_" + MF_index + "_i"][0] = round(a, 2)
                    self.fis_data["abscissas_MF_" + MF_index + "_i"][1] = round(c, 2)
                    self.fis_data["abscissas_MF_" + MF_index + "_i"][2] = round(b, 2)
        # output MFs
        n_MF_o = self.fis_data["n_MF_o"]
        for mf_output in range(0, n_MF_o):
            gene_1 = individual[n_MF_i * 2 + mf_output * 2]
            gene_2 = individual[n_MF_i * 2 + mf_output * 2 + 1]
            # trapezoidal MFs
            if mf_output == 0 or mf_output == 4:
                gamma = gene_1
                omega = gene_2
                if mf_output == 0:
                    abscissa_1 = self.fis_data["abscissas_MF_1_o"][0]
                    abscissa_2 = self.fis_data["abscissas_MF_1_o"][1]
                    b0 = self.fis_data["abscissas_MF_1_o"][3]
                    b = gamma * b0
                    a = omega * b
                    self.fis_data["abscissas_MF_1_o"][2] = round(a, 2)
                    self.fis_data["abscissas_MF_1_o"][3] = round(b, 2)
                if mf_output == 4:
                    b0 = self.fis_data["abscissas_MF_5_o"][0]
                    a0 = self.fis_data["abscissas_MF_5_o"][1]
                    abscissa_3 = self.fis_data["abscissas_MF_5_o"][2]
                    abscissa_4 = self.fis_data["abscissas_MF_5_o"][3]
                    b = gamma * (1 - b0)
                    a = b + omega * (1 - b)
                    self.fis_data["abscissas_MF_5_o"][0] = round(b, 2)
                    self.fis_data["abscissas_MF_5_o"][1] = round(a, 2)
            # triangular MFs
            tri_ref_len = 0.30
            if mf_output == 1 or mf_output == 2 or mf_output == 3:
                alfa = gene_1
                beta = gene_2
                MF_index = str(mf_output + 1)
                if alfa >= 1:
                    a0 = self.fis_data["abscissas_MF_" + MF_index + "_o"][0]
                    c0 = self.fis_data["abscissas_MF_" + MF_index + "_o"][1]
                    b0 = self.fis_data["abscissas_MF_" + MF_index + "_o"][2]
                    a = a0 - (tri_ref_len * alfa / 2 - tri_ref_len / 2)
                    b = b0 + (tri_ref_len * alfa / 2 - tri_ref_len / 2)
                    c = a + beta * (b - a) / 2
                    self.fis_data["abscissas_MF_" + MF_index + "_o"][0] = round(a, 2)
                    self.fis_data["abscissas_MF_" + MF_index + "_o"][1] = round(c, 2)
                    self.fis_data["abscissas_MF_" + MF_index + "_o"][2] = round(b, 2)
                if alfa >= 0.01 and alfa < 1:
                    a0 = self.fis_data["abscissas_MF_" + MF_index + "_o"][0]
                    c0 = self.fis_data["abscissas_MF_" + MF_index + "_o"][1]
                    b0 = self.fis_data["abscissas_MF_" + MF_index + "_o"][2]
                    a = a0 + (-tri_ref_len * alfa / 2 + tri_ref_len / 2)
                    b = b0 - (-tri_ref_len * alfa / 2 + tri_ref_len / 2)
                    c = a + beta * (b - a) / 2
                    self.fis_data["abscissas_MF_" + MF_index + "_o"][0] = round(a, 2)
                    self.fis_data["abscissas_MF_" + MF_index + "_o"][1] = round(c, 2)
                    self.fis_data["abscissas_MF_" + MF_index + "_o"][2] = round(b, 2)
        # weights
        n_rules = self.fis_data["n_rules"]
        for rule_index in range(n_rules):
            weight = individual[n_MF_i * 2 + n_MF_o * 2 + rule_index]
            self.fis_data["rules"][rule_index][2] = round(weight, 2)
        # consequents
        for cons_index in range(n_rules):
            cons = individual[n_MF_i * 2 + n_MF_o * 2 + n_rules + cons_index]
            self.fis_data["rules"][cons_index][3] = round(cons)

    '''
    Returns the HEMS decisions.
    :param SoE_input_vector: Self-consumption SoE values
    :type SoE_input_vector: list
    :return alpha_vector: HEMS decisions
    :rtype alpha_vector: list
    '''
    def get_output(self, soe_input_vector):
        SoE = ctrl.Antecedent(np.arange(0, 1, 0.01), 'SoE')
        alpha = ctrl.Consequent(np.arange(0, 1, 0.01), 'alpha')
        SoE["very_low"] = fuzz.trapmf(SoE.universe, self.fis_data["abscissas_MF_1_i"])
        SoE["low"] = fuzz.trimf(SoE.universe, self.fis_data["abscissas_MF_2_i"])
        SoE["medium"] = fuzz.trimf(SoE.universe, self.fis_data["abscissas_MF_3_i"])
        SoE["high"] = fuzz.trimf(SoE.universe, self.fis_data["abscissas_MF_4_i"])
        SoE["very_high"] = fuzz.trapmf(SoE.universe, self.fis_data["abscissas_MF_5_i"])
        alpha["very_low"] = fuzz.trapmf(alpha.universe, self.fis_data["abscissas_MF_1_o"])
        alpha["low"] = fuzz.trimf(alpha.universe, self.fis_data["abscissas_MF_2_o"])
        alpha["medium"] = fuzz.trimf(alpha.universe, self.fis_data["abscissas_MF_3_o"])
        alpha["high"] = fuzz.trimf(alpha.universe, self.fis_data["abscissas_MF_4_o"])
        alpha["very_high"] = fuzz.trapmf(alpha.universe, self.fis_data["abscissas_MF_5_o"])
        rule_index = 0
        fuzzy_set_output = "none"
        if self.fis_data["rules"][rule_index][3] == 1:
            fuzzy_set_output = "very_low"
        if self.fis_data["rules"][rule_index][3] == 2:
            fuzzy_set_output = "low"
        if self.fis_data["rules"][rule_index][3] == 3:
            fuzzy_set_output = "medium"
        if self.fis_data["rules"][rule_index][3] == 4:
            fuzzy_set_output = "high"
        if self.fis_data["rules"][rule_index][3] == 5:
            fuzzy_set_output = "very_high"
        rule1 = ctrl.Rule(SoE['very_low'], alpha[fuzzy_set_output])
        rule_index = 1
        fuzzy_set_output = "none"
        if self.fis_data["rules"][rule_index][3] == 1:
            fuzzy_set_output = "very_low"
        if self.fis_data["rules"][rule_index][3] == 2:
            fuzzy_set_output = "low"
        if self.fis_data["rules"][rule_index][3] == 3:
            fuzzy_set_output = "medium"
        if self.fis_data["rules"][rule_index][3] == 4:
            fuzzy_set_output = "high"
        if self.fis_data["rules"][rule_index][3] == 5:
            fuzzy_set_output = "very_high"
        rule2 = ctrl.Rule(SoE['low'], alpha[fuzzy_set_output])
        rule_index = 2
        fuzzy_set_output = "none"
        if self.fis_data["rules"][rule_index][3] == 1:
            fuzzy_set_output = "very_low"
        if self.fis_data["rules"][rule_index][3] == 2:
            fuzzy_set_output = "low"
        if self.fis_data["rules"][rule_index][3] == 3:
            fuzzy_set_output = "medium"
        if self.fis_data["rules"][rule_index][3] == 4:
            fuzzy_set_output = "high"
        if self.fis_data["rules"][rule_index][3] == 5:
            fuzzy_set_output = "very_high"
        rule3 = ctrl.Rule(SoE['medium'], alpha[fuzzy_set_output])
        rule_index = 3
        fuzzy_set_output = "none"
        if self.fis_data["rules"][rule_index][3] == 1:
            fuzzy_set_output = "very_low"
        if self.fis_data["rules"][rule_index][3] == 2:
            fuzzy_set_output = "low"
        if self.fis_data["rules"][rule_index][3] == 3:
            fuzzy_set_output = "medium"
        if self.fis_data["rules"][rule_index][3] == 4:
            fuzzy_set_output = "high"
        if self.fis_data["rules"][rule_index][3] == 5:
            fuzzy_set_output = "very_high"
        rule4 = ctrl.Rule(SoE['high'], alpha[fuzzy_set_output])
        rule_index = 4
        fuzzy_set_output = "none"
        if self.fis_data["rules"][rule_index][3] == 1:
            fuzzy_set_output = "very_low"
        if self.fis_data["rules"][rule_index][3] == 2:
            fuzzy_set_output = "low"
        if self.fis_data["rules"][rule_index][3] == 3:
            fuzzy_set_output = "medium"
        if self.fis_data["rules"][rule_index][3] == 4:
            fuzzy_set_output = "high"
        if self.fis_data["rules"][rule_index][3] == 5:
            fuzzy_set_output = "very_high"
        rule5 = ctrl.Rule(SoE['very_high'], alpha[fuzzy_set_output])
        rule1.weight = self.fis_data["rules"][0][2]
        rule2.weight = self.fis_data["rules"][1][2]
        rule3.weight = self.fis_data["rules"][2][2]
        rule4.weight = self.fis_data["rules"][3][2]
        rule5.weight = self.fis_data["rules"][4][2]
        infer_sys = ctrl.ControlSystem([rule1, 
                                        rule2, 
                                        rule3, 
                                        rule4, 
                                        rule5])
        simulator = ctrl.ControlSystemSimulation(infer_sys)
        alpha_vector = [0] * self.community.n_MGs
        for i in range(0, self.community.n_MGs):
            simulator.input['SoE'] = soe_input_vector[i]
            simulator.output['alpha'] = 0.5
            try:
                simulator.compute()
                alpha_vector[i] = round(simulator.output['alpha'], 2)
            except:
                print(f'[*CIPAR*] No firing rule!')
                alpha_vector[i] = 0.5
        return alpha_vector



