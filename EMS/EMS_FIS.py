from .EMS import EMS
import json
from skfuzzy import control as ctrl
import skfuzzy as fuzz
import numpy as np

class EMS_FIS(EMS):

    def __init__(self, community, config_path='data/data.json'):
        self.community = community
        self.config_path = config_path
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
        with open(self.config_path, "r", encoding="utf-8") as file:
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
            self.fis_data["rules"][rule_index][2] = round(float(np.clip(weight, 0.01, 1.0)), 2)
        # consequents
        for cons_index in range(n_rules):
            cons = individual[n_MF_i * 2 + n_MF_o * 2 + n_rules + cons_index]
            self.fis_data["rules"][cons_index][3] = int(np.clip(round(cons), 1, 5))
        self._sanitize_decoded_fis()

    def _sanitize_trap(self, vals):
        a, b, c, d = [float(v) for v in vals]
        a = np.clip(a, -0.1, 1.1)
        b = np.clip(b, a, 1.1)
        c = np.clip(c, b, 1.1)
        d = np.clip(d, c, 1.1)
        return [round(a, 2), round(b, 2), round(c, 2), round(d, 2)]

    def _sanitize_tri(self, vals):
        a, b, c = [float(v) for v in vals]
        a = np.clip(a, -0.1, 1.1)
        b = np.clip(b, a, 1.1)
        c = np.clip(c, b, 1.1)
        return [round(a, 2), round(b, 2), round(c, 2)]

    def _sanitize_decoded_fis(self):
        self.fis_data["abscissas_MF_1_i"] = self._sanitize_trap(self.fis_data["abscissas_MF_1_i"])
        self.fis_data["abscissas_MF_2_i"] = self._sanitize_tri(self.fis_data["abscissas_MF_2_i"])
        self.fis_data["abscissas_MF_3_i"] = self._sanitize_tri(self.fis_data["abscissas_MF_3_i"])
        self.fis_data["abscissas_MF_4_i"] = self._sanitize_tri(self.fis_data["abscissas_MF_4_i"])
        self.fis_data["abscissas_MF_5_i"] = self._sanitize_trap(self.fis_data["abscissas_MF_5_i"])
        self.fis_data["abscissas_MF_1_o"] = self._sanitize_trap(self.fis_data["abscissas_MF_1_o"])
        self.fis_data["abscissas_MF_2_o"] = self._sanitize_tri(self.fis_data["abscissas_MF_2_o"])
        self.fis_data["abscissas_MF_3_o"] = self._sanitize_tri(self.fis_data["abscissas_MF_3_o"])
        self.fis_data["abscissas_MF_4_o"] = self._sanitize_tri(self.fis_data["abscissas_MF_4_o"])
        self.fis_data["abscissas_MF_5_o"] = self._sanitize_trap(self.fis_data["abscissas_MF_5_o"])

    '''
    Returns the HEMS decisions.
    :param SoE_input_vector: Self-consumption SoE values
    :type SoE_input_vector: list
    :return alpha_vector: HEMS decisions
    :rtype alpha_vector: list
    '''
    def get_output(self, soe_input_vector):
        SoE = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'SoE')
        alpha = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'alpha')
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
        input_sets = ["very_low", "low", "medium", "high", "very_high"]
        output_sets = {1: "very_low", 2: "low", 3: "medium", 4: "high", 5: "very_high"}
        rules = []
        for idx, in_set in enumerate(input_sets):
            cons = int(np.clip(self.fis_data["rules"][idx][3], 1, 5))
            out_set = output_sets[cons]
            rule = ctrl.Rule(SoE[in_set], alpha[out_set])
            rule.weight = float(np.clip(self.fis_data["rules"][idx][2], 0.01, 1.0))
            rules.append(rule)
        infer_sys = ctrl.ControlSystem(rules)
        simulator = ctrl.ControlSystemSimulation(infer_sys)
        alpha_vector = [0] * self.community.n_MGs
        for i in range(0, self.community.n_MGs):
            simulator.input['SoE'] = float(np.clip(soe_input_vector[i], 0.0, 1.0))
            try:
                simulator.compute()
                alpha_vector[i] = round(simulator.output['alpha'], 2)
            except Exception:
                alpha_vector[i] = 0.5
        return alpha_vector



