import json
import os
import matplotlib.pyplot as plt
import numpy as np


class Utility:

    def __init__(self, simulation_type, approach_type, result_folder, dynamic_folder):
        self.static_path = result_folder
        self.simulation = simulation_type
        self.approach = approach_type
        self.dir_path = dynamic_folder # Dynamic path for saving result of each test

    """
    Returns results per day, month and more.
    :param simulation: The simulation setting (online or offline).
    :type simulation: string
    :param dataset: The dataset.
    :param dataset: list
    :param min_cost: The REC min cost.
    :param min_cost: float
    :param community: The REC architecture.
    :type community: object
    :param best_ind: The best individual.
    :param best_ind: list
    """

    def get_results(self, simulation, dataset, min_cost, community, best_ind):
        days_per_month = 31
        min_to_h = 1 / 60
        tsls_per_h = int((1 / (community.delta_t * min_to_h)))
        tsls_per_day = tsls_per_h * 24
        days = 0
        if simulation == 'offline':
            days = int(len(dataset[0]) / tsls_per_day)
        elif simulation == 'online':
            days = 1

        # create the initial data structure
        results = {
            "community": {},
            "best_ind": best_ind
        }
        new_couples = []
        for i in range(community.n_MGs):
            key = f'mg_{i}'
            value = {}
            new_couples.append((key, value))
        for key, value in new_couples:
            results[key] = value
        # get results at community level
        min_cost_c = min_cost  # min total cost
        min_d_cost_c = np.round(min_cost_c / days, 3)  # min daily cost
        min_mo_cost_c = np.round(min_d_cost_c * days_per_month, 3)  # min monthly cost
        # calculate costs at mg level and also no pv costs at community level
        min_costs_mg = []  # min total costs per MG
        min_d_costs_mg = []  # min daily costs per MG
        min_mo_costs_mg = []  # min monthly costs per MG
        no_pv_costs_mg = []  # no PV total costs per MG
        no_pv_d_costs_mg = []  # no PV daily costs per MG
        no_pv_mo_costs_mg = []  # no PV monthly costs per MG
        for mg in range(community.n_MGs):
            node = community.nodes[mg]
            min_cost = sum(node.cost_values)
            min_costs_mg.append(min_cost)
            min_d_cost = np.round(min_cost / days, 3)
            min_d_costs_mg.append(min_d_cost)
            min_mo_cost = min_d_cost * days_per_month
            min_mo_costs_mg.append(min_mo_cost)
            no_pv_cost = sum(node.no_pv_costs)
            no_pv_costs_mg.append(no_pv_cost)
            no_pv_d_cost = np.round(no_pv_cost / days, 5)
            no_pv_d_costs_mg.append(no_pv_d_cost)
            no_pv_mo_cost = no_pv_d_cost * days_per_month
            no_pv_mo_costs_mg.append(no_pv_mo_cost)
            results[f'mg_{mg}']['min_cost'] = min_cost
            results[f'mg_{mg}']['min_d_cost'] = min_d_cost
            results[f'mg_{mg}']['min_mo_cost'] = min_mo_cost
            results[f'mg_{mg}']['no_pv_cost'] = no_pv_cost
            results[f'mg_{mg}']['no_pv_d_cost'] = no_pv_d_cost
            results[f'mg_{mg}']['no_pv_mo_cost'] = no_pv_mo_cost
        no_pv_cost_c = sum(no_pv_costs_mg)
        no_pv_d_cost_c = np.round(no_pv_cost_c / days, 3)
        no_pv_mo_cost_c = no_pv_d_cost_c * days_per_month
        results['community']['min_cost'] = min_cost_c
        results['community']['min_daily_cost'] = min_d_cost_c
        results['community']['min_monthly_cost'] = min_mo_cost_c
        results['community']['no_pv_cost'] = no_pv_cost_c
        results['community']['no_pv_daily_cost'] = no_pv_d_cost_c
        results['community']['no_pv_monthly_cost'] = no_pv_mo_cost_c
        m_min_cost_mg = np.mean(min_costs_mg)
        m_min_d_cost_mg = np.mean(min_d_costs_mg)
        m_min_mo_cost_mg = np.mean(min_mo_costs_mg)
        m_no_pv_cost_mg = np.mean(no_pv_costs_mg)
        m_no_pv_d_cost_mg = np.mean(no_pv_d_costs_mg)
        m_no_pv_mo_cost_mg = np.mean(no_pv_mo_costs_mg)
        results['community']['mean_cost_per_mg'] = m_min_cost_mg
        results['community']['mean_daily_cost_per_mg'] = m_min_d_cost_mg
        results['community']['mean_monthly_cost_per_mg'] = m_min_mo_cost_mg
        results['community']['mean_no_pv_cost_per_mg'] = m_no_pv_cost_mg
        results['community']['mean_no_pv_daily_cost_per_mg'] = m_no_pv_d_cost_mg
        results['community']['mean_no_pv_monthly_cost_per_mg'] = m_no_pv_mo_cost_mg
        for i in range(community.n_MGs):
            results[f'mg_{i}']["SoE"] = community.nodes[i].SoE_values
            results[f'mg_{i}']["p_GL"] = community.nodes[i].power_flows["p_GL"]
            results[f'mg_{i}']["p_GL_N"] = community.nodes[i].power_flows["p_GL_N"]
            results[f'mg_{i}']["p_GL_S"] = community.nodes[i].power_flows["p_GL_S"]
            results[f'mg_{i}']["alphas"] = community.nodes[i].alpha_values
            results[f'mg_{i}']["costs"] = community.nodes[i].cost_values
            results[f'mg_{i}']["revenues"] = community.nodes[i].revenues
            results[f'mg_{i}']["inv_costs"] = community.nodes[i].inv_costs
            results[f'mg_{i}']["C_b_ks"] = community.nodes[i].C_b_ks
            results[f'mg_{i}']["purch_costs"] = community.nodes[i].purch_costs
            results[f'mg_{i}']["oper_costs"] = community.nodes[i].oper_costs
            results[f'mg_{i}']["no_pv_costs"] = community.nodes[i].no_pv_costs
        return results

    """
    Returns results over more executions.
    :param simulation: The simulation setting (online or offline).
    :type simulation: string
    :param approach: The approach (hierarchical or self-consumption).
    :param approach: string
    :param phase: The training or test phases.
    :type phase: string
    :param results_exs: Results or all excutions.
    :type results_exs: list
    """

    def save_results_over_exs(self, simulation, approach, phase, results_exs):
        path = f'{self.static_path}/{self.simulation}/{self.approach}/{self.dir_path}/{phase}/results_exs'
        if not os.path.exists(path):
            os.makedirs(path)
        path = f'{self.static_path}/{self.simulation}/{self.approach}/{self.dir_path}/{phase}/results_exs/results.json'
        with open(path, "w") as json_file:
            json.dump(results_exs, json_file, indent=2)

    """
    Saves the results.
    :param simulation: The simulation setting (online or offline).
    :type simulation: string
    :param approach: The approach (hierarchical or self-consumption).
    :param approach: string
    :param phase: The training or test phases.
    :type phase: string
    :param e: Current execution number.
    :type e: int
    :param results: Results.
    :type results: list
    """

    def save_results(self, simulation, approach, phase, e, results):
        print(self.dir_path)
        path = f'{self.static_path}/{self.simulation}/{self.approach}/{self.dir_path}/{phase}/results_exec_{e}'
        print(path)
        if not os.path.exists(path):
            os.makedirs(path)
            print(f'Created directory: {path}')
        path = f'{self.static_path}/{self.simulation}/{self.approach}/{self.dir_path}/{phase}/results_exec_{e}/results.json'
        with open(path, "w") as json_file:
            json.dump(results, json_file, indent=2)

    """
    Saves the FIS and plots Term Sets.
    :param simulation: The simulation setting (online or offline).
    :type simulation: string
    :param approach: The approach (hierarchical or self-consumption).
    :param approach: string
    :param ind: The GA individual to be decoded.
    :type ems: The EMS object
    :param ems: object
    """

    def save_and_plot_FIS(self, simulation, approach, ind, ems):
        ems.decode(ind)
        path = f'{self.static_path}/{self.simulation}/{self.approach}/{self.dir_path}/fis'
        if not os.path.exists(path):
            os.makedirs(path)
        path = f'{self.static_path}/{self.simulation}/{self.approach}/{self.dir_path}/fis/fis.json'
        with open(path, "w") as json_file:
            json.dump(ems.fis_data, json_file, indent=2)
        abs_MF_inp = [
            ems.fis_data["abscissas_MF_1_i"][0],
            ems.fis_data["abscissas_MF_1_i"][1],
            ems.fis_data["abscissas_MF_1_i"][2],
            ems.fis_data["abscissas_MF_1_i"][3],
            ems.fis_data["abscissas_MF_2_i"][0],
            ems.fis_data["abscissas_MF_2_i"][1],
            ems.fis_data["abscissas_MF_2_i"][2],
            ems.fis_data["abscissas_MF_3_i"][0],
            ems.fis_data["abscissas_MF_3_i"][1],
            ems.fis_data["abscissas_MF_3_i"][2],
            ems.fis_data["abscissas_MF_4_i"][0],
            ems.fis_data["abscissas_MF_4_i"][1],
            ems.fis_data["abscissas_MF_4_i"][2],
            ems.fis_data["abscissas_MF_5_i"][0],
            ems.fis_data["abscissas_MF_5_i"][1],
            ems.fis_data["abscissas_MF_5_i"][2],
            ems.fis_data["abscissas_MF_5_i"][3]
        ]
        abs_MF_out = [
            ems.fis_data["abscissas_MF_1_o"][0],
            ems.fis_data["abscissas_MF_1_o"][1],
            ems.fis_data["abscissas_MF_1_o"][2],
            ems.fis_data["abscissas_MF_1_o"][3],
            ems.fis_data["abscissas_MF_2_o"][0],
            ems.fis_data["abscissas_MF_2_o"][1],
            ems.fis_data["abscissas_MF_2_o"][2],
            ems.fis_data["abscissas_MF_3_o"][0],
            ems.fis_data["abscissas_MF_3_o"][1],
            ems.fis_data["abscissas_MF_3_o"][2],
            ems.fis_data["abscissas_MF_4_o"][0],
            ems.fis_data["abscissas_MF_4_o"][1],
            ems.fis_data["abscissas_MF_4_o"][2],
            ems.fis_data["abscissas_MF_5_o"][0],
            ems.fis_data["abscissas_MF_5_o"][1],
            ems.fis_data["abscissas_MF_5_o"][2],
            ems.fis_data["abscissas_MF_5_o"][3]
        ]
        # input term set
        # trapezoidal MFs
        label = "Very low"
        color = "red"
        points = [abs_MF_inp[0], abs_MF_inp[1], abs_MF_inp[2], abs_MF_inp[3]]
        self.plot_mf(points, label, color)
        label = "Low"
        color = "orange"
        points = [abs_MF_inp[4], abs_MF_inp[5], abs_MF_inp[6]]
        self.plot_mf(points, label, color)
        label = "Medium"
        color = "cyan"
        points = [abs_MF_inp[7], abs_MF_inp[8], abs_MF_inp[9]]
        self.plot_mf(points, label, color)
        label = "High"
        color = "blue"
        points = [abs_MF_inp[10], abs_MF_inp[11], abs_MF_inp[12]]
        self.plot_mf(points, label, color)
        label = "Very high"
        color = "purple"
        points = [abs_MF_inp[13], abs_MF_inp[14], abs_MF_inp[15], abs_MF_inp[16]]
        self.plot_mf(points, label, color)
        plt.title('Input Term Set')
        plt.xlabel('x')
        plt.ylabel('m(x)')
        plt.legend()
        plt.draw()
        file_name = 'input_term_set.png'
        path = f'{self.static_path}/{self.simulation}/{self.approach}/{self.dir_path}/fis/figures'
        if not os.path.exists(path):
            os.makedirs(path)
        plt.savefig(os.path.join(path, file_name), format='png')
        plt.close()
        # output term set
        label = "Very low"
        color = "red"
        points = [abs_MF_out[0], abs_MF_out[1], abs_MF_out[2], abs_MF_out[3]]
        self.plot_mf(points, label, color)
        label = "Low"
        color = "orange"
        points = [abs_MF_out[4], abs_MF_out[5], abs_MF_out[6]]
        self.plot_mf(points, label, color)
        label = "Medium"
        color = "cyan"
        points = [abs_MF_out[7], abs_MF_out[8], abs_MF_out[9]]
        self.plot_mf(points, label, color)
        label = "High"
        color = "blue"
        points = [abs_MF_out[10], abs_MF_out[11], abs_MF_out[12]]
        self.plot_mf(points, label, color)
        label = "Very high"
        color = "purple"
        points = [abs_MF_out[13], abs_MF_out[14], abs_MF_out[15], abs_MF_out[16]]
        self.plot_mf(points, label, color)
        plt.title('Output Term Set')
        plt.xlabel('x')
        plt.ylabel('m(x)')
        plt.legend()
        plt.draw()
        file_name = 'output_term_set.png'
        path = f'{self.static_path}/{self.simulation}/{self.approach}/{self.dir_path}/fis/figures'
        if not os.path.exists(path):
            os.makedirs(path)
        plt.savefig(os.path.join(path, file_name), format='png')
        plt.close()

    """
    Plots the Membership Functions.
    :param community: The REC architecture.
    :type community: object
    :param simulation: The simulation setting (online or offline).
    :type simulation: string
    :param approach: The approach (hierarchical or self-consumption).
    :type approach: string
    :param phase: The training or test phases.
    :type phase: string
    :return: -
    :rtype: -
    """

    def plot_mgs_data(self, community, simulation, approach, phase):
        for i in range(community.n_MGs):
            self.plot_prototype(community.nodes[i].SoE_values,
                                f'SoE MG {i}', 'SoE [-]', f'soe_mg_{i}', simulation, approach, phase, i)
            self.plot_prototype(community.nodes[i].alpha_values,
                                f'Optimal decisons MG {i}', 'alpha [-]', f'opt_decs_mg_{i}', simulation, approach,
                                phase, i)
            self.plot_prototype(community.nodes[i].cost_values,
                                f'Costs MG {i}', 'Costs [€]', f'costs_mg_{i}', simulation, approach, phase, i)
            self.plot_prototype(community.nodes[i].revenues,
                                f'Revenues MG {i}', 'Rev. [€]', f'revs_mg_{i}', simulation, approach, phase, i)
            self.plot_prototype(community.nodes[i].inv_costs,
                                f'PV operatinal costs MG {i}', 'PV cost [€]', f'pv_costs_mg_{i}', simulation, approach,
                                phase, i)
            self.plot_prototype(community.nodes[i].C_b_ks,
                                f'ESS operational costs MG {i}', 'ESS cost [€]', f'ess_costs_mg_{i}', simulation,
                                approach, phase, i)
            self.plot_prototype(community.nodes[i].purch_costs,
                                f'Energy purchasing costs MG {i}', 'Purch. cost [€]', f'purch_costs_mg_{i}', simulation,
                                approach, phase, i)
            self.plot_prototype(community.nodes[i].oper_costs,
                                f'Overall operational costs MG {i}', 'Oper. cost [€]', f'oper_osts_mg_{i}', simulation,
                                approach, phase, i)
            self.plot_prototype(community.nodes[i].no_pv_costs,
                                f'No REC costs MG {i}', 'No REC cost [€]', f'no_rec_costs_mg_{i}', simulation, approach,
                                phase, i)

    """
    Plots a single Membership Function.
    :param data: Data to plot.
    :type data: list
    :param title: The plot title.
    :type title: string
    :param y_label: The y label.
    :type y_label: string
    :param file_name: The name of the file where to save the plot
    :param file_name: string
    :param simulation: The simulation setting (online or offline).
    :type simulation: string
    :param approach: The approach (hierarchical or self-consumption).
    :type approach: string
    :param phase: The training or test phases.
    :type phase: string
    :param i: The Microgrid id
    :type i: int
    """

    def plot_prototype(self, data, title, y_label, file_name, simulation, approach, phase, i):
        plt.plot(data, color='blue')
        plt.title(f'{title}')
        plt.xlabel('timeslot')
        plt.ylabel(f'{y_label}')
        plt.legend()
        plt.draw()
        file_name = f'{file_name}.png'
        path = f'{self.static_path}/{self.simulation}/{self.approach}/{self.dir_path}/{phase}/figures/MG_{i}'
        if not os.path.exists(path):
            os.makedirs(path)
        plt.savefig(os.path.join(path, file_name), format='png')
        plt.close()

    """
    Plots a single Membership Function point by point.
    :param points: The points to plot
    :type points: list
    :param label: The Membership Function label
    :type label: string
    :param color: The plot color
    :type color: string
    """

    def plot_mf(self, points, label, color):
        y = []
        if len(points) == 3:
            y = [0, 1, 0]
        elif len(points) == 4:
            y = [0, 1, 1, 0]
        plt.plot(points, y, label=f'{label}', color=f'{color}')
