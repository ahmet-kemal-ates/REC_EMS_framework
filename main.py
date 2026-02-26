import json
from Benchmark.ScipySolver import ScipySolver
from EMS.Community.Community import Community
from Trainer.Dataset.Dataset import Dataset
from EMS.Problem.Problem import Problem
from Utility.Utility import Utility
import numpy as np
import statistics
import argparse

# ======================================================================================
parser = argparse.ArgumentParser(description='REC_EMS')
parser.add_argument('--num_MGs', type=int, default=1, help='Number of Microgrids')
parser.add_argument('--save_dir', type=str, default='results_', help='Directory to save results')
parser.add_argument('--dynamic_dir', type=str, default='Dynamic_results', help='Directory to save dynamic results')
parser.add_argument('--approach', type=str, default='hier', help="hier or self")
parser.add_argument('--simulation', type=str, default='online', help="offline or online")
parser.add_argument('--execution', type=int, default=1, help="# execution")
parser.add_argument('--parallelization', type=str, default='yes', help="yes or no")
parser.add_argument('--data_file', type=str, default='data/data.json', help="insert the configuration file")
parser.add_argument('--offline_train_days', type=int, default=None, help="Limit offline hierarchical training window in days")
args = parser.parse_args()
# ======================================================================================


# load settings and creates needed objects
# with open("data/data.json") as file:
#     global_data = json.load(file)

with open(args.data_file, "r", encoding="utf-8") as file:
    global_data = json.load(file)


ems_choice = global_data["global"]["EMS"]
trainer_choice = global_data["global"]["Trainer"]
# approach = global_data["global"]["Approach"]
# par = global_data["global"]["Parallelization"]
# simulation = global_data["global"]["Simulation"]
tr_window = global_data["global"]["Online window"]
# executions = global_data["global"]["Executions"]
seed = global_data["global"]["Seed"]

approach = args.approach
par = args.parallelization
simulation = args.simulation
executions = args.execution
if seed != "none":
    np.random.seed(seed)
if par == "yes":
    par = True
else:
    par = False
print(type(args.num_MGs))
# ========================= number MGs has been added ===============
community = Community(nMGs=args.num_MGs, config_path=args.data_file)
print(f'Number of MGs: {community.n_MGs}, argument: {args.num_MGs}')
# ===================================================================
dataset = Dataset()
# ========================================================================================
utility = Utility(simulation, approach, args.save_dir, args.dynamic_dir)  # for saving and plotting data
# ========================================================================================
ems = None
if ems_choice == "FIS":
    from EMS.EMS_FIS import EMS_FIS
    ems = EMS_FIS(community, config_path=args.data_file)
trainer = None
if trainer_choice == "GA":
    from Trainer.GA.GA import GA
    trainer = GA(config_path=args.data_file)

# start simulation
dataset_l = len(dataset.dataset[0])
min_to_h = 1 / 60
tsls_per_h = int((1 / (community.delta_t * min_to_h)))
tsls_per_day = tsls_per_h * 24
problem = Problem(approach, community, ems)
min_costs_per_ex = []
min_daily_costs_per_ex = []
min_monthly_costs_per_ex = []



# offline simulation
if simulation == "offline":
    # consider 364 days as training set and the last day of the year as test set
    # start_tr = 0
    # end_tr = dataset_l - tsls_per_day
    end_tr = dataset_l - tsls_per_day
    if args.offline_train_days is None:
        start_tr = 0
    else:
        tr_days = max(1, int(args.offline_train_days))
        start_tr = max(0, end_tr - tr_days * tsls_per_day)
    start_ts = dataset_l - tsls_per_day
    end_ts = dataset_l
    trainig_set, test_set = dataset.get_training_test_sets(start_tr, end_tr, start_ts, end_ts)
    # perform simulation for the hierarchical EMS approach
    if approach == "hier":
        print("[*CIPAR*]: OFFLINE HIERARCHICAL SIMULATION START")
        best_inds = []
        costs_c_tr = []
        d_costs_c_tr = []
        mo_costs_c_tr = []
        no_pv_costs_c_tr = []
        m_costs_mg_tr = []
        m_d_costs_mg_tr = []
        m_mo_costs_mg_tr = []
        no_pv_costs_mg_tr = []
        no_pv_d_costs_mg_tr = []
        no_pv_mo_costs_mg_tr = []
        costs_c = []
        d_costs_c = []
        mo_costs_c = []
        no_pv_costs_c = []
        m_costs_mg = []
        m_d_costs_mg = []
        m_mo_costs_mg = []
        no_pv_costs_mg = []
        no_pv_d_costs_mg = []
        no_pv_mo_costs_mg = []
        # perform simulation for a given number of executions (for stochastic algorithms)
        for e in range(executions):
            # train the model
            model_data_tr = {"dataset": trainig_set,
                             "community": community,
                             "approach": approach,
                             "evolutionary simulation": "yes"}
            opt_results = trainer.train(problem, par, model_data_tr)
            best_ind = opt_results[1].tolist()
            min_cost = np.round(problem.hier_of(best_ind, model_data_tr), 3)
            results_tr = utility.get_results(simulation, trainig_set, min_cost, community, best_ind)
            utility.save_results(simulation, approach, "training", e, results_tr)
            # after training, reset MGs data, since only the best solution matters for the next test phase
            for i in range(community.n_MGs):
                community.nodes[i].reset_state()
            # record best solutions for each execution
            best_inds.append(best_ind)
            # record training results for each execution
            costs_c_tr.append(results_tr['community']['min_cost'])
            d_costs_c_tr.append(results_tr['community']['min_daily_cost'])
            mo_costs_c_tr.append(results_tr['community']['min_monthly_cost'])
            no_pv_costs_c_tr.append(results_tr['community']['no_pv_cost'])
            m_costs_mg_tr.append(results_tr['community']['mean_cost_per_mg'])
            m_d_costs_mg_tr.append(results_tr['community']['mean_daily_cost_per_mg'])
            m_mo_costs_mg_tr.append(results_tr['community']['mean_monthly_cost_per_mg'])
            no_pv_costs_mg_tr.append(results_tr['community']['mean_no_pv_cost_per_mg'])
            no_pv_d_costs_mg_tr.append(results_tr['community']['mean_no_pv_daily_cost_per_mg'])
            no_pv_mo_costs_mg_tr.append(results_tr['community']['mean_no_pv_monthly_cost_per_mg'])
            # test the model using the best solution (indiviual)
            model_data_ts = {"dataset": test_set,
                             "community": community,
                             "approach": approach,
                             "evolutionary simulation": "no"}
            min_cost = np.round(problem.hier_of(best_ind, model_data_ts),3)
            #===============================================================================
            results = utility.get_results(simulation, test_set, min_cost, community, best_ind)
            utility.save_results(simulation, approach, "test", e, results)
            # ===============================================================================
            # record test results for each execution
            costs_c.append(results['community']['min_cost'])
            d_costs_c.append(results['community']['min_daily_cost'])
            mo_costs_c.append(results['community']['min_monthly_cost'])
            no_pv_costs_c.append(results['community']['no_pv_cost'])
            m_costs_mg.append(results['community']['mean_cost_per_mg'])
            m_d_costs_mg.append(results['community']['mean_daily_cost_per_mg'])
            m_mo_costs_mg.append(results['community']['mean_monthly_cost_per_mg'])
            no_pv_costs_mg.append(results['community']['mean_no_pv_cost_per_mg'])
            no_pv_d_costs_mg.append(results['community']['mean_no_pv_daily_cost_per_mg'])
            no_pv_mo_costs_mg.append(results['community']['mean_no_pv_monthly_cost_per_mg'])
        # get means and stds for results and solutions over the executions
        mean_best_ind = [sum(val) / len(best_inds) for val in zip(*best_inds)]
        std_best_ind = None
        # calculate std only if at least two executions are performed
        if executions > 1:
            std_best_ind = [statistics.stdev(val) for val in zip(*best_inds)]
        # focus on training results
        results_exs_tr = {
            "mean_best_ind": mean_best_ind,
            "std_best_ind": std_best_ind,
            "mean_cost_c": np.mean(costs_c_tr),
            "std_cost_c": np.std(costs_c_tr),
            "mean_daily_cost_c": np.mean(d_costs_c_tr),
            "std_daily_cost_c": np.std(d_costs_c_tr),
            "mean_monthly_cost_c": np.mean(mo_costs_c_tr),
            "std_monthly_cost_c": np.std(mo_costs_c_tr),
            "mean_no_pv_cost_c": np.mean(no_pv_costs_c_tr),
            "std_no_pv_cost_c": np.std(no_pv_costs_c_tr),
            "mean_mean_cost_mg": np.mean(m_costs_mg_tr),
            "std_mean_cost_mg": np.std(m_costs_mg_tr),
            "mean_mean_daily_cost_mg": np.mean(m_d_costs_mg_tr),
            "std_mean_daily_cost_mg": np.std(m_d_costs_mg_tr),
            "mean_mean_monthly_cost_mg": np.mean(m_mo_costs_mg_tr),
            "std_mean_monthly_cost_mg": np.std(m_mo_costs_mg_tr),
            "mean_no_pv_cost_mg": np.mean(no_pv_costs_mg_tr),
            "std_no_pv_cost_mg": np.std(no_pv_costs_mg_tr),
            "mean_no_pv_daily_cost_mg": np.mean(no_pv_d_costs_mg_tr),
            "std_no_pv_daily_cost_mg": np.std(no_pv_d_costs_mg_tr),
            "mean_no_pv_monthly_cost_mg": np.mean(no_pv_mo_costs_mg_tr),
            "std_no_pv_monthly_cost_mg": np.std(no_pv_mo_costs_mg_tr)
        }
        utility.save_results_over_exs(simulation, approach, 'training', results_exs_tr)
        # focus on test results (one individual is considered, i.e. the best one)
        std_best_ind = None
        results_exs = {
            "mean_best_ind": mean_best_ind,
            "std_best_ind": std_best_ind,
            "mean_cost_c": np.mean(costs_c),
            "std_cost_c": np.std(costs_c),
            "mean_daily_cost_c": np.mean(d_costs_c),
            "std_daily_cost_c": np.std(d_costs_c),
            "mean_monthly_cost_c": np.mean(mo_costs_c),
            "std_monthly_cost_c": np.std(mo_costs_c),
            "mean_no_pv_cost_c": np.mean(no_pv_costs_c),
            "std_no_pv_cost_c": np.std(no_pv_costs_c),
            "mean_mean_cost_mg": np.mean(m_costs_mg),
            "std_mean_cost_mg": np.std(m_costs_mg),
            "mean_mean_daily_cost_mg": np.mean(m_d_costs_mg),
            "std_mean_daily_cost_mg": np.std(m_d_costs_mg),
            "mean_mean_monthly_cost_mg": np.mean(m_mo_costs_mg),
            "std_mean_monthly_cost_mg": np.std(m_mo_costs_mg),
            "mean_no_pv_cost_mg": np.mean(no_pv_costs_mg),
            "std_no_pv_cost_mg": np.std(no_pv_costs_mg),
            "mean_no_pv_daily_cost_mg": np.mean(no_pv_d_costs_mg),
            "std_no_pv_daily_cost_mg": np.std(no_pv_d_costs_mg),
            "mean_no_pv_monthly_cost_mg": np.mean(no_pv_mo_costs_mg),
            "std_no_pv_monthly_cost_mg": np.std(no_pv_mo_costs_mg)
        }
        utility.save_results_over_exs(simulation, approach, 'test', results_exs)
        utility.save_and_plot_FIS(simulation, approach, mean_best_ind, ems)
        utility.plot_mgs_data(community, simulation, approach, 'test')
        print(f"[*CIPAR*]: OFFLINE HIERARCHICAL SIMULATION END")
    # self-consumption EMS approach (always offline)
    elif approach == "self":
        print("[*CIPAR*]: SELF-CONSUMPTIN (OFFLINE) SIMULATION START")
        model_data_ts = {"dataset": test_set,
                         "community": community,
                         "approach": approach,
                         "evolutionary simulation": "no"}
        self_cost = np.round(problem.self_of(model_data_ts, "test"), 3)
        # set the best individual to None, since there is not optimizatin here
        best_ind = None
        # set executions to zero, since no more than one execution is needed here
        e = 0
        results = utility.get_results(simulation, test_set, self_cost, community, best_ind)
        utility.save_results(simulation, approach, "test", e, results)
        utility.plot_mgs_data(community, simulation, approach, 'test')
        print(f"[*CIPAR*]: SELF-CONSUMPTION (OFFLINE) SIMULATION END")


# online simulation
if simulation == "online":
    print("[*CIPAR*]: ONLINE SIMULATION START")
    daily_min_costs = []
    # set the time window for online training
    tr_window_tsls = tr_window * tsls_per_day
    # simulate following the hierarchical EMS approach
    if approach == "hier":
        best_inds = []
        costs_c = []
        d_costs_c = []
        mo_costs_c = []
        no_pv_costs_c = []
        m_costs_mg = []
        m_d_costs_mg = []
        m_mo_costs_mg = []
        no_pv_costs_mg = []
        no_pv_d_costs_mg = []
        no_pv_mo_costs_mg = []
        best_ind_avg = []
        # simulate for each execution
        for e in range(executions):
            min_costs_tsl = []
            min_d_costs_tsl = []
            min_mo_costs_tsl = []
            no_pv_costs_tsl = []
            no_pv_d_costs_tsl = []
            no_pv_mo_costs_tsl = []
            m_costs_mg_tsl = []
            m_d_costs_mg_tsl = []
            m_mo_costs_mg_tsl = []
            m_no_pv_costs_mg_tsl = []
            m_no_pv_d_costs_mg_tsl = []
            m_no_pv_mo_costs_mg_tsl = []
            new_couples = []
            mg_level_results = {}
            # prepare data structures for MGs data recording
            for i in range(community.n_MGs):
                key = f'mg_{i}'
                value = {
                    "SoE": [],
                    "p_GL": [],
                    "p_GL_N": [],
                    "p_GL_S": [],
                    "alphas": [],
                    "costs": [],
                    "revenues": [],
                    "inv_costs": [],
                    "C_b_ks": [],
                    "purch_costs": [],
                    "oper_costs": [],
                    "no_pv_costs": []
                }
                new_couples.append((key, value))
            for key, value in new_couples:
                mg_level_results[key] = value
            # perform simulation timeslot by timeslot
            for i in range(tsls_per_day):
                # prepare training and test sets
                start_tr = dataset_l - tsls_per_day + i - tr_window_tsls
                end_tr = dataset_l - tsls_per_day + i
                start_ts = dataset_l - tsls_per_day + i
                end_ts = dataset_l - tsls_per_day + i + 1
                trainig_set, test_set = dataset.get_training_test_sets(start_tr, end_tr, start_ts, end_ts)
                # train the model
                model_data_tr = {"dataset": trainig_set,
                                 "community": community,
                                 "approach": approach,
                                 "evolutionary simulation": "yes"}
                opt_results = trainer.train(problem, par, model_data_tr)
                best_ind = opt_results[1].tolist()
                best_inds.append(best_ind)
                best_of_tr = opt_results[2].tolist()
                min_cost_tr = np.round(best_of_tr[0])
                # test the model using the current best solution (invidivual)
                model_data_ts = {"dataset": test_set,
                                 "community": community,
                                 "approach": approach,
                                 "evolutionary simulation": "no"}
                if i > 0:
                    for mg in range(community.n_MGs):
                        community.nodes[mg].recover_online_state()
                min_cost_tsl = np.round(problem.hier_of(best_ind, model_data_ts), 3)
                results_tsl = utility.get_results(simulation, test_set, min_cost_tsl, community, best_ind)
                min_costs_tsl.append(min_cost_tsl)
                min_d_cost_tsl = results_tsl['community']['min_daily_cost']
                min_mo_cost_tsl = results_tsl['community']['min_monthly_cost']
                no_pv_cost_tsl = results_tsl['community']['no_pv_cost']
                no_pv_d_cost_tsl = results_tsl['community']['no_pv_daily_cost']
                no_pv_mo_cost_tsl = results_tsl['community']['no_pv_monthly_cost']
                m_cost_mg_tsl = results_tsl['community']['mean_cost_per_mg']
                m_d_cost_mg_tsl = results_tsl['community']['mean_daily_cost_per_mg']
                m_mo_cost_mg_tsl = results_tsl['community']['mean_monthly_cost_per_mg']
                m_no_pv_cost_mg_tsl = results_tsl['community']['mean_no_pv_cost_per_mg']
                m_no_pv_d_cost_mg_tsl = results_tsl['community']['mean_no_pv_daily_cost_per_mg']
                m_no_pv_mo_cost_mg_tsl = results_tsl['community']['mean_no_pv_monthly_cost_per_mg']
                min_d_costs_tsl.append(min_d_cost_tsl)
                min_mo_costs_tsl.append(min_mo_cost_tsl)
                no_pv_costs_tsl.append(no_pv_cost_tsl)
                no_pv_d_costs_tsl.append(no_pv_cost_tsl)
                no_pv_mo_costs_tsl.append(no_pv_cost_tsl)
                m_costs_mg_tsl.append(m_cost_mg_tsl)
                m_d_costs_mg_tsl.append(m_d_cost_mg_tsl)
                m_mo_costs_mg_tsl.append(m_mo_cost_mg_tsl)
                m_no_pv_costs_mg_tsl.append(m_no_pv_cost_mg_tsl)
                m_no_pv_d_costs_mg_tsl.append(m_no_pv_d_cost_mg_tsl)
                m_no_pv_mo_costs_mg_tsl.append(m_no_pv_mo_cost_mg_tsl)
                for i in range(community.n_MGs):
                    mg_level_results[f'mg_{i}']["SoE"].append(results_tsl[f'mg_{i}']["SoE"][-1]) # [-1] excludes the initital state
                    mg_level_results[f'mg_{i}']["p_GL"] = results_tsl[f'mg_{i}']["p_GL"]
                    mg_level_results[f'mg_{i}']["p_GL_N"] = results_tsl[f'mg_{i}']["p_GL_N"]
                    mg_level_results[f'mg_{i}']["p_GL_S"] = results_tsl[f'mg_{i}']["p_GL_S"]
                    mg_level_results[f'mg_{i}']["alphas"].append(float(results_tsl[f'mg_{i}']["alphas"][0]))
                    mg_level_results[f'mg_{i}']["costs"].append(float(results_tsl[f'mg_{i}']["costs"][0]))
                    mg_level_results[f'mg_{i}']["revenues"].append(float(results_tsl[f'mg_{i}']["revenues"][0]))
                    mg_level_results[f'mg_{i}']["inv_costs"].append(float(results_tsl[f'mg_{i}']["inv_costs"][0]))
                    mg_level_results[f'mg_{i}']["C_b_ks"].append(float(results_tsl[f'mg_{i}']["C_b_ks"][0]))
                    mg_level_results[f'mg_{i}']["purch_costs"].append(float(results_tsl[f'mg_{i}']["purch_costs"][0]))
                    mg_level_results[f'mg_{i}']["oper_costs"].append(float(results_tsl[f'mg_{i}']["oper_costs"][0]))
                    mg_level_results[f'mg_{i}']["no_pv_costs"].append(float(results_tsl[f'mg_{i}']["no_pv_costs"][0]))
                # save MGs data for the next timeslot
                for mg in range(community.n_MGs):
                    community.nodes[mg].save_online_state()
            # get the mean best solution over executions
            best_ind_avg = [sum(val) / len(best_inds) for val in zip(*best_inds)]
            # save results
            results = {
                "community": {},
                "best_ind": best_ind_avg
            }
            new_couples = []
            for i in range(community.n_MGs):
                key = f'mg_{i}'
                value = {}
                new_couples.append((key, value))
            for key, value in new_couples:
                results[key] = value
            min_cost = sum(min_costs_tsl)
            min_d_cost = sum(min_d_costs_tsl)
            min_mo_cost = sum(min_mo_costs_tsl)
            no_pv_cost = sum(no_pv_costs_tsl)
            no_pv_d_cost = sum(no_pv_d_costs_tsl)
            no_pv_mo_cost = sum(no_pv_mo_costs_tsl)
            m_cost_mg = sum(m_costs_mg_tsl)
            m_d_cost_mg = sum(m_d_costs_mg_tsl)
            m_mo_cost_mg = sum(m_mo_costs_mg_tsl)
            m_no_pv_cost_mg = sum(m_no_pv_costs_mg_tsl)
            m_no_pv_d_cost_mg = sum(m_no_pv_d_costs_mg_tsl)
            m_no_pv_mo_cost_mg = sum(m_no_pv_mo_costs_mg_tsl)
            results['community']['min_cost'] = min_cost
            results['community']['min_daily_cost'] = min_d_cost
            results['community']['min_monthly_cost'] = min_mo_cost
            results['community']['no_pv_cost'] = no_pv_cost
            results['community']['no_pv_daily_cost'] = no_pv_d_cost
            results['community']['no_pv_monthly_cost'] = m_mo_cost_mg
            results['community']['mean_cost_per_mg'] = m_cost_mg
            results['community']['mean_daily_cost_per_mg'] = m_d_cost_mg
            results['community']['mean_monthly_cost_per_mg'] = m_mo_cost_mg
            results['community']['mean_no_pv_cost_per_mg'] = m_no_pv_cost_mg
            results['community']['mean_no_pv_daily_cost_per_mg'] = m_no_pv_d_cost_mg
            results['community']['mean_no_pv_monthly_cost_per_mg'] = m_no_pv_mo_cost_mg
            for i in range(community.n_MGs):
                results[f'mg_{i}']["SoE"] = mg_level_results[f'mg_{i}']["SoE"]
                results[f'mg_{i}']["p_GL"] = mg_level_results[f'mg_{i}']["p_GL"]
                results[f'mg_{i}']["p_GL_N"] = mg_level_results[f'mg_{i}']["p_GL_N"]
                results[f'mg_{i}']["p_GL_S"] = mg_level_results[f'mg_{i}']["p_GL_S"]
                results[f'mg_{i}']["alphas"] = mg_level_results[f'mg_{i}']["alphas"]
                results[f'mg_{i}']["costs"] = mg_level_results[f'mg_{i}']["costs"]
                results[f'mg_{i}']["revenues"] = mg_level_results[f'mg_{i}']["revenues"]
                results[f'mg_{i}']["inv_costs"] = mg_level_results[f'mg_{i}']["inv_costs"]
                results[f'mg_{i}']["C_b_ks"] = mg_level_results[f'mg_{i}']["C_b_ks"]
                results[f'mg_{i}']["purch_costs"] = mg_level_results[f'mg_{i}']["purch_costs"]
                results[f'mg_{i}']["oper_costs"] = mg_level_results[f'mg_{i}']["oper_costs"]
                results[f'mg_{i}']["no_pv_costs"] = mg_level_results[f'mg_{i}']["no_pv_costs"]
            utility.save_results(simulation, approach, "test", e, results)
            # record results over executions
            costs_c.append(results['community']['min_cost'])
            d_costs_c.append(results['community']['min_daily_cost'])
            mo_costs_c.append(results['community']['min_monthly_cost'])
            no_pv_costs_c.append(results['community']['no_pv_cost'])
            m_costs_mg.append(results['community']['mean_cost_per_mg'])
            m_d_costs_mg.append(results['community']['mean_daily_cost_per_mg'])
            m_mo_costs_mg.append(results['community']['mean_monthly_cost_per_mg'])
            no_pv_costs_mg.append(results['community']['mean_no_pv_cost_per_mg'])
            no_pv_d_costs_mg.append(results['community']['mean_no_pv_daily_cost_per_mg'])
            no_pv_mo_costs_mg.append(results['community']['mean_no_pv_monthly_cost_per_mg'])
        # get means and stds for results over executions
        mean_best_ind_exs = [sum(val) / len(best_inds) for val in zip(*best_inds)]
        std_best_ind_exs = [statistics.stdev(val) for val in zip(*best_inds)]
        results_exs = {
            "mean_best_ind": mean_best_ind_exs,
            "std_best_ind": std_best_ind_exs,
            "mean_cost_c": np.mean(costs_c),
            "std_cost_c": np.std(costs_c),
            "mean_daily_cost_c": np.mean(d_costs_c),
            "std_daily_cost_c": np.std(d_costs_c),
            "mean_monthly_cost_c": np.mean(mo_costs_c),
            "std_monthly_cost_c": np.std(mo_costs_c),
            "mean_no_pv_cost_c": np.mean(no_pv_costs_c),
            "std_no_pv_cost_c": np.std(no_pv_costs_c),
            "mean_mean_cost_mg": np.mean(m_costs_mg),
            "std_mean_cost_mg": np.std(m_costs_mg),
            "mean_mean_daily_cost_mg": np.mean(m_d_costs_mg),
            "std_mean_daily_cost_mg": np.std(m_d_costs_mg),
            "mean_mean_monthly_cost_mg": np.mean(m_mo_costs_mg),
            "std_mean_monthly_cost_mg": np.std(m_mo_costs_mg),
            "mean_no_pv_cost_mg": np.mean(no_pv_costs_mg),
            "std_no_pv_cost_mg": np.std(no_pv_costs_mg),
            "mean_no_pv_daily_cost_mg": np.mean(no_pv_d_costs_mg),
            "std_no_pv_daily_cost_mg": np.std(no_pv_d_costs_mg),
            "mean_no_pv_monthly_cost_mg": np.mean(no_pv_mo_costs_mg),
            "std_no_pv_monthly_cost_mg": np.std(no_pv_mo_costs_mg)
        }
        utility.save_results_over_exs(simulation, approach, 'test', results_exs)
        utility.save_and_plot_FIS(simulation, approach, best_ind_avg, ems)
        utility.plot_mgs_data(community, simulation, approach, 'test')
        print(f"[*CIPAR*]: ONLINE SIMULATION END")
    elif approach == "self":
        raise ValueError('[*CIPAR*] Use offline simulation for self-consumption approach')
    print(f"[*CIPAR*]: ONLINE SIMULATION END")


# offline benchmark simulation
if simulation == 'offline_benchmark':
    print("[*CIPAR*]: BENCHMARK (OFFLINE) SIMULATION START")
    min_to_h = 1 / 60
    tsls_per_h = int((1 / (community.delta_t * min_to_h)))
    tsls_per_day = tsls_per_h * 24
    dataset_l = len(dataset.dataset[0])
    start_tr = 0
    end_tr = dataset_l - tsls_per_day
    start_ts = dataset_l - tsls_per_day
    end_ts = dataset_l
    _, test_set = dataset.get_training_test_sets(start_tr, end_tr, start_ts, end_ts)
    data = {"dataset": test_set, "community": community}
    optimizer = ScipySolver(data)
    community = data['community']
    dataset = data['dataset']
    cost, no_pv_cost, sel_cons_cost = optimizer.optimize()
    print(f'Optimal hierachical cost: {cost}')
    print(f'No PV cost: {no_pv_cost}')
    print(f'Self-consumption cost: {sel_cons_cost}')
    print(f"[*CIPAR*]: BENCHMARK (OFFLINE) SIMULATION END")




