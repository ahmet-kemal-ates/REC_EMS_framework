from Benchmark.Benchmark import Benchmark
from scipy.optimize import minimize
import numpy as np


class ScipySolver(Benchmark):

    def __init__(self, data):
        self.community = data['community']
        self.dataset = data['dataset']

    '''
    Returns the HEMS hierarchical OF value.
    :param alphas: decision variables
    :type alpha: float
    :return cost: hierarchical OF value
    :rtype cost: float
    :return no_pv_cost: no PV cost (no local EMSs neither HEMS)
    :rtype no_pv_cost: float
    :return sel_cons_cost: self-consumption cost (only local EMSs)
    :rtype no_pv_cost: float
    '''
    def offline_hier_of(self, alphas):
        n_mgs = self.community.n_MGs
        of = 0
        for tsl in range(len(self.dataset[0])):
            for i in range(n_mgs):
                alpha_index = i + tsl * n_mgs
                self.community.nodes[i].simulate(self.dataset, tsl, alphas[alpha_index])
        # reset the REC state for evaluating the next potential solution
        for i in range(n_mgs):
            of = of + sum(self.community.nodes[i].cost_values)
            self.community.nodes[i].reset_state()
        return of

    '''
    Returns the HEMS hierarchical OF value after the optimization end.
    :param optim_alphas: decision variables
    :type optim_alpha: float
    :return cost: hierarchical OF value
    :rtype cost: float
    :return no_pv_cost: no PV cost (no local EMSs neither HEMS)
    :rtype no_pv_cost: float
    :return sel_cons_cost: self-consumption cost (only local EMSs)
    :rtype no_pv_cost: float
    '''
    def last_call_of(self, optim_alphas):
        n_mgs = self.community.n_MGs
        cost = 0
        no_pv_cost = 0
        sel_cons_cost = 0
        for tsl in range(len(self.dataset[0])):
            for i in range(n_mgs):
                alpha_index = i + tsl * n_mgs
                self.community.nodes[i].simulate(self.dataset, tsl, optim_alphas[alpha_index])
        for i in range(n_mgs):
            cost = cost + sum(self.community.nodes[i].cost_values)
            no_pv_cost = no_pv_cost + sum(self.community.nodes[i].no_pv_costs)
            self.community.nodes[i].reset_state()
        for tsl in range(len(self.dataset[0])):
            for i in range(n_mgs):
                self.community.nodes[i].simulate(self.dataset, tsl, 1)
        for i in range(n_mgs):
            sel_cons_cost = sel_cons_cost + sum(self.community.nodes[i].cost_values)
        return cost, no_pv_cost, sel_cons_cost

    '''
    Performs optimization.
    :param -: -
    :type -: -
    :return cost: hierarchical OF value
    :rtype cost: float
    :return no_pv_cost: no PV cost (no local EMSs neither HEMS)
    :rtype no_pv_cost: float
    :return sel_cons_cost: self-consumption cost (only local EMSs)
    :rtype no_pv_cost: float
    '''
    def optimize(self):
        num_vars = self.community.n_MGs * len(self.dataset[0])
        bounds = [(0, 1)] * num_vars
        D = 0.5
        x0 = np.random.uniform(1 - D, 1, size=num_vars)
        solution = minimize(self.offline_hier_of,
                            x0,
                            method='Trust-constr',
                            bounds=bounds,
                            constraints=None
                            )
        cost, no_pv_cost, sel_cons_cost = self.last_call_of(solution.x)
        return cost, no_pv_cost, sel_cons_cost



