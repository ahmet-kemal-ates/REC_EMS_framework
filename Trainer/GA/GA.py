# GENETIC ALGORITHM (GA) CLASS MODULE

# import modules
import numpy as np
import copy
from statistics import mean
import time
import concurrent.futures
from functools import partial
from Trainer.GA.utils_funcs import save_results
from Trainer.GA.utils_funcs import visualize_GA_results
from Trainer.Trainer import Trainer
import json
import multiprocessing
from joblib import Parallel, delayed



class GA(Trainer):
    """
    This class contains the methods to execute a Genetic Algorithm (GA) for
    optimization purposes. The GA is based on the following operators:
    - Selection: Tournament Selection
    - Crossover: Convex Crossover
    - Mutation: Custom Mutation
    The GA is executed by the method execute_ga, which takes as input the
    problem data, the Objective Function (Problem) object and the parallelization
    parameter. The method returns the optimization results, including the best
    individual, the best Problem value, the number of passed generations and the
    stopping condition. The method also saves the optimization results, the
    computational cost and plots the best-mean Problem values.

    arguments of GAClass are:
    - meta_params: meta-parameters for the GA
    - gene_lim: genes limits

    and the methods are:
    - execute_ga: execute the GA
    - save_results: save optimization results
    - calc_comp_cost: calculate and save computational cost
    - plot_best_mean: plot best-mean figures
    - calculate_of: calculate the Problem values for the whole population
    - selection: perform Tournament Selection
    - crossover: perform Convex Crossover
    - mutation: perform custom Mutation

    the outputs are:
    - opt_results: optimization results
    """

    def __init__(self, config_path='data/data.json'):
        self.meta_params = None
        self.gene_lim = None
        self.config_path = config_path
        self.load_data()
        # =============================================================================
        # extract meta-parameters:
        self.population_size = self.meta_params["population_size"]  # population (number of individuals) = 100
        self.cross_fraction = self.meta_params["crossover_fraction"]  # crossover fraction = 0.8
        self.mutation_probability = self.meta_params["mutation_probability"]  # mutation probability = 0.5
        self.mutation_attenuation = self.meta_params["mutation_attenuation"]  # mutation attenuation rate = 0.5
        self.stop_condition = self.meta_params["stopping_criteria"]  # stopping condition = 'max_gen' or 'max_stall'
        self.max_n_generation = self.meta_params["number_generations"]  # max number of generations = 300
        self.max_n_stall = self.meta_params["max_stall"]  # max number of stall generations = 50
        self.tolerance = self.meta_params["tolerance"]  # stall generations tolerance = 0.00001
        self.elit_n = self.meta_params["number_elite"]  # number of Elite individuals = 10
        self.tournament_size = self.meta_params["tournament_size"]  # tournament size for selection = 2
        self.prog_fr = self.meta_params["progeny"]  # progeny mutation fraction = 0.5
        self.of_threshold = self.meta_params["of_threshold"]  # progeny mutation fraction = 0.5
        # =============================================================================

    # execute the GA
    # input:
    #   data         -> problem data
    #   of           -> Objective Function (Problem) object
    #   par          -> parallelization ('on' or 'off')
    # ex             -> execution
    # output:
    #   opt_results:
    #       of.name      -> Problem name
    #       best_cur_of  -> best individual
    #       best_of_v    -> best Problem value
    #       g            -> number of passed generations
    #       stop_c       -> stopping condition
    def train(self, problem, par, data):
        print('[*CIPAR*] Start training...')
        # measure start time
        ga_start_time = time.time()
        # =============================================================================
        # extract Problem data
        of_name = problem.approach
        of_formula = problem.formula

        # calculate numbers of genes and individuals for operators
        gene_n = len(self.gene_lim[0])  # number of genes
        cr_n = round(self.cross_fraction * self.population_size)  # number of individuals for crossover
        mut_n = self.population_size - self.elit_n - cr_n  # number of individuals for mutation

        # initialize population and necessary data structures
        population = np.zeros((self.population_size, gene_n + 1))  # population
        # print(np.shape(population))

        best_ofs = []  # best OFs list
        avg_ofs = []  # mean OFs list
        # =============================================================================
        # generate first random population
        for j in range(gene_n):
            inf = self.gene_lim[0][j]  # gene lower limit
            sup = self.gene_lim[1][j]  # gene upper limit
            # r = np.random.random()
            # allele = inf + r * (sup - inf)  # gene allele
            population[:, j] = np.random.uniform(inf, sup, self.population_size)

        # =============================================================================
        gen_costs = []
        # generations loop
        for g in range(self.max_n_generation):
            print(f'[*CIPAR*] Start gen: {g}')
            gen_start_time = time.time()
            # calculate mutation decay
            mut_dec = (1 - g / self.max_n_generation) ** self.mutation_attenuation  # mutation decay

            # calculate Problem for each individual
            pop_copy_1 = copy.deepcopy(population)  # population copy
            var_pop_copy_1=[row[:-1] for row in pop_copy_1]  # only Genes variables
            of_values = self.of_calculation(of_formula, var_pop_copy_1, data, par)  # Problem values
            # ===========================================================================
            # update population with Problem values
            pop_copy_1.T[-1] = of_values
            # ===========================================================================
            # sort Individuals by increasing Problem
            pop_copy_2 = copy.deepcopy(pop_copy_1)
            indices = np.argsort(pop_copy_2[:, gene_n])  # Get the indices that would sort the array by gene_n column
            sorted_pop = pop_copy_2[indices]  # Sort the array using these indices
            # ===========================================================================
            # get the best Individual, its Problem and population mean OFs
            best_cur_index = indices[0]
            best_cur_row = sorted_pop[0]
            best_ofs.append(best_cur_row[gene_n])  # best Problem
            avg_ofs.append(np.mean(sorted_pop[:, gene_n]))  # mean Problem

            print(f'[*CIPAR*] Best OF: {best_ofs[g]}')
            # ===========================================================================
            # check stopping condition
            if self.stopping_condition(self.stop_condition, g, best_ofs, self.tolerance, self.max_n_stall, self.max_n_generation):
                best_ind = best_cur_row[:gene_n]  # best individual
                best_of_v = best_cur_row[gene_n:gene_n+1]  # best of value
                mean_gen_cost = np.mean(gen_costs)  # mean computational cost per Generation
                opt_results = [of_name, best_ind, best_of_v, g, self.stop_condition, mean_gen_cost]
                opt_results_ = {"Objective function": of_name,
                                "Best individual": best_ind.tolist(),
                                "Best Problem": best_of_v.tolist(),
                                "Number of generations": g,
                                "Stopping condition": self.stop_condition,
                                "Generation mean cost": mean_gen_cost
                                }
                return opt_results
            # ===========================================================================
            # find Elite individuals
            pop_copy_3 = copy.deepcopy(sorted_pop)
            elit_individuals = pop_copy_3[:self.elit_n]  # Elite individuals
            # ===========================================================================
            # perform Selection on the not sorted population
            pop_copy_4 = copy.deepcopy(pop_copy_1)
            cross_individuals = np.zeros((cr_n, gene_n + 1))
            for i in range(cr_n):
                # selected Individual
                selected_individual = self.selection(pop_copy_4, self.tournament_size, self.population_size, gene_n)
                cross_individuals[i] = selected_individual  # Individuals for Crossover
            # ===========================================================================
            # get Individuals to be mutated
            pop_copy_5 = copy.deepcopy(pop_copy_1)
            mut_index = int(self.elit_n + cr_n * (1 - self.prog_fr))  # 4 + 25 * (1 - 0.5) = 4 + 12 = 16
            mut_individuals = pop_copy_5[mut_index:mut_index + mut_n, :]  # Individuals to be mutated
            # ===========================================================================

            # set to 0 (default) the OFs of mutation and crossover Individuals
            cross_individuals[:, gene_n] = 0
            mut_individuals[:, gene_n] = 0
            # ===========================================================================
            # perform  Crossover
            child_individuals = self.crossover(cross_individuals, gene_n, cr_n)  # children
            # ===========================================================================
            # perform Mutation
            mutated_individuals = self.mutation(mut_individuals, gene_n, mut_n, mut_dec)
            # ===========================================================================
            # compose the new population
            # print(np.shape(elit_individuals), np.shape(child_individuals), np.shape(mutated_individuals))
            new_pop = np.concatenate((elit_individuals, child_individuals, mutated_individuals), axis=0)

            # check compliance with Alleles bounds
            decision_up = np.round(new_pop[:, :-1],3) > np.expand_dims(self.gene_lim[1], axis=0)
            decision_down = np.round(new_pop[:, :-1],3) < np.expand_dims(self.gene_lim[0], axis=0)
            decision = decision_up + decision_down
            if decision.any():
                raise ValueError('[*CIPAR*] Alleles beyond bounds')

            # update population for the next generation
            population = new_pop
            # calculate Generation computational cost
            gen_cost = time.time() - gen_start_time
            print(f'[*CIPAR*] Time per gen = {gen_cost}')
            gen_costs.append(gen_cost)

    # =============================================================================
    def of_calculation(self, of, pop_copy, data, par):
        """
        Calculate the Problem values for the whole population
        :param of: Objective function
        :param pop_copy: deep copy of the population
        :param data: model data
        :param par: parallelization (True or False)
        :return: Problem values for the whole population
        """
        # with parallelization
        if par:
            of_values = []
            '''
            curried_function = partial(of, data)
            num_cores = multiprocessing.cpu_count()
            with concurrent.futures.ThreadPoolExecutor() as executor:
                outcomes = list(executor.map(curried_function, pop_copy))
                print(f'{outcomes}')
                of_values.extend(outcomes)
            '''
            curried_function = partial(of, data)
            num_cores = multiprocessing.cpu_count()
            outcomes = Parallel(n_jobs=min(multiprocessing.cpu_count(), 61))(delayed(of)(pop_element, data) for pop_element in pop_copy)
            of_values.extend(outcomes)
        # without parallelization
        elif par == False:
            of_values = [of(pop_copy[i], data) for i in range(len(pop_copy))]
        else:
            raise ValueError('*CIPAR*: Invalid parallelization option!')
        return of_values

    # perform Tournament Selection
    def selection(self, population, tournament_size, population_size, gene_size):
        """
        Perform Tournament Selection
        :param population:
        :param tournament_size:
        :param population_size:
        :param gene_size:
        :return: Winner individual
        """
        # get the first tournament participant index
        first_index = round(np.random.uniform() * (population_size - tournament_size - 1))
        # get the rest of participants
        part_individuals = population[first_index:first_index + tournament_size, :]
        # find the tournament winner
        winner_index = np.argsort(part_individuals[:, gene_size])
        winner = part_individuals[winner_index[0], :]

        return winner

    # perform Convex Crossover
    def crossover(self, cross_inds, gene_n, cr_n):
        # generate a random number in the range [0,1)
        r = np.random.uniform()
        # initialize the children list
        children = np.zeros((cr_n, gene_n+1))
        # breed parents
        for i in range(cr_n-1):
            parent_1 = cross_inds[i,:]
            parent_2 = cross_inds[i + 1,:]
            child_1 = r*parent_1 + (1 - r)*parent_2
            child_2 = r*parent_2 + (1 - r)*parent_1
            children[i,: ] = child_1
            children[i + 1,: ] = child_2
        return children

    # perform Uniform customized Mutation
    # input:
    #   mut_inds     -> individuls to be mutated
    #   gene_n       -> genes number
    #   mut_p        -> mutation probability
    #   gene_lim     -> gene bounds
    #   mut_att      -> mutation attenuation rate
    #   g            -> current generation
    #   mut_n        -> number of individuals for mutation
    # output:
    #   mutated_inds -> mutated individuals
    def mutation(self, mut_individuals, gene_n, mut_n, mut_dec):
        mutated_inds = np.zeros((mut_n, gene_n+1))
        for i in range(mut_n):
            for j in range(gene_n):
                if np.random.uniform() <= self.mutation_probability:
                    delta = 0
                    max_delta_n = mut_individuals[i,j] - self.gene_lim[0][j]
                    max_delta_p = self.gene_lim[1][j] - mut_individuals[i, j]
                    r = round(np.random.uniform(),2)
                    if 0.0 <= r <= 0.5:
                        delta = max_delta_p - (r/0.5)*max_delta_p
                    if 0.51 <= r <= 1.0:
                        delta = - max_delta_n * ((r - 0.5)/0.5)
                    mutated_inds[i,j] = mut_individuals[i,j] + delta*mut_dec
                else:
                    mutated_inds[i, j] = mut_individuals[i, j]
        return mutated_inds

    def stopping_condition(self, stop_c, generation_number, best_ofs, tol, max_stall_gen, max_n_gen):
        # current state
        # Maximum Stall Generations condition
        if stop_c == 'max_stall' and generation_number >= (max_stall_gen-1):
                last_bOFs = best_ofs[-max_stall_gen:]
                part_deltas = [abs(last_bOFs[i] - last_bOFs[i + 1]) for i in range(len(last_bOFs) - 1)]
                if mean(part_deltas) <= tol:
                    return True
        # Maximum Generations condition
        elif stop_c == 'max_gen' and generation_number==(max_n_gen-1):
            return True
        elif stop_c == 'threshold' and np.min(best_ofs) <= self.of_threshold:
            return True
        return False

    def load_data(self):
        with open(self.config_path, "r", encoding="utf-8") as file:
            ga_data = json.load(file)
        self.gene_lim = ga_data["optimization_params"]["gene_lims"]
        self.meta_params = ga_data["optimization_params"]["meta_params"]
