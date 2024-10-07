class Problem:

    def __init__(self, approach, community, ems):
        self.approach = approach
        self.formula = self.get_fitness()
        self.community = community
        self.ems = ems

    '''
    Gets the right Objective Function to run.
    :return of: Objective Function formula
    :rtype of: object
    '''
    def get_fitness(self):
        formula = None
        if self.approach == "hier":
            formula = self.hier_of
        elif self.approach == "self":
            formula = self.self_of
        else:
            raise ValueError("[*CIPAR*]: Invalid value for 'approach' inserted!")
        return formula

    def hier_of(self, encoded_model, data):
        '''
        The hierarchical Objective Function.
        :param encoded_model: The GA individual
        :type encoded_model: list
        :param data: REC data
        :type data: list
        :return of: Objective Function value
        :rtype of: float
        '''
        dataset = data["dataset"]
        self.community = data["community"]
        evolutionary_sim = data["evolutionary simulation"]
        n_mgs = len(self.community.nodes)
        # local self-consumption
        alpha = 1
        mg_SoEs = []
        mg_costs = []
        # calculate self-consumption costs for each MG in the REC
        for i in range(n_mgs):
            mg = self.community.nodes[i]
            mg_cost = mg.simulate(dataset, alpha)
            mg_costs.append(mg_cost)
            # record SoEs to be passed as an input to the inference system
            mg_SoE = round(mg.ESS.SoE, 3)
            mg_SoEs.append(mg_SoE)
        # infer global (hierarchically superior) decisions
        alpha_vector = self.ems.infer(encoded_model, mg_SoEs)
        # reset the SoEs and other previous MGs data, since only the new global decisions matters from now on
        for i in range(n_mgs):
            self.community.nodes[i].reset_state()
        mg_costs = []
        # calculate costs for each MG in the REC, with global decisions
        for i in range(n_mgs):
            mg_cost = self.community.nodes[i].simulate(dataset, alpha_vector[i])
            mg_costs.append(mg_cost)
        of = sum(mg_costs)
        # reset the SoEs and other previous MGs data, if a new evolutionary individual has to be tested
        if evolutionary_sim == 'yes':
            for i in range(n_mgs):
                self.community.nodes[i].reset_state()
        return of

    def self_of(self, data, opt = "test"):
        """
        The self-consumption objective function (always in offline mode).
        :param data: REC data
        :type data: list
        :return of: objective function value
        :rtype of: float
        """
        dataset = data["dataset"]
        n_mgs = len(self.community.nodes)
        alpha = 1
        all_mg_costs = []
        # calculate costs for every mg in the REC
        for i in range(n_mgs):
            mg = self.community.nodes[i]
            mg_cost = mg.simulate(dataset, alpha)
            all_mg_costs.append(mg_cost)
        of = sum(all_mg_costs)
        return of
