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
        community = data["community"]
        n_mgs = len(self.community.nodes)
        # local self-consumption
        alpha = 1
        mg_SoEs = []
        mg_costs = []
        for i in range(n_mgs):
            mg = self.community.nodes[i]
            mg_cost = mg.simulate(dataset, alpha)
            mg_SoE = round(mg.ESS.SoE, 3)
            mg_SoEs.append(mg_SoE)
            mg_costs.append(mg_cost)
        alpha_vector = self.ems.infer(encoded_model, mg_SoEs)
        for i in range(n_mgs):
            self.community.nodes[i].reset_state()
        mg_costs = []
        for i in range(n_mgs):
            mg_cost = self.community.nodes[i].simulate(dataset, alpha_vector[i])
            mg_costs.append(mg_cost)
        of = sum(mg_costs)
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
