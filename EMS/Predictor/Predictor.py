from abc import ABC, abstractmethod

class Predictor(ABC):

    def predict(self, time_series, horizon):
        pass

