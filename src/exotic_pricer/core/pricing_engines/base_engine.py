# Filepath: src/exotic_pricer/core/pricing_engines/base_engine.py
from abc import ABC, abstractmethod
from src.exotic_pricer.core.models.base_model import BaseModel
from src.exotic_pricer.instruments.base_option import BaseOption

class BaseEngine(ABC):
    def __init__(self, 
                 model: BaseModel, 
                 instrument: BaseOption, 
                 **kwargs):
        self.model = model
        self.instrument = instrument
        self.instrument.model = self.model
        self.cached_price = None

    @abstractmethod
    def price(self) -> float:
        pass

    @abstractmethod
    def greeks(self) -> dict:
        pass

