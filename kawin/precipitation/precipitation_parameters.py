from typing import Protocol
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from kawin.state_process import ModelState
from kawin.precipitation.parameters.volume import Volume
from kawin.precipitation.parameters.shape_factors import ShapeDescription, SphereDescription
from kawin.precipitation.parameters.strain_energy import StrainEnergyDescription, MatrixElasticParameters, ConstantStrainEnergy, elastic_constants_to_t2
from kawin.precipitation.parameters.strain_energy import AspectRatioFunction, ConstantAspectRatio
from kawin.precipitation.parameters.nucleation import NucleationDescription, DislocationDescription
from kawin.precipitation.population_balance import PSDState

class PrecipitationModelTemperature(ABC):
    @abstractmethod
    def compute_temperature(self, time: float|list[float]) -> float|list[float]:
        pass

    @abstractmethod
    def max_dt(self, time: float) -> float:
        pass

class IsothermalTemperature:
    def __init__(self, T: float|list[float]):
        self.T = T

    def compute_temperature(self, time: float|list[float]) -> float|list[float]:
        return np.squeeze(self.T*np.ones(np.array(time).shape))

    def max_dt(self, time: float) -> float:
        return np.inf

class HeatTreatmentProfile:
    def __init__(self, times: list[float], temperatures: list[float], max_temperature_change=1):
        self.times = times
        self.temperatures = temperatures
        self.max_temperature_change = self.max_temperature_change

    def compute_temperature(self, time: float|list[float]) -> list[float]:
        return np.interp(time/3600, self.times, self.temperatures, self.temperatures[0], self.temperatures[-1])

    def max_dt(self, time: float) -> float:
        if time < self.times[0]:
            return self.times[0] - time
        elif time > self.times[-1]:
            return np.inf
        else:
            idx = np.searchsorted(self.times, time)
            # slope dt/dT gives time for change in 1 degree temperature difference
            slope = np.abs((self.times[idx]-self.times[idx-1])/(self.temperatures[idx]-self.temperatures[idx-1]))
            min_above = self.times[idx]-time + 1e-6
            return np.amin([min_above, slope*self.max_temperature_change])

@dataclass
class MatrixParameters:
    phase: str
    solutes: list[str]
    volume: Volume

    elastic_parameters: MatrixElasticParameters = field(default_factory=lambda: MatrixElasticParameters(elastic_constants_to_t2(0,0,0)))
    bulk_n0: float = 1e30
    dislocation_density: float = 5e12
    grain_size: float = 100
    grain_aspect_ratio: float = 1
    gb_energy: float = 0.3
    theta: float = 2

@dataclass
class PrecipitateParameters:
    phase: str
    gamma: float
    volume: Volume
    shape: ShapeDescription = field(default_factory=lambda: SphereDescription())
    strain_energy: StrainEnergyDescription = field(default_factory=lambda: ConstantStrainEnergy(0))
    nucleation_site: NucleationDescription = field(default_factory=lambda: DislocationDescription())
    ar_function: AspectRatioFunction = field(default_factory=lambda: ConstantAspectRatio())
    parent_phases: list[str] = field(default_factory=lambda: [])

    infinite_precipitate_diffusion: bool = True
    r_min: float = 3e-10

def compute_gibbs_thompson_contribution(mat: MatrixParameters, prec: PrecipitateParameters, radii, aspect_ratio=None):
    if aspect_ratio is None:
        aspect_ratio = prec.ar_function(radii, prec.gamma)
    nr = prec.shape.normal_radii(aspect_ratio)
    strain = prec.strain_energy.compute(mat.elastic_parameters, nr)
    thermo_factor = prec.shape.thermo_factor(aspect_ratio)
    return prec.volume.vm * (strain + 2*thermo_factor*prec.gamma / radii)