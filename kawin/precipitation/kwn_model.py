from typing import Self, Protocol
from dataclasses import dataclass
import copy

import numpy as np

from pycalphad import variables as v

from kawin.state_process import ModelState, DifferentialEquationProcess
from kawin.thermo.thermodynamics import Thermodynamics
from kawin.thermo.interfacial_composition import InterfacialCompositionFunction, compute_interfacial_composition_equilibrium
from kawin.precipitation.nucleation_rate import NucleationRateFunction, compute_steady_state_nucleation, compute_incubation
from kawin.precipitation.ostwald_ripening import GrowthRateFunction, compute_growth_rate_binary, compute_growth_rate_curvature
from kawin.precipitation.precipitation_parameters import MatrixParameters, PrecipitateParameters, IsothermalTemperature, PrecipitationModelTemperature, compute_gibbs_thompson_contribution
from kawin.precipitation.population_balance import PSDState, EulerianPBM

@dataclass
class PrecipitationState(ModelState):
    # not to be recorded
    solutes: list[str]
    phases: list[str]

    composition: np.array
    xeq_alpha: np.ndarray
    xeq_beta: np.ndarray
    dg: np.array
    incubation: np.array  # NOTE: not the incubation time, but the collective incubuation (exp(-tau/t))
    g_crit: np.array
    r_crit: np.array
    r_nuc: np.array
    nuc_rate: np.array
    prec_density: np.array
    r_avg: np.array
    ar_avg: np.array
    vol_frac: np.array
    fconc: np.array

    # constructed per phase
    psds: list[PSDState]

    @staticmethod
    def to_data(state: Self) -> dict[str, np.ndarray]:
        ...

    @staticmethod
    def create_dataset() -> dict[str, np.ndarray]:
        ...

    @staticmethod
    def append_to_dataset(dataset: dict[str, np.ndarray], data: dict[str, np.ndarray]):
        ...

    @staticmethod
    def get_dataset_slice(dataset: dict[str, np.ndarray], idx: int) -> dict[str, np.ndarray]:
        ...

    @staticmethod
    def interpolate(a: Self, b: Self, time: float) -> Self:
        ...

    def psd(self, phase):
        return self.psds[self.phases.index(phase)]


@dataclass
class Constraints:
    min_radius = 3e-10
    max_dt_fraction = 1e-2
    min_dt_fraction = 1e-5
    check_temperature = True
    max_non_isothermal_dt = 1
    check_psd = True
    max_dissolution = 1e-3
    check_rcrit = True
    max_rcrit_change = 0.01
    check_nucleation = True
    max_nucleation_rate_change = 0.5
    min_nucleation_rate = 1e-5
    check_volume_pre = True
    max_volume_change = 0.001
    min_composition = 0
    min_nucleate_density = 1e-10

class TimeConstraintFunction(Protocol):
    def __call__(
            self, prev_state: PrecipitationState, curr_state: PrecipitationState,
            matrix: MatrixParameters, precipitate: PrecipitateParameters,
            prev_dt: float, max_dt: float):
        ...

class PrecipitationModel(DifferentialEquationProcess):
    state_definition = PrecipitationState

    def __init__(
            self,
            matrix: MatrixParameters,
            precipitates: list[PrecipitateParameters],
            thermodynamics: Thermodynamics,
            initial_composition: dict[str, float],
            temperature: PrecipitationModelTemperature|float,
            nucleation_rate_function: NucleationRateFunction = None,
            growth_rate_function: GrowthRateFunction = None,
            *args, **kwargs):
        super().__init__()

        self.matrix = matrix
        if isinstance(precipitates, PrecipitateParameters):
            precipitates = [precipitates]
        self.precipitates = precipitates
        self.phases = np.array([p.phase for p in self.precipitates])
        self.ref_element = list[set(self.therm.nonvacant_elements) - set(self.matrix.solutes)][0]
        self.solutes = self.matrix.solutes
        self.sorted_solutes = sorted(self.solutes)

        self.therm = thermodynamics
        self.initial_composition = initial_composition
        self.initial_composition_array = np.array([self.initial_composition[e] for e in self.solutes])
        self.temperature = temperature
        if np.isscalar(temperature):
            self.temperature = IsothermalTemperature(temperature)

        self.pbm_definition = EulerianPBM(1e-10, 1e-9, 150, 100, 200, 1, 1e-3)
        self.nucleation_cache = {phase: {} for phase in self.phases}
        self.growth_rate_cache = {phase: {} for phase in self.phases}

        if nucleation_rate_function is None:
            self.nucleation_rate_function = None
        else:
            self.nucleation_rate_function = nucleation_rate_function

        if growth_rate_function is None:
            self.growth_rate_function: GrowthRateFunction = compute_growth_rate_curvature if len(self.solutes) > 1 else compute_growth_rate_binary
        else:
            self.growth_rate_function = growth_rate_function

        self.constraints = Constraints()
        self.constraint_functions: list[TimeConstraintFunction] = []

        self.prev_state = None
        self.prev_dt = None
        self.max_dt = None
        self.growth_rate = {phase: None for phase in self.phases}

        self.psd_xalpha = [None for _ in self.phases]
        self.psd_xbeta = [None for _ in self.phases]

    def setup_initial_state_data(self, state: PrecipitationState) -> PrecipitationState:
        state.solutes = self.solutes
        state.phases = self.phases

        state.composition = np.zeros(len(self.solutes))
        state.xeq_alpha = np.zeros((len(self.phases), len(self.solutes)))
        state.xeq_beta = np.zeros((len(self.phases), len(self.solutes)))
        state.dg = np.zeros(len(self.phases))
        state.incubation = np.zeros(len(self.phases))
        state.g_crit = np.zeros(len(self.phases))
        state.r_crit = np.zeros(len(self.phases))
        state.r_nuc = np.zeros(len(self.phases))
        state.nuc_rate = np.zeros(len(self.phases))
        state.prec_density = np.zeros(len(self.phases))
        state.r_avg = np.zeros(len(self.phases))
        state.ar_avg = np.zeros(len(self.phases))
        state.vol_frac = np.zeros(len(self.phases))
        state.fconc = np.zeros((len(self.phases), len(self.solutes)))

        state.psds = [self.pbm_definition.initialize_state() for _ in self.phases]

        # Compute initial values
        self.update_mass(state) # handles preset PSD data
        self.update_nucleation_parameters(state)
        return state

    def update_nucleation(self, state: PrecipitationState):
        conditions = {v.P: 101325, v.N: 1, v.T: self.temperature.compute_temperature(0), v.GE: 0}
        for e, element in enumerate(self.solutes):
            conditions[v.X(element)] = state.composition[e]
        for p, phase in enumerate(self.phases):
            nuc_data = self.nucleation_rate_function(self.therm, conditions, self.matrix, self.precipitates[p], cache=self.nucleation_cache[phase])
            state.dg[p] = nuc_data.chemical_driving_force
            state.g_crit[p] = nuc_data.g_crit
            state.r_crit[p] = nuc_data.r_crit
            state.r_nuc[p] = nuc_data.nuc_radius
            state.incubation[p] = compute_incubation(state.time, nuc_data.beta, nuc_data.Z)
            state.nuc_rate[p] = nuc_data.nuc_rate*state.incubation[p]

            if self.growth_rate[phase] is None:
                xeq = compute_interfacial_composition_equilibrium(self.therm, {}, self.matrix.phase, phase, conditions)
                for e, element in enumerate(self.solutes):
                    idx = self.therm.nonvacant_elements.index(element)
                    state.xeq_alpha[p,e] = xeq.x_alpha[idx]
                    state.xeq_beta[p,e] = xeq.x_beta[idx]
            else:
                for e, element in enumerate(self.solutes):
                    idx = self.sorted_solutes.index(element)
                    state.xeq_alpha[p,e] = self.growth_rate[phase].x_eq_alpha[idx]
                    state.xeq_beta[p,e] = self.growth_rate[phase].x_eq_beta[idx]

    def update_mass(self, state: PrecipitationState, prev_state: PrecipitationState):
        for p, phase in enumerate(self.phases):
            prec = self.precipitates[p]
            psd = state.psds[p]
            r = self.pbm_definition.get_r(psd)
            vol_factor = self.matrix.volume.vm / prec.volume.vm * prec.nucleation_site.volume_factor(prec.gamma, self.matrix.gb_energy)
            state.prec_density[p] = PSDState.moment(psd, 0)
            if state.prec_density[p] < self.constraints.min_nucleate_density:
                state.r_avg[p] = 0
                state.ar_avg[p] = 0
                state.fconc[p,:] = 0
                state.vol_frac[p] = 0
                continue
            state.r_avg[p] = PSDState.moment(psd, 1) / state.prec_density[p]
            state.ar_avg[p] = PSDState.moment(psd, 0, weights=prec.ar_function(r, prec.gamma)) / state.prec_density[p]
            state.vol_frac[p] = np.amin([vol_factor*PSDState.moment(psd, 3), 1])

            # compute fconc
            if prec.infinite_precipitate_diffusion:
                # go through PBM model since we need to get the composition at the center of the bins
                # for eulerian, we record composition at edge of bins so we average that
                # for lagrangian, we record composition at center so we use that directly
                comp_avg = 0.5*(self.psd_xbeta[p][:-1] + self.psd_xbeta[p][1:])
                for e in range(len(self.solutes)):
                    state.fconc[p,e] = vol_factor*PSDState.moment(psd, 3, weights=comp_avg[:,e])
            else:
                # go through PBM model since we need to consider either dn/dt for eulerian or dr/dt for lagrangian
                if prev_state is not None:
                    comp_avg = 0.5*(self.psd_xbeta[p][:-1] + self.psd_xbeta[p][1:])
                    for e in range(len(self.solutes)):
                        y = vol_factor*np.sum(r**3*(psd.psd - prev_state.psds[p].psd)*comp_avg)
                        state.fconc[p,e] += y

            # composition
            if np.sum(state.vol_frac) < 1:
                state.composition = (self.initial_composition_array - np.sum(state.fconc, axis=0)) / (1 - np.sum(state.vol_frac))
                state.composition[state.composition < 0] = self.constraints.min_composition

    def compute_dxdt(self, state: PrecipitationState) -> any:
        """
        From a state (defined by PSD) compute:
          - nucleation rate
          - growth rate

        We don't modify anything in the state since apply_dxdt and finalize should update
        all the state variables
        """
        dxdts = []
        for p, phase in enumerate(self.phases):
            r = self.pbm_definition.get_r(state.psds[p])
            ge = compute_gibbs_thompson_contribution(self.matrix, self.precipitates[p], r)
            conditions = {v.P: 101325, v.N: 1, v.T: self.temperature.compute_temperature(0), v.GE: 0}
            self.growth_rate[phase] = self.growth_rate_function(self.therm, conditions, self.matrix, self.precipitates[p], self.ref_element, r, ge, self.growth_rate_cache[phase])
            dxdt = self.pbm_definition.compute_dxdt(state.psds[p], self.growth_rate[phase].growth_rate, state.nuc_rate[p], state.nuc_radius[p])
            dxdts.append(dxdt)

            for e, element in enumerate(self.solutes):
                idx = self.sorted_solutes.index(element)
                self.psd_xalpha[p,e] = self.growth_rate[phase].x_alpha[idx]
                self.psd_xbeta[p,e] = self.growth_rate[phase].x_beta[idx]
                state.xeq_alpha[p,e] = self.growth_rate[phase].x_eq_alpha[idx]
                state.xeq_beta[p,e] = self.growth_rate[phase].x_eq_beta[idx]
        return dxdt

    def compute_max_dt(self, state: PrecipitationState, dxdt: any) -> float:
        """
        Contraints based off nucleation rate, radius and all that good stuff
        """
        dt = [f(self.prev_state, state, self.matrix, self.precipitates, self.prev_dt, self.max_dt) for f in self.constraint_functions]
        dt_pbm = [self.pbm_definition.compute_max_dt(state.psds[p], self.growth_rate[phase]) for p,phase in enumerate(self.phases)]
        return np.amin(np.concatenate([dt, dt_pbm]))

    def apply_dxdt(self, state: PrecipitationState, dxdt: any, dt: float):
        """
        Goes through each PSD and apply dxdt there
        Then we update the state variables
        """
        # update PSD
        # update average radius, volume fraction and matrix composition from PSD
        # update nucleation rate data from new composition (we need to do this here for multi-step iterators like RK4)
        prev_state = copy.deepcopy(state)
        for p, phase in enumerate(self.phases):
            self.pbm_definition.apply_dxdt(state.psds[p], dxdt[p], dt)
        self.update_mass(state, prev_state)
        self.update_nucleation(state)

    def progress_state(self, state, time):
        """Override for state saving"""
        self.prev_state = copy.deepcopy(state)
        self.prev_dt = time - state.time
        super().progress_state(state, time)
        self.update_mass(state, self.prev_state)
        self.update_nucleation(state)

    def finalize_iteration(self, state: PrecipitationState):
        """
        This will probably handle caches and stuff
        """
        for p, phase in enumerate(self.phases):
            if self.pbm_definition.finalize(state.psds[p]):
                self.nucleation_cache[phase] = {}
                self.growth_rate_cache[phase] = {}

