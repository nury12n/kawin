from typing import Self, Protocol
from dataclasses import dataclass
import copy

import numpy as np

from pycalphad import variables as v

from kawin.constants import AVOGADROS_NUMBER
from kawin.state_process import ModelState, DifferentialEquationProcess
from kawin.thermo.thermodynamics import Thermodynamics
from kawin.thermo.interfacial_composition import InterfacialCompositionFunction, compute_interfacial_composition_equilibrium
from kawin.precipitation.nucleation_rate import NucleationRateFunction, create_compute_steady_state_nucleation, compute_incubation
from kawin.precipitation.ostwald_ripening import GrowthRateFunction, create_compute_growth_rate_binary, compute_growth_rate_curvature, GrowthRateOutput
from kawin.precipitation.precipitation_parameters import MatrixParameters, PrecipitateParameters, IsothermalTemperature, PrecipitationModelTemperature, compute_gibbs_thompson_contribution
from kawin.precipitation.population_balance import PSDState, EulerianPBM
from kawin.precipitation.parameters.nucleation import NucleationDescription, DislocationDescription, BulkDescription, GrainBoundaryDescription, GrainCornerDescription, GrainEdgeDescription, NucleationSites

@dataclass
class PrecipitationState(ModelState):
    composition: np.array
    xeq_alpha: np.ndarray
    xeq_beta: np.ndarray
    dg: np.array          # volumetric driving force (J/m3) (TODO: should we also record chemical dg?)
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

@dataclass
class Constraints:
    min_radius = 3e-10
    max_non_isothermal_dt = 1
    min_composition = 0
    min_nucleate_density = 1e-10

    # attempt to aggressively scale time step
    proposed_dt_scale = 100

class TimeConstraintFunction(Protocol):
    def __call__(
            self, prev_state: PrecipitationState, curr_state: PrecipitationState,
            matrix: MatrixParameters, precipitates: list[PrecipitateParameters],
            prev_dt: float, max_dt: float):
        ...

class NucleationRateConstraint(TimeConstraintFunction):
    def __init__(self, min_nucleation_rate=1e-5, max_nucleation_rate_change=0.5):
        self.min_nucleation_rate = min_nucleation_rate
        self.max_nucleation_rate_change = max_nucleation_rate_change

    def __call__(
            self, prev_state: PrecipitationState, curr_state: PrecipitationState,
            matrix: MatrixParameters, precipitates: list[PrecipitateParameters],
            prev_dt: float, max_dt: float):
        dt = max_dt
        if prev_state is not None:
            for p in range(len(precipitates)):
                nuc_curr = curr_state.nuc_rate[p]
                nuc_prev = prev_state.nuc_rate[p]
                if nuc_curr > self.min_nucleation_rate and nuc_prev > self.min_nucleation_rate and nuc_prev != nuc_curr:
                    dt = np.amin([dt, self.max_nucleation_rate_change*prev_dt/np.abs(np.log10(nuc_prev/nuc_curr))])
        else:
            for p in range(len(precipitates)):
                if curr_state.nuc_rate[p]*dt > 1/self.min_nucleation_rate:
                    dt = np.amin([dt, 1/self.min_nucleation_rate/state.nuc_rate[p]])
        return dt

class CriticalRadiusConstraint(TimeConstraintFunction):
    def __init__(self, max_rcrit_change=0.5):
        self.max_rcrit_change = max_rcrit_change

    def __call__(
            self, prev_state: PrecipitationState, curr_state: PrecipitationState,
            matrix: MatrixParameters, precipitates: list[PrecipitateParameters],
            prev_dt: float, max_dt: float):
        if prev_state is None: return max_dt
        dt = max_dt
        for p in range(len(precipitates)):
            rc_prev = prev_state.r_crit[p]
            rc_curr = curr_state.r_crit[p]
            dg_curr = curr_state.g_crit[p]
            if rc_curr != 0 and rc_curr-rc_prev != 0 and dg_curr > 0:
                dt = np.amin([dt, self.max_rcrit_change*prev_dt/np.abs((rc_curr-rc_prev)/rc_prev)])
        return dt

@dataclass
class StrainEnergyCacheData:
    #gamma: float
    r: np.array
    ar: np.array
    ge: np.array

class PrecipitationModel(DifferentialEquationProcess[PrecipitationState]):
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

        # matrix and precipitate parameters
        self.matrix = matrix
        if isinstance(precipitates, PrecipitateParameters):
            precipitates = [precipitates]
        self.precipitates = precipitates
        self.phases = [p.phase for p in self.precipitates]
        self.therm = thermodynamics

        self.ref_element = list(set(self.therm.nonvacant_elements) - set(self.matrix.solutes))[0]
        self.solutes = self.matrix.solutes
        self.sorted_solutes = sorted(self.solutes)

        self.initial_composition = initial_composition
        self.initial_composition_array = np.array([self.initial_composition[e] for e in self.solutes])
        self.temperature = temperature
        if np.isscalar(temperature):
            self.temperature = IsothermalTemperature(temperature)

        # for non-isothermal, we don't want to constantly update the temperature
        # so we let the temperature sit at a fixed value until the current temperature changes by
        # a fixed amount
        self.lag_temperature = self.temperature.compute_temperature(0)
        self.max_delta_temperature = 5

        self.pbm_definition = EulerianPBM(1e-10, 1e-9, 150, 100, 200, 1, 1e-3)
        self.nucleation_cache = {phase: {} for phase in self.phases}
        self.growth_rate_cache = {phase: {} for phase in self.phases}

        if nucleation_rate_function is None:
            self.nucleation_rate_function = create_compute_steady_state_nucleation()
        else:
            self.nucleation_rate_function = nucleation_rate_function

        if growth_rate_function is None:
            self.growth_rate_function: GrowthRateFunction = compute_growth_rate_curvature if len(self.solutes) > 1 else create_compute_growth_rate_binary({v.X(self.solutes[0]): (0, 1, 0.1)})
        else:
            self.growth_rate_function = growth_rate_function

        self.constraints = Constraints()
        self.constraint_functions: list[TimeConstraintFunction] = [
            NucleationRateConstraint(), CriticalRadiusConstraint()
        ]

        self.prev_state = None
        self.prev_dt = None
        self.curr_dt = 1e-1
        self.growth_rate: dict[str,GrowthRateOutput] = {phase: None for phase in self.phases}
        self.strain_energy_cache: dict[str,StrainEnergyCacheData] = {phase: None for phase in self.phases}

    def setup_initial_state_data(self, state: PrecipitationState) -> PrecipitationState:
        """
        Everything initializes with a 0 array in the intended shape (phases,) (solutes,) or (phases,solutes)
        In the record, this becomes (N,phases), (N,solutes) or (N,phases,solutes)

        TODO: how do we inject pre-initialized particle size distributions? Does that get
              passed into the constructor?
        """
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

        # setup initial composition
        state.composition = self.initial_composition_array

        state.psds = [self.pbm_definition.initialize_state() for _ in self.phases]

        # Compute initial values
        self.update_mass(state) # handles preset PSD data
        self.update_nucleation(state)
        return state

    def pidx(self, phase):
        return self.phases.index(phase)

    def eidx(self, element):
        return self.solutes.index(element)

    def get_conditions(self, state: PrecipitationState) -> dict[v.StateVariable,float]:
        conditions = {v.P: 101325, v.N: 1, v.T: self.temperature.compute_temperature(state.time), v.GE: 0}
        for e, element in enumerate(self.solutes):
            conditions[v.X(element)] = state.composition[e]
        return conditions

    def invalidate_cache(self, phase: str):
        self.nucleation_cache[phase] = {}
        self.growth_rate_cache[phase] = {}
        self.strain_energy_cache[phase] = None

    def _precipitate_strain_energy_cache(self, state: PrecipitationState, phase: str):
        if self.strain_energy_cache[phase] is None:
            p = self.pidx(phase)
            r = self.pbm_definition.get_r(state.psds[p])
            ar = self.precipitates[p].ar_function(self.pbm_definition.get_r(state.psds[p]), self.precipitates[p].gamma)
            ge = compute_gibbs_thompson_contribution(self.matrix, self.precipitates[p], r, ar)
            self.strain_energy_cache[phase] = StrainEnergyCacheData(copy.deepcopy(r), copy.deepcopy(ar), copy.deepcopy(ge))
        return self.strain_energy_cache[phase]

    def _precipitate_aspect_ratio(self, r, state: PrecipitationState, phase: str):
        cache = self._precipitate_strain_energy_cache(state, phase)
        return np.interp(r, cache.r, cache.ar)

    def _precipitate_strain_energy(self, r, state: PrecipitationState, phase: str):
        cache = self._precipitate_strain_energy_cache(state, phase)
        return np.interp(r, cache.r, cache.ge)

    def compute_growth_rate(self, state: PrecipitationState, phase: str):
        p = self.pidx(phase)
        conditions = self.get_conditions(state)
        r = self.pbm_definition.get_r(state.psds[p])
        ge = self._precipitate_strain_energy(r, state, phase)
        self.growth_rate[phase] = self.growth_rate_function(self.therm, conditions, self.matrix.phase, self.precipitates[p].phase, self.ref_element, r, ge, self.growth_rate_cache[phase])

    def update_nucleation(self, state: PrecipitationState):
        conditions = self.get_conditions(state)
        for p, phase in enumerate(self.phases):
            nuc_data = self.nucleation_rate_function(self.therm, conditions, self.matrix, self.precipitates[p], cache=self.nucleation_cache[phase])
            state.dg[p] = nuc_data.volumetric_driving_force
            state.g_crit[p] = nuc_data.g_crit
            state.r_crit[p] = nuc_data.r_crit
            state.r_nuc[p] = nuc_data.nucleation_radius
            state.incubation[p] = compute_incubation(state.time, nuc_data.beta, nuc_data.Z)
            state.nuc_rate[p] = nuc_data.nucleation_rate*state.incubation[p]*self.nucleation_sites(state, self.precipitates[p])

            if self.growth_rate[phase] is None:
                self.compute_growth_rate(state, phase)
            for e, element in enumerate(self.solutes):
                idx = self.sorted_solutes.index(element)
                state.xeq_alpha[p,e] = self.growth_rate[phase].x_eq_alpha[idx] if len(self.solutes) > 1 else self.growth_rate[phase].x_eq_alpha
                state.xeq_beta[p,e] = self.growth_rate[phase].x_eq_beta[idx] if len(self.solutes) > 1 else self.growth_rate[phase].x_eq_beta

    def nucleation_sites(self, state: PrecipitationState, prec: PrecipitateParameters):
        sites = np.sum([4*np.pi*state.psds[self.pidx(phase)].moment(2)*(AVOGADROS_NUMBER/self.precipitates[self.pidx(phase)].volume.vm)**(2/3) for phase in prec.parent_phases])
        sites += prec.nucleation_site.nucleation_sites(self.matrix.nucleation_sites, self.matrix.volume.vm)

        order = prec.nucleation_site.dims
        filled = np.sum([state.psds[self.pidx(p.phase)].moment(order) for p in self.precipitates if type(p.nucleation_site) is type(prec.nucleation_site)])
        filled *= prec.nucleation_site.site_removal(prec.gamma, self.matrix.gb_energy)
        if order > 0: filled *= (AVOGADROS_NUMBER/self.matrix.volume.vm)**(order/3)
        sites -= filled
        return np.amax([sites, 0])

    def update_mass(self, state: PrecipitationState, prev_state: PrecipitationState=None):
        for p, phase in enumerate(self.phases):
            prec = self.precipitates[p]
            psd = state.psds[p]
            vol_factor = self.matrix.volume.vm / prec.volume.vm * prec.nucleation_site.volume_factor(prec.gamma, self.matrix.gb_energy)
            state.prec_density[p] = psd.moment(0)
            if state.prec_density[p] < self.constraints.min_nucleate_density:
                state.r_avg[p] = 0
                state.ar_avg[p] = 0
                state.fconc[p,:] = 0
                state.vol_frac[p] = 0
                continue
            state.r_avg[p] = psd.moment(1) / state.prec_density[p]
            state.ar_avg[p] = psd.moment(0, weights=self._precipitate_aspect_ratio(psd.sizes, state, phase)) / state.prec_density[p]
            state.vol_frac[p] = np.amin([vol_factor*psd.moment(3), 1])

            # compute fconc
            # TODO: these are both hard-coded assuming eulerian
            if prec.infinite_precipitate_diffusion:
                # go through PBM model since we need to get the composition at the center of the bins
                # for eulerian, we record composition at edge of bins so we average that
                # for lagrangian, we record composition at center so we use that directly
                comp_avg = 0.5*(self.growth_rate[phase].x_beta[:-1] + self.growth_rate[phase].x_beta[1:])
                for e in range(len(self.solutes)):
                    idx = self.sorted_solutes.index(self.solutes[e])
                    state.fconc[p,e] = vol_factor*psd.moment(3, weights=comp_avg[:,idx] if len(self.solutes) > 1 else comp_avg)
            else:
                # go through PBM model since we need to consider either dn/dt for eulerian or dr/dt for lagrangian
                if prev_state is not None:
                    comp_avg = 0.5*(self.growth_rate[phase].x_beta[:-1] + self.growth_rate[phase].x_beta[1:])
                    for e in range(len(self.solutes)):
                        idx = self.sorted_solutes.index(self.solutes[e])
                        y = vol_factor*np.sum(psd.sizes**3*(psd.psd - prev_state.psds[p].psd)*(comp_avg[:,idx] if len(self.solutes) > 1 else comp_avg))
                        state.fconc[p,e] = prev_state.fconc[p,e] + y

            # composition
            if np.sum(state.vol_frac) < 1:
                state.composition = (self.initial_composition_array - np.sum(state.fconc, axis=0)) / (1 - np.sum(state.vol_frac))
                np.clip(state.composition, min=self.constraints.min_composition, out=state.composition)

    def compute_dxdt(self, state: PrecipitationState) -> any:
        """
        From a state (defined by PSD) compute:
          - nucleation rate
          - growth rate
        The only state change in PrecipitationModel is self.growth_rate and caches since
        we may need to re-use those calculations later
        """
        dxdts = []
        for p, phase in enumerate(self.phases):
            self.compute_growth_rate(state, phase)
            ar = self._precipitate_aspect_ratio(self.pbm_definition.get_r(state.psds[p]), state, phase)
            k = self.precipitates[p].shape.kinetic_factor(ar)
            dxdt = self.pbm_definition.compute_dxdt(state.psds[p], k*self.growth_rate[phase].growth_rate, state.nuc_rate[p], state.r_nuc[p])
            dxdts.append(dxdt)

            for e, element in enumerate(self.solutes):
                idx = self.sorted_solutes.index(element)
                state.xeq_alpha[p,e] = self.growth_rate[phase].x_eq_alpha[idx] if len(self.solutes) > 1 else self.growth_rate[phase].x_eq_alpha
                state.xeq_beta[p,e] = self.growth_rate[phase].x_eq_beta[idx] if len(self.solutes) > 1 else self.growth_rate[phase].x_eq_beta
        return dxdts

    def compute_max_dt(self, state: PrecipitationState, dxdt: any) -> float:
        """
        Attempt to scale dt, but constrain it by nucleation rate, crit radius and PBM
        """
        max_dt = self.constraints.proposed_dt_scale*self.curr_dt
        dt = [f(self.prev_state, state, self.matrix, self.precipitates, self.prev_dt, max_dt) for f in self.constraint_functions]
        dt_pbm = [self.pbm_definition.compute_max_dt(state.psds[p], dxdt[p]) for p,phase in enumerate(self.phases)]
        max_dt = np.amin(np.concatenate([dt, dt_pbm]))
        self.curr_dt = max_dt
        return self.curr_dt

    def apply_dxdt(self, state: PrecipitationState, dxdt: any, dt: float):
        prev_state = copy.deepcopy(state)
        # update particle size distribution
        for p, phase in enumerate(self.phases):
            self.pbm_definition.apply_dxdt(state.psds[p], dxdt[p], dt)
            state.psds[p].psd[state.psds[p].sizes < self.constraints.min_radius] = 0
            if self.growth_rate[phase].filter_indices is not None:
                idx = np.argmax(self.growth_rate[phase].filter_indices)
                state.psds[p].psd[:idx] = 0
        # recompute mass balance and new nucleation rate
        self.update_mass(state, prev_state)
        self.update_nucleation(state)

    def progress_state(self, state, time):
        """Override to copy the state before iteration"""
        self.prev_state = copy.deepcopy(state)
        self.prev_dt = time - state.time
        super().progress_state(state, time)
        self.update_mass(state, self.prev_state)
        self.update_nucleation(state)

    def finalize_iteration(self, state: PrecipitationState):
        for p, phase in enumerate(self.phases):
            if self.pbm_definition.finalize(state.psds[p]):
                # reset caches if pbm.finalizes changes the bins
                self.invalidate_cache(phase)

