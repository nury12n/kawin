from __future__ import annotations
from collections import namedtuple
from typing import Self
import copy
from pathlib import Path
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields

import numpy as np
import matplotlib.pyplot as plt

from kawin.plot_utils import _get_axis, _adjust_kwargs

@dataclass
class PSDState (ABC):
    psd: np.array
    sizes: np.array

    def moment(self, order = 1, weights=None):
        if weights is None:
            return np.sum(self.psd*self.sizes**order)
        else:
            return np.sum(weights*self.psd*self.sizes**order)

    def cumulative_moment(self, order = 1, weights=None):
        if weights is None:
            return np.cumsum(self.psd*self.sizes**order)
        else:
            return np.cumsum(weights*self.psd*self.sizes**order)

    def cdf(self, order = 1, weights=None):
        return self.cumulative_moment(order, weights) / self.moment(order, weights)

    def zero_moment(self, weights=None):
        return self.moment(0, weights)

    def first_moment(self, weights=None):
        return self.moment(1, weights)

    def second_moment(self, weights=None):
        return self.moment(2, weights)

    def third_moment(self, weights=None):
        return self.moment(3, weights)

    @property
    @abstractmethod
    def distribution_density(self):
        pass

# Loosely follows a DifferentialEquationProcess,
# but we compute dxdt from an external process rather than the state by itself
# one of the goals here is that the KWN model should be agnostic to a Eulerian or Lagrangian implementation
# so ideally, in a multiphase system, we should allow for one phase to be handled by a Eulerian PBM
# and another be handled by a Lagrangian PBM (not that there would be any reason to do so)
class PBMModel(ABC):
    state_definition = None

    def initialize_state(self, state: PSDState = None):
        if state is None:
            state = self.state_definition(**{f.name: None for f in fields(self.state_definition)})
            self.setup_initial_state_data(state)
        return state

    @abstractmethod
    def setup_initial_state_data(self, state: PSDState) -> PSDState:
        ...

    @abstractmethod
    def get_r(self, state: PSDState):
        ...

    @abstractmethod
    def compute_dxdt(self, state: PSDState, drdt: any, nuc_rate: float, nuc_radius: float) -> any:
        ...

    @abstractmethod
    def compute_max_dt(self, state: PSDState, drdt: any, nuc_rate: float, nuc_radius: float) -> any:
        ...

    @abstractmethod
    def apply_dxdt(self, state: PSDState, dxdt: any, dt: float):
        ...

    @abstractmethod
    def finalize(self, state: PSDState) -> bool:
        """
        Returns True if the bin sizes change since this will tell the KWN
        model to recompute the compositions at the bin sizes/edges
        """
        ...

@dataclass
class EulerianPSDState (PSDState):
    edges: np.array

    @classmethod
    def from_distribution(cls, data, *args, **kwargs):
        psd, edges = np.histogram(data, *args, **kwargs)
        sizes = 0.5*(edges[:-1] + edges[1:])
        return cls(psd=np.astype(psd, np.float64), sizes=sizes, edges=edges)

    @classmethod
    def from_distribution_function(cls, function, N, cmin, cmax):
        edges = np.linspace(cmin, cmax, N+1)
        psd = function(edges)
        sizes = 0.5*(edges[:-1] + edges[1:])
        return cls(psd=np.astype(psd, np.float64), sizes=sizes, edges=edges)

    @property
    def distribution_density(self):
        return self.psd / (self.edges[1:] - self.edges[:-1])

class EulerianPBM (PBMModel):
    state_definition = EulerianPSDState

    GrowthRate = namedtuple(
        'GrowthRate',
        ['dxdt', 'drdt', 'nuc_rate', 'nuc_radius', 'flux']
        )

    def __init__(self, min_size=1e-10, max_size=1e-9, bins=150, min_bins=100, max_bins=200, min_value=1, max_dissolution=1e-3):
        self.min_size_orig = min_size
        self.max_size_orig = max_size
        self.bins = bins
        self.min_bins = min_bins
        self.max_bins = max_bins
        self.min_value = min_value
        self.max_dissolution = max_dissolution
        self.max_bin_ratio = 0.4
        self.adaptive = True

    def state_from_distribution(self, data, *args, **kwargs):
        if len(args) == 0 and len(kwargs) == 0:
            return self.state_definition.from_distribution(data, np.linspace(self.min_size_orig, self.max_size_orig, self.bins+1))
        else:
            return self.state_definition.from_distribution(data, *args, **kwargs)

    def setup_initial_state_data(self, state: EulerianPSDState) -> EulerianPSDState:
        state.psd = np.zeros(self.bins)
        state.edges = np.linspace(self.min_size_orig, self.max_size_orig, self.bins+1)
        state.sizes = 0.5*(state.edges[1:] + state.edges[:-1])
        return state

    def get_r(self, state: EulerianPSDState):
        return state.edges

    def compute_dxdt(self, state: EulerianPSDState, drdt: np.array, nuc_rate: float, nuc_radius: float) -> Self.GrowthRate:
        s = np.sign(drdt)
        s[s == -1] = 0
        dr = state.edges[1:] - state.edges[:-1]
        flux = np.zeros(len(state.psd)+1)

        # apply negative growth rate to f_i-1/2
        flux[:-1] += drdt[:-1]*state.psd*(1-s[:-1])/dr

        # apply positive growth rate to f_i+1/2
        flux[1:] += drdt[1:]*state.psd*s[1:]/dr

        dxdt = flux[:-1] - flux[1:]
        if nuc_radius > state.edges[0]:
            idx = np.argmax(state.edges > nuc_radius) - 1
            dxdt[idx] += nuc_rate
        else:
            dxdt[0] += nuc_rate

        return EulerianPBM.GrowthRate(
            dxdt=dxdt,
            drdt=drdt,
            flux=flux,
            nuc_rate=nuc_rate,
            nuc_radius=nuc_radius
        )

    def compute_max_dt(self, state: EulerianPSDState, growth_rate: Self.GrowthRate) -> float:
        # bin index such that below, we allow to dissolve. These bins will not be accounted for during the time step
        # reason for this is in the coarsening law, the growth rate grows largely negative below the critical radius
        # so we don't want large growth rates to limit the time step if it only affects a small fraction of the particles
        c = state.cumulative_moment(3)
        frac = self.max_dissolution * c[-1]
        idx = np.amax([np.argmax(c > frac), 0])

        filter = growth_rate.drdt[idx:-1][state.psd[idx:] > 0]
        dt = np.inf
        if len(filter) == 0:
            return dt
        else:
            max_drdt = np.amax(np.abs(filter))
            dt = np.amin([dt, self.max_bin_ratio*(state.edges[1]-state.edges[0])/max_drdt if max_drdt != 0 else np.inf])
        return dt

    def apply_dxdt(self, state: EulerianPSDState, growth_rate: Self.GrowthRate, dt: float):
        flux = growth_rate.flux
        idx_below = flux[:-1]*dt < -state.psd
        flux[:-1][idx_below] = -state.psd[idx_below]/dt
        idx_above = flux[1:]*dt > state.psd
        flux[1:][idx_above] = state.psd[idx_above]/dt

        dxdt = flux[:-1] - flux[1:]
        if growth_rate.nuc_radius > state.edges[0]:
            idx = np.argmax(state.edges > growth_rate.nuc_radius) - 1
            dxdt[idx] += growth_rate.nuc_rate
        else:
            dxdt[0] += growth_rate.nuc_rate
        state.psd += dxdt*dt
        state.psd[state.psd < self.min_value] = 0

    def finalize(self, state: EulerianPSDState) -> bool:
        return self.adjust_size_classes(state)

    def change_bins(self, state: EulerianPSDState, cmin: float, cmax: float, bins: int):
        vol_old = state.moment(3)
        rho = state.psd / (state.edges[1:] - state.edges[:-1])
        r_old = state.sizes
        state.edges = np.linspace(cmin, cmax, bins)
        state.sizes = 0.5*(state.edges[1:] + state.edges[:-1])
        state.psd = np.interp(state.sizes, r_old, rho)*(state.edges[1:] - state.edges[:-1])
        vol_new = state.moment(3)
        if vol_new != 0:
            state.psd *= vol_old / vol_new
        else:
            state.psd[:] = 0

    def add_size_classes(self, state: EulerianPSDState, bins: int):
        idx = len(state.psd)
        state.psd = np.append(state.psd, np.zeros(bins))
        state.edges = np.append(state.edges, np.zeros(bins))
        state.sizes = np.append(state.sizes, np.zeros(bins))
        max_edge = state.edges[idx] + (bins)*(state.edges[1] - state.edges[0])
        state.edges[idx:] = np.linspace(state.edges[idx], max_edge, bins+1)
        state.sizes[idx:] = 0.5*(state.edges[idx:-1]+state.edges[idx+1:])

    def adjust_size_classes(self, state: EulerianPSDState):
        change = False
        if state.psd[-1] > self.min_value:
            val = state.psd[-1]
            self.add_size_classes(state, int(self.bins/4))
            #print('add bins')
            change = True

        if self.adaptive:
            if len(state.psd) > self.max_bins:
                self.change_bins(state, state.edges[0], state.edges[-1], self.min_bins)
                #print('change bins')
                change = True

            if state.edges[-1] > 10*state.edges[0]:
                if any(state.psd > self.min_value) and np.amax(state.sizes[state.psd > self.min_value]) < state.sizes[int(self.min_bins/2)]:
                    self.change_bins(state, state.edges[0], np.amax(state.psd.edges[1:][state.psd > self.min_value]), self.max_bins)
                    #print('reduce bins')
                    change = True

        return change

@dataclass
class LagrangianPSDState (PSDState):
    @classmethod
    def from_distribution(cls, data, *args, **kwargs):
        psd, edges = np.histogram(data, *args, **kwargs)
        sizes = 0.5*(edges[:-1] + edges[1:])
        return cls(psd=np.astype(psd, np.float64), sizes=sizes)

    @classmethod
    def from_distribution_function(cls, function, N, cmin, cmax):
        edges = np.linspace(cmin, cmax, N+1)
        psd = function(edges)
        sizes = 0.5*(edges[:-1] + edges[1:])
        return cls(psd=np.astype(psd, np.float64), sizes=sizes)

    @property
    def distribution_density(self):
        r_half = np.zeros(len(self.psd)+1)
        r_half[1:-1] = 0.5*(self.sizes[1:] + self.sizes[:-1])
        r_half[0] = self.sizes[0] - (r_half[1] - self.sizes[0])
        r_half[-1] = self.sizes[-1] + (self.sizes[-1]-r_half[-2])
        return self.psd / (r_half[1:] - r_half[:-1])

class LagrangianPBM (PBMModel):
    state_definition = LagrangianPSDState

    GrowthRate = namedtuple(
        'GrowthRate',
        ['drdt', 'nuc_rate', 'nuc_radius']
        )

    def __init__(self, max_dissolution=1e-3):
        self.max_dissolution = max_dissolution

    def state_from_distribution(self, data, *args, **kwargs):
        return self.state_definition.from_distribution(data, *args, **kwargs)

    def setup_initial_state_data(self, state: LagrangianPSDState) -> LagrangianPSDState:
        state.psd = np.zeros(0)
        state.sizes = np.zeros(0)
        return state

    def get_r(self, state: LagrangianPSDState):
        return state.sizes

    def compute_dxdt(self, state: LagrangianPSDState, drdt: np.array, nuc_rate: float, nuc_radius: float) -> Self.GrowthRate:
        return LagrangianPBM.GrowthRate(
            drdt=drdt,
            nuc_rate=nuc_rate,
            nuc_radius=nuc_radius,
        )

    def compute_max_dt(self, state: LagrangianPSDState, growth_rate: Self.GrowthRate) -> float:
        dt = np.inf
        if growth_rate.nuc_rate != 0:
            dt = 1
        if len(state.psd) == 0:
            return dt

        # bin index such that below, we allow to dissolve. These bins will not be accounted for during the time step
        # reason for this is in the coarsening law, the growth rate grows largely negative below the critical radius
        # so we don't want large growth rates to limit the time step if it only affects a small fraction of the particles
        c = state.cumulative_moment(3)
        frac = self.max_dissolution * c[-1]
        idx = np.amax([np.argmax(c > frac) - 1, 0])

        dr = state.sizes[1:] - state.sizes[:-1]
        if idx == 0 and growth_rate.drdt[0] < 0:
            dt = np.amin([dt, -growth_rate.drdt[0]/state.sizes[0]])
        indices = growth_rate.drdt[idx:][1:] < 0
        if any(indices):
            dt = np.amin([dt, np.amin(-growth_rate.drdt[idx:][1:][indices]/dr[idx:][indices])])
        indices = growth_rate.drdt[:-1] > 0
        if any(indices):
            dt = np.amin([dt, np.amin([growth_rate.drdt[:-1][indices]/dr[indices]])])
        return dt

    def apply_dxdt(self, state: LagrangianPSDState, growth_rate: Self.GrowthRate, dt: float):
        state.sizes += growth_rate.drdt*dt
        if growth_rate.nuc_rate != 0:
            state.psd = np.append(state.psd, [growth_rate.nuc_rate*dt])
            state.sizes = np.append(state.sizes, [growth_rate.nuc_radius])
        indices = np.argsort(state.sizes)
        state.psd = state.psd[indices]
        state.sizes = state.sizes[indices]
        indices = state.sizes > 0
        state.psd = state.psd[indices]
        state.sizes = state.sizes[indices]

    def finalize(self, state: LagrangianPSDState) -> bool:
        return True