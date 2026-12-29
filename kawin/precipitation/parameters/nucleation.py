'''
Factors for nucleation on bulk/dislocations (homogenous)
or grain boundaries/edges/corners (heterogenous)

Heterogenous nucleation affects precipitation in two ways
    Modifies the critical nucleation barrier (precipitate property)
    Modifies the number of nucleation sites (matrix property)

Changes to the nucleation barrier is taken from P.J. Clemm, J.C. Fisher,
"The influence of grain boundaries on the nucleation of secondary phases"
Acta Metallurgica 3 (1955) 70
doi:10.1016/0001-6160(55)90014-6

Changes to the number of nucleation sites is taken from 2024b TC-Prisma user guide
    Density is defined as amount of n-d space / volume (length^d / length^3)
    Where d is the dimension of the site type: dislocations (1d), area (2d), edges (1d), corners (0d)
    To get total nucleation sites, we assume the n-d space is 1 atom thick, and multiply by
    the number of atoms / dimension (N_A / V_m)^(d/3)
'''
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import wraps

import numpy as np

from kawin.constants import AVOGADROS_NUMBER

def vectorize_gb_factors(func):
    @wraps(func)
    def wrapper(self, gamma, gb_energy):
        f = lambda gamma: func(self, gamma, gb_energy)
        return np.squeeze(np.vectorize(f, otypes=[np.float32])(gamma))
    return wrapper

class NucleationDescription(ABC):
    dims: int

    @abstractmethod
    def gb_removal(self, gamma: float, gb_energy: float = 0.3):
        """Factor to multiply by r^2 to get area of GB removal of precipitate"""
        pass

    @abstractmethod
    def area_factor(self, gamma: float, gb_energy: float = 0.3):
        """Factor to multply by r^2 to get surface area of precipitate"""
        pass

    @abstractmethod
    def volume_factor(self, gamma: float, gb_energy: float = 0.3):
        """Factor to multiply by r^3 to get volume of precipitate"""
        pass

    @abstractmethod
    def area_removal(self, gamma: float, gb_energy: float = 0.3):
        """Factor to multiply by r to get radius of eliminated GB area"""
        pass

    @abstractmethod
    def nucleation_sites(self, nuc_sites: NucleationSites, vm: float):
        """Base number of nucleation sites"""
        pass

    @abstractmethod
    def site_removal(self, gamma: float, gb_energy: float = 0.3):
        """Factor to multiply by r^dims to get number of sites removed by a precipitate"""
        pass

    @property
    @abstractmethod
    def is_grain_boundary(self):
        pass

    @staticmethod
    def compute_gbk(gamma: float, gb_energy: float = 0.3) -> float:
        if gamma == 0:
            return np.inf
        return gb_energy / (2*gamma)

class BulkDescription(NucleationDescription):
    dims: int = 0

    @vectorize_gb_factors
    def gb_removal(self, gamma: float, gb_energy: float = 0.3):
        return 0

    @vectorize_gb_factors
    def area_factor(self, gamma: float, gb_energy: float = 0.3):
        return 4*np.pi

    @vectorize_gb_factors
    def volume_factor(self, gamma: float, gb_energy: float = 0.3):
        return 4*np.pi/3

    @vectorize_gb_factors
    def area_removal(self, gamma: float, gb_energy: float = 0.3):
        return 1

    def nucleation_sites(self, nuc_sites: NucleationSites, vm: float):
        return nuc_sites.bulk_n0

    @vectorize_gb_factors
    def site_removal(self, gamma: float, gb_energy: float = 0.3):
        return 1

    @property
    def is_grain_boundary(self):
        return False

class DislocationDescription(BulkDescription):
    dims: int = 1

    def nucleation_sites(self, nuc_sites: NucleationSites, vm: float):
        return NucleationSites.dislocation_n0(nuc_sites.dislocation_density, vm)

    @vectorize_gb_factors
    def site_removal(self, gamma: float, gb_energy: float = 0.3):
        """Sites removed by diameter = 2*r"""
        return 2

class GrainDescriptionBase(NucleationDescription):
    @vectorize_gb_factors
    def area_removal(self, gamma: float, gb_energy: float = 0.3):
        return np.sqrt(self.gb_removal(gamma, gb_energy)/np.pi)

    @property
    @abstractmethod
    def max_ratio(self):
        pass

    @property
    def is_grain_boundary(self):
        return True

class GrainBoundaryDescription(GrainDescriptionBase):
    dims: int = 2

    @property
    def max_ratio(self):
        return 1

    @vectorize_gb_factors
    def gb_removal(self, gamma: float, gb_energy: float = 0.3):
        gbk = self.compute_gbk(gamma, gb_energy)
        if gbk > self.max_ratio:
            return np.nan
        return np.pi*(1-gbk**2)

    @vectorize_gb_factors
    def area_factor(self, gamma: float, gb_energy: float = 0.3):
        gbk = self.compute_gbk(gamma, gb_energy)
        if gbk > self.max_ratio:
            return np.nan
        return 4*np.pi*(1-gbk)

    @vectorize_gb_factors
    def volume_factor(self, gamma: float, gb_energy: float = 0.3):
        gbk = self.compute_gbk(gamma, gb_energy)
        if gbk > self.max_ratio:
            return np.nan
        return (2*np.pi/3)*(2 - 3*gbk + gbk**3)

    def nucleation_sites(self, nuc_sites: NucleationSites, vm: float):
        return NucleationSites.gb_area_n0(nuc_sites.grain_size, nuc_sites.grain_aspect_ratio, vm)

    @vectorize_gb_factors
    def site_removal(self, gamma: float, gb_energy: float = 0.3):
        return self.gb_removal(gamma, gb_energy)

class GrainEdgeDescription(GrainDescriptionBase):
    dims: int = 1

    @property
    def max_ratio(self):
        return np.sqrt(3)/2

    def alpha(self, gbk):
        return np.arcsin(1/(2*np.sqrt(1-gbk**2)))

    def beta(self, gbk):
        return np.arccos(gbk/np.sqrt(3*(1-gbk**2)))

    @vectorize_gb_factors
    def gb_removal(self, gamma: float, gb_energy: float = 0.3):
        gbk = self.compute_gbk(gamma, gb_energy)
        if gbk > self.max_ratio:
            return np.nan
        beta = self.beta(gbk)
        return 3*beta*(1-gbk**2) - gbk*np.sqrt(3-4*gbk**2)

    @vectorize_gb_factors
    def area_factor(self, gamma: float, gb_energy: float = 0.3):
        gbk = self.compute_gbk(gamma, gb_energy)
        if gbk > self.max_ratio:
            return np.nan
        alpha = self.alpha(gbk)
        beta = self.beta(gbk)
        return 12*(np.pi/2 - alpha - gbk*beta)

    @vectorize_gb_factors
    def volume_factor(self, gamma: float, gb_energy: float = 0.3):
        gbk = self.compute_gbk(gamma, gb_energy)
        if gbk > self.max_ratio:
            return np.nan
        alpha = self.alpha(gbk)
        beta = self.beta(gbk)
        return 2*(np.pi - 2*alpha + (gbk**2/3)*np.sqrt(3-4*gbk**2) - beta*gbk*(3-gbk**2))

    def nucleation_sites(self, nuc_sites: NucleationSites, vm: float):
        return NucleationSites.gb_edge_n0(nuc_sites.grain_size, nuc_sites.grain_aspect_ratio, vm)

    @vectorize_gb_factors
    def site_removal(self, gamma: float, gb_energy: float = 0.3):
        """2*r*sin(theta) = 2*r*sqrt(1-cos^2) = 2*r*sqrt(1-k^2)"""
        return 2*np.sqrt(1-self.compute_gbk(gamma, gb_energy)**2)

class GrainCornerDescription(GrainDescriptionBase):
    dims: int = 0

    @property
    def max_ratio(self):
        return np.sqrt(2/3)

    def K(self, gbk):
        return (4/3)*np.sqrt(3/2 - 2*gbk**2) - 2*gbk/3

    def phi(self, gbk):
        K = self.K(gbk)
        return np.arcsin(K/(2*np.sqrt(1-gbk**2)))

    def delta(self, gbk):
        K = self.K(gbk)
        return np.arccos((np.sqrt(2)-gbk*np.sqrt(3-K**2)) / (K*np.sqrt(1-gbk**2)))

    @vectorize_gb_factors
    def gb_removal(self, gamma: float, gb_energy: float = 0.3):
        gbk = self.compute_gbk(gamma, gb_energy)
        if gbk > self.max_ratio:
            return np.nan
        K = self.K(gbk)
        phi = self.phi(gbk)
        return 3*(2*phi*(1-gbk**2) - K*(np.sqrt(1-gbk**2-K**2/4) - K**2/np.sqrt(8)))

    @vectorize_gb_factors
    def area_factor(self, gamma: float, gb_energy: float = 0.3):
        gbk = self.compute_gbk(gamma, gb_energy)
        if gbk > self.max_ratio:
            return np.nan
        phi = self.phi(gbk)
        delta = self.delta(gbk)
        return 24*(np.pi/3 - gbk*phi - delta)

    @vectorize_gb_factors
    def volume_factor(self, gamma: float, gb_energy: float = 0.3):
        gbk = self.compute_gbk(gamma, gb_energy)
        if gbk > self.max_ratio:
            return np.nan
        K = self.K(gbk)
        phi = self.phi(gbk)
        delta = self.delta(gbk)
        return 2*(4*(np.pi/3-delta) + gbk*K*(np.sqrt(1-gbk**2-K**2/4) - K**2/np.sqrt(8)) - 2*gbk*phi*(3-gbk**2))

    def nucleation_sites(self, nuc_sites: NucleationSites, vm: float):
        return NucleationSites.gb_corner_n0(nuc_sites.grain_size, nuc_sites.grain_aspect_ratio, vm)

    @vectorize_gb_factors
    def site_removal(self, gamma: float, gb_energy: float = 0.3):
        return 1

def nucleation_rcrit(nuc_desc: NucleationDescription, dg: float, gamma: float, gb_energy: float = 0.3) -> float:
    """
    Note: gb is volumetric driving force (J/m3), not chemical driving force (J/mol)
    Critical radius of nucleation
    This is only really needed for GB nucleation since bulk and dislocation nucleation
    should account for the shape factors

    R* = (2/3) *(b*\gamma_{\alpha \alpha} - a*\gamma_{\alpha \beta}) / (c*dg)

    Should reduce to 2*gamma/dg for spherical case (a=0, b=4*pi, c=4*pi/3)
    """
    a = nuc_desc.gb_removal(gamma, gb_energy)
    b = nuc_desc.area_factor(gamma, gb_energy)
    c = nuc_desc.volume_factor(gamma, gb_energy)
    return 2/3 * (b*gamma - a*gb_energy) / (c*dg)

def nucleation_gcrit(nuc_desc: NucleationDescription, dg: float, gamma: float, gb_energy: float = 0.3) -> float:
    """
    Note: gb is volumetric driving force (J/m3), not chemical driving force (J/mol)
    Critical driving force for nucleation

    G* = 4/27 * (b*\gamma_{\alpha \alpha} - a*\gamma_{\alpha \beta}) / (c*dg)**2

    Should reduce to 16*pi/3*gamma**3/dg**2 for spherical case (a=0, b=4*pi, c=4*pi/3)
    """
    a = nuc_desc.gb_removal(gamma, gb_energy)
    b = nuc_desc.area_factor(gamma, gb_energy)
    c = nuc_desc.volume_factor(gamma, gb_energy)
    return 4/27 * (b*gamma-a*gb_energy)**3 / (c*dg)**2

def nucleation_gcrit_from_rcrit(nuc_desc: NucleationDescription, dg: float, rcrit: float, gamma: float, gb_energy: float = 0.3) -> float:
    """
    Note: gb is volumetric driving force (J/m3), not chemical driving force (J/mol)
    Gcrit computed in terms of rcrit. This is for cases where we place limits on rcrit so we
    cannot compute Gcrit directly
    G* = -R*^2 * (b*\gamma_{\alpha \alpha} - a*\gamma_{\alpha \beta} + c*dg*(R*))

    Should reduce to 4*pi*(R*)^2 * (gamma - dg*(R*)/3) for spherical case (a=0, b=4*pi, c=4*pi/3)
    """
    a = nuc_desc.gb_removal(gamma, gb_energy)
    b = nuc_desc.area_factor(gamma, gb_energy)
    c = nuc_desc.volume_factor(gamma, gb_energy)
    return rcrit**2 * (b*gamma - a*gb_energy - c*dg*rcrit)

@dataclass
class NucleationSites:
    bulk_n0: float = 1e30
    dislocation_density: float = 5e12
    grain_size: float = 100e-6
    grain_aspect_ratio: float = 1

    @staticmethod
    def site_density(vm: float, dims: int):
        return np.power(AVOGADROS_NUMBER/vm, dims/3)

    @staticmethod
    def bulk_n0_from_lattice_sites(vm: float):
        return NucleationSites.site_density(vm, 3)

    @staticmethod
    def bulk_n0_from_composition(x0: float, vm: float):
        return np.amin(x0)*NucleationSites.site_density(vm, 3)

    @staticmethod
    def dislocation_n0(dislocation_density: float, vm: float):
        return dislocation_density*NucleationSites.site_density(vm, 1)

    @staticmethod
    def gb_area_density(radius: float, aspect_ratio: float):
        rho = (6*np.sqrt(1+2*aspect_ratio**2) + 1 + 2*aspect_ratio)
        rho /= (4*aspect_ratio*radius)
        return rho

    @staticmethod
    def gb_area_n0(radius: float, aspect_ratio: float, vm: float):
        rho = NucleationSites.gb_area_density(radius, aspect_ratio)
        return rho*NucleationSites.site_density(vm, 2)

    @staticmethod
    def gb_edge_density(radius: float, aspect_ratio: float):
        rho = 2*(np.sqrt(2) + 2*np.sqrt(1+aspect_ratio**2))
        rho /= (aspect_ratio*radius**2)
        return rho

    @staticmethod
    def gb_edge_n0(radius: float, aspect_ratio: float, vm: float):
        rho = NucleationSites.gb_edge_density(radius, aspect_ratio)
        return rho*NucleationSites.site_density(vm, 1)

    @staticmethod
    def gb_corner_density(radius: float, aspect_ratio: float):
        return 12/(aspect_ratio*radius**3)

    @staticmethod
    def gb_corner_n0(radius: float, aspect_ratio: float, vm: float):
        return NucleationSites.gb_corner_density(radius, aspect_ratio)