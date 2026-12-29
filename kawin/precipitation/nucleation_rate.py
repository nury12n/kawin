from typing import Protocol, NamedTuple
from collections import namedtuple
import functools

import numpy as np

from pycalphad import variables as v

from kawin.constants import AVOGADROS_NUMBER, BOLTZMANN_CONSTANT
from kawin.thermo.thermodynamics import Thermodynamics, enumerate_conditions, squeeze_named_tuple, squeeze_np_array
from kawin.thermo.diffusivity import TracerDiffusivityFunction, compute_tracer_diffusivity
from kawin.thermo.driving_force import DrivingForceFunction, DrivingForceOutput, compute_driving_force_tangent
from kawin.thermo.interfacial_composition import InterfacialCompositionFunction, InterfacialCompositionOutput, compute_interfacial_composition_equilibrium
from kawin.precipitation.precipitation_parameters import MatrixParameters, PrecipitateParameters
from kawin.precipitation.ostwald_ripening import compute_curvature, CurvatureOutput
from kawin.precipitation.parameters.nucleation import nucleation_rcrit, nucleation_gcrit_from_rcrit

class VolumeDrivingForce(NamedTuple):
    dg_vol: float
    dg_chem: float
    x_beta: np.array

class NucleationBarrier(NamedTuple):
    r_crit: float
    g_crit: float

class NucleationData(NamedTuple):
    chemical_driving_force: float       # driving force in J/mol
    volumetric_driving_force: float     # driving force in J/m3
    g_crit: float                       # height of nucleation barrier
    r_crit: float                       # critical radius at nucleation barrier
    nucleation_radius: float            # slight positive offset from r_crit for nucleates to growth
    nucleation_rate: float              # steady state nucleation rate (1/s). This is really the probability of nucleation for a given site
    precipitate_composition: np.array
    Z: float                            # Zeldovich factor
    beta: float                         # impingement rate


# TODO: protocol for nucleation rate
class NucleationRateFunction(Protocol):
    def __call__(
            self, therm: Thermodynamics, conditions: dict[v.StateVariable, float],
            mat: MatrixParameters, prec: PrecipitateParameters,
            cache: dict[str, any] = None,
            *args, **kwargs) -> NucleationData:
        ...

@enumerate_conditions(squeeze_named_tuple(VolumeDrivingForce))
def compute_volumetric_driving_force(
        therm: Thermodynamics,
        conditions: dict[v.StateVariable, float | list[float]],
        mat: MatrixParameters,
        prec: PrecipitateParameters,
        driving_force_function: DrivingForceFunction = compute_driving_force_tangent,
        aspect_ratio: float = 1,
        cache: dict[str, any] = None
        ):
    if cache is None:
        cache = {}
    output = driving_force_function(therm, conditions, mat.phase, prec.phase, cache=cache)
    dg_vol = output.driving_force / prec.volume.vm
    dg_vol -= prec.strain_energy.compute(mat.elastic_parameters, prec.shape.normal_radii(aspect_ratio))
    return VolumeDrivingForce(
        dg_vol = dg_vol,
        dg_chem = output.driving_force,
        x_beta = output.x_beta
    )

def compute_nucleation_barrier(
        volume_driving_force: VolumeDrivingForce, mat: MatrixParameters, prec: PrecipitateParameters,
        aspect_ratio: float = 1) -> NucleationBarrier:
    '''
    Critical Gibbs free energy and radius at the nucleation barrier
    For bulk and dislocation nucleation
        Rcrit = 2*f*gamma / dG  (where f is the thermodynamic correction factor from the precipitate shape)
        Gcrit = (4*pi/3)*gamma*Rcrit^2
    For grain boundary, edge or corner nucleation, critical G and R is computed to in NucleationBarrierParameters to account for grain boundary energy
    '''
    dg_vol = np.atleast_1d(volume_driving_force.dg_vol)
    indices = dg_vol > 0
    r_crit = np.zeros(dg_vol.shape)
    g_crit = np.zeros(dg_vol.shape)

    if not prec.nucleation_site.is_grain_boundary:
        r_crit_proposal = 2*prec.shape.thermo_factor(aspect_ratio)*prec.gamma / dg_vol[indices]
        r_crit[indices] = np.clip(r_crit_proposal, a_min=prec.r_min, a_max=None)
        g_crit[indices] = (4*np.pi/3) * prec.gamma * r_crit[indices]**2
    else:
        r_crit_proposal = nucleation_rcrit(prec.nucleation_site, dg_vol[indices], prec.gamma, mat.gb_energy)
        r_crit[indices] = np.clip(r_crit_proposal, a_min=prec.r_min, a_max=None)
        g_crit[indices] = nucleation_gcrit_from_rcrit(prec.nucleation_site, dg_vol[indices], r_crit[indices], prec.gamma, mat.gb_energy)
    r_crit[~indices] = np.nan
    g_crit[~indices] = np.nan
    return NucleationBarrier(
        r_crit=np.squeeze(r_crit),
        g_crit=np.squeeze(g_crit)
    )

def zeldovich(conditions: dict[v.StateVariable, float], r_crit: float, mat: MatrixParameters, prec: PrecipitateParameters) -> float:
    T = np.atleast_1d(conditions[v.T])
    r_crit = np.atleast_1d(r_crit)
    indices = np.isfinite(r_crit)
    z = np.zeros(r_crit.shape)
    z[~indices] = np.nan
    vol_factor = np.sqrt(3*prec.nucleation_site.volume_factor(prec.gamma, mat.gb_energy)/(4*np.pi))
    z[indices] = vol_factor*prec.volume.vm*np.sqrt(prec.gamma/(BOLTZMANN_CONSTANT*T[indices]))
    z[indices] /= (2*np.pi*AVOGADROS_NUMBER*r_crit[indices]**2)
    return z

class BetaFunction(Protocol):
    def __call__(
            self, therm: Thermodynamics, conditions: dict[v.StateVariable, float],
            r_crit: float, dg_vol: VolumeDrivingForce,
            mat: MatrixParameters, prec: PrecipitateParameters,
            cache: dict[str, any] = None, *args, **kwargs) -> float:
        ...

def beta_binary_simple(
        therm: Thermodynamics, conditions,
        r_crit: float, dg_vol: VolumeDrivingForce,
        mat: MatrixParameters, prec: PrecipitateParameters,
        cache: dict[v.StateVariable, any] = None,
        *args, **kwargs) -> float:
    cache = {} if cache is None else cache
    d_trace = compute_tracer_diffusivity(therm, conditions, mat.phase, cache)
    d = d_trace[therm.nonvacant_elements.index(mat.solutes[0])]
    x = conditions[v.X(mat.solutes[0])]
    beta = prec.nucleation_site.area_factor(prec.gamma, mat.gb_energy) * r_crit**2 * x * d / mat.volume.a**4
    return beta

def beta_binary_general_impl(
        interfacial_comp_function: InterfacialCompositionFunction,
        therm: Thermodynamics, conditions: dict[v.StateVariable, float],
        r_crit: float, dg_vol: VolumeDrivingForce,
        mat: MatrixParameters, prec: PrecipitateParameters,
        cache: dict[str, any] = None,
        x_eq: InterfacialCompositionOutput = None,
        *args, **kwargs) -> float:
    cache = {} if cache is None else cache
    if x_eq is None:
        x_eq = interfacial_comp_function(therm, conditions, mat.phase, prec.phase, *args, **kwargs)
    D = compute_tracer_diffusivity(therm, conditions, mat.phase, cache)
    idx = therm.nonvacant_elements.index(mat.solutes[0])
    diff = (x_eq.x_beta[idx] - x_eq.x_alpha[idx])**2
    D_factor = diff / (x_eq.x_alpha[0]*D[0]) + diff / (x_eq.x_alpha[1]*D[1])
    beta = prec.nucleation_site.area_factor(prec.gamma, mat.gb_energy)*r_crit**2*(1/D_factor) / mat.volume.a**4
    return beta

def create_beta_binary_general(
        interfacial_comp_function: InterfacialCompositionFunction = compute_interfacial_composition_equilibrium
        ) -> BetaFunction:
    return functools.partial(beta_binary_general_impl, interfacial_comp_function)

def beta_multi_impl(
        driving_force_function: DrivingForceFunction,
        therm: Thermodynamics, conditions: dict[v.StateVariable, float],
        r_crit: float, dg_vol: VolumeDrivingForce,
        mat: MatrixParameters, prec: PrecipitateParameters,
        cache: dict[str, any] = None,
        *args, **kwargs) -> float:
    ref_element = list(set(therm.nonvacant_elements) - set(mat.solutes))[0]
    dg = DrivingForceOutput(driving_force=dg_vol.dg_chem, x_beta=dg_vol.x_beta)
    curv = compute_curvature(therm, conditions, mat.phase, prec.phase, ref_element, cache, driving_force_output=dg, driving_force_func=driving_force_function, *args, **kwargs)
    return curv.beta*prec.nucleation_site.area_factor(prec.gamma, mat.gb_energy)*r_crit**2 / mat.volume.a**4

def create_beta_multi(
        driving_force_function: DrivingForceFunction = compute_driving_force_tangent
        ) -> BetaFunction:
    return functools.partial(beta_multi_impl, driving_force_function)

def compute_incubation_time(beta: float, z: float, theta: float = 2) -> float:
    beta = np.atleast_1d(beta)
    z = np.atleast_1d(z)
    tau = np.zeros(beta.shape)
    indices = np.isfinite(z)
    tau[~indices] = np.nan
    tau[indices] = 1/(theta*beta[indices]*z[indices]**2)
    return np.squeeze(tau)

def compute_incubation(time: float, beta: float, z: float, theta: float = 2) -> float:
    if time == 0: return 0
    tau = compute_incubation_time(beta, z, theta)
    return np.amin([np.exp(-tau/time), 1])

def compute_nucleation_rate(z: float, beta: float, g_crit: float, conditions: dict[v.StateVariable, float], tau: float, time: float = np.inf) -> float:
    incubation = np.amin([np.exp(-tau/time), 1])
    nuc_rate = z*beta*np.exp(-g_crit/(BOLTZMANN_CONSTANT*conditions[v.T]))*incubation
    return nuc_rate

def compute_nucleation_radius(conditions: dict[v.StateVariable, float], r_crit: float, prec: PrecipitateParameters) -> float:
    r_nuc = r_crit + 0.5*np.sqrt(BOLTZMANN_CONSTANT*conditions[v.T]/(np.pi*prec.gamma))
    return r_nuc

def steady_state_nucleation_impl(
        dg_func: DrivingForceFunction,
        beta_func: BetaFunction,
        aspect_ratio: float,
        therm: Thermodynamics,
        conditions: dict[v.StateVariable, float],
        mat: MatrixParameters,
        prec: PrecipitateParameters,
        cache: dict[str, any] = None,
        *args, **kwargs) -> NucleationData:
    if cache is None:
        cache = {}
    dg_vol = compute_volumetric_driving_force(therm, conditions, mat, prec, dg_func, aspect_ratio, cache)
    nuc_barrier = compute_nucleation_barrier(dg_vol, mat, prec, aspect_ratio)
    Z = zeldovich(conditions, nuc_barrier.r_crit, mat, prec)
    if beta_func is None:
        #beta_func = create_beta_binary_general() if therm.num_elements == 2 else create_beta_multi()
        beta_func = beta_binary_simple if therm.num_elements == 2 else create_beta_multi()
    beta = beta_func(therm, conditions, nuc_barrier.r_crit, dg_vol, mat, prec, cache, *args, **kwargs)
    nuc_rate = Z*beta*np.exp(-nuc_barrier.g_crit/(BOLTZMANN_CONSTANT*conditions[v.T]))
    nuc_radius = compute_nucleation_radius(conditions, nuc_barrier.r_crit, prec)
    return NucleationData(
        chemical_driving_force = dg_vol.dg_chem,
        volumetric_driving_force = dg_vol.dg_vol,
        g_crit = nuc_barrier.g_crit,
        r_crit = nuc_barrier.r_crit,
        nucleation_radius = nuc_radius,
        nucleation_rate = nuc_rate,
        precipitate_composition = dg_vol.x_beta,
        Z = Z,
        beta = beta
    )

def create_compute_steady_state_nucleation(
        dg_func: DrivingForceFunction = compute_driving_force_tangent,
        beta_func: BetaFunction = None,
        aspect_ratio: float = 1) -> NucleationRateFunction:
    func = functools.partial(steady_state_nucleation_impl, dg_func, beta_func, aspect_ratio)
    functools.update_wrapper(func, steady_state_nucleation_impl)
    return enumerate_conditions(squeeze_named_tuple(NucleationData))(func)