# import numpy as np
# import matplotlib.pyplot as plt

# from kawin.plot_utils import _get_axis, _adjust_kwargs
# from kawin.precipitation.PrecipitationParameters import PrecipitateParameters
# from kawin.precipitation.PopulationBalance import PopulationBalanceModel, plotPDF, plotPSD, plotCDF
# from kawin.precipitation import PrecipitateBase, PrecipitateModel

from typing import Protocol
import copy

import numpy as np

from kawin.plot_utils import _get_axis, _adjust_kwargs
from kawin.state_process import Recorder
from kawin.precipitation.precipitation_parameters import PrecipitateParameters
from kawin.precipitation.kwn_model import PrecipitationState, PrecipitationModel

def _get_time_axis(time, units='s', bounds=None):
    '''
    Returns scaling factor, label and x-limits depending on units of time

    Parameters
    ----------
    timeUnits : str
        's' / 'sec' / 'seconds' - seconds
        'min' / 'minutes' - minutes
        'h' / 'hrs' / 'hours' - hours
    '''
    scale = 1
    label = 'Time (s)'
    if 'min' in units:
        scale = 1/60
        label = 'Time (min)'
    if 'h' in units:
        scale = 1/3600
        label = 'Time (hrs)'

    if bounds is None:
        bounds = [scale*1e-5*time[-1], scale*time[-1]]

    return scale, label, bounds

class TotalFunction(Protocol):
    def __call__(state: PrecipitationState, record: Recorder, model: PrecipitationModel, var: np.ndarray):
        ...

def _total_sum(state: PrecipitationState, record: Recorder, model: PrecipitationModel, var: np.ndarray):
    '''
    Total var is sum along phases
    '''
    return np.sum(var, axis=1)

def _total_average(state: PrecipitationState, record: Recorder, model: PrecipitationModel, var: np.ndarray):
    '''
    Total var is average along phases
    '''
    n = np.sum(state(record).prec_density, axis=1)
    n[n==0] = 1
    v = np.sum(var*state(record).prec_density, axis=1)
    return v/n

def _get_plot_list(curr_list, default_list):
    if curr_list is None:
        curr_list = default_list
    if isinstance(curr_list, str):
        curr_list = [curr_list]
    return curr_list

def _get_var_by_phases(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel, var: np.ndarray,
        phases, total_function: TotalFunction):
    '''
    Given the plot variable and list of phases (which may include 'total')
    return a list of y's and corresponding labels to plot
    '''
    phases = _get_plot_list(phases, model.phases)
    ys, labels = [], []
    for p in phases:
        if p.upper() == 'TOTAL' and total_function is not None:
            total_var = total_function(state, record, model, var)
            if total_var is not None:
                ys.append(total_var)
                labels.append(p)
        else:
            ys.append(var[:,model.pidx(p)])
            labels.append(p)
    return ys, labels

def _get_var_by_elements(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel, var: np.ndarray,
        elements):
    '''
    Given the plot variable and list of elements
    return a list of y's and corresponding labels to plot
    '''
    elements = _get_plot_list(elements, model.solutes)
    ys = []
    for e in elements:
        ys.append(var[:,model.eidx(e)])
    return ys, elements

def _plot_term(time, vars, labels, ylabel, time_units='s', ax=None, *args, **kwargs):
    '''
    Plot a variable from a precipitate model
    This will scale the x-axis to the desired time unit and apply labels when possible
    '''
    ax = _get_axis(ax)
    time_scale, time_label, bounds = _get_time_axis(time, time_units)
    for label, y in zip(labels, vars):
        plot_kwargs = _adjust_kwargs(label, {'label': label}, kwargs)
        ax.semilogx(time_scale*time, y, *args, **plot_kwargs)
    if len(labels) > 1:
        ax.legend()

    ax.set_xlabel(time_label)
    ax.set_xlim(bounds)
    ax.set_ylabel(ylabel)
    return ax

def plot_volume_fraction(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phases=None, time_units='s', ax=None,
        *args, **kwargs):
    var, phases = _get_var_by_phases(state, record, model, state(record).vol_frac, phases, _total_sum)
    ax = _plot_term(state(record).time, var, phases, r'Volume Fraction', time_units, ax=ax, *args, **kwargs)
    ax.set_ylim(bottom=0)
    return ax

def plot_critical_radius(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phases=None, time_units='s', ax=None,
        *args, **kwargs):
    var, phases = _get_var_by_phases(state, record, model, state(record).r_crit, phases, _total_average)
    ax = _plot_term(state(record).time, var, phases, r'Critical Radius ($m$)', time_units, ax=ax, *args, **kwargs)
    ax.set_ylim(bottom=0)
    return ax

def _radius_scale(precipitate: PrecipitateParameters, radius: str, r: np.ndarray):
    radius = radius.lower()
    if radius not in ['spherical', 'short', 'long']:
        raise ValueError("Radius must be \'spherical\', \'short\' or \'long\'")

    scale = 1
    if precipitate.nucleation_site.is_grain_boundary:
        scale = precipitate.nucleation_site.area_removal
    else:
        if radius != 'spherical':
            scale = 1 / precipitate.shape.eq_radius(precipitate.ar_function(r, precipitate.gamma))
            if radius == 'long':
                scale *= precipitate.ar_function(r, precipitate.gamma)
    return scale

def plot_average_radius(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phases=None, time_units='s', ax=None, radius='spherical',
        *args, **kwargs):
    # Convert average radius to equivalent spherical, short axis or long axis
    var = copy.deepcopy(state(record).r_avg)
    for p, phase in enumerate(model.phases):
        var[:,p] *= _radius_scale(model.precipitates[p], radius, var[:,p])

    var, phases = _get_var_by_phases(state, record, model, var, phases, _total_average)
    ax = _plot_term(state(record).time, var, phases, r'Average Radius($m$)', time_units, ax=ax, *args, **kwargs)
    ax.set_ylim(bottom=0)
    return ax

def plot_volume_average_radius(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phases=None, time_units='s', ax=None,
        *args, **kwargs):
    def _total_vol_average(state: PrecipitationState, record: Recorder, model: PrecipitationModel, var: np.ndarray):
        n = np.sum(state(record).prec_density, axis=1)
        v = np.sum(state(record).vol_frac, axis=1)
        indices = n > 0
        vol_avg = np.zeros(v.shape)
        vol_avg[indices] = np.cbrt(v[indices]/n[indices]/(4/3*np.pi))
        return vol_avg

    var = np.zeros(state(record).vol_frac.shape)
    indices = state(record).prec_density > 0
    var[indices] = np.cbrt(state(record).vol_frac[indices] / state(record).prec_density[indices] / (4/3*np.pi))
    var, phases = _get_var_by_phases(state, record, model, var, phases, _total_vol_average)
    ax = _plot_term(state(record).time, var, phases, r'Volume Average Radius($m$)', time_units, ax=ax, *args, **kwargs)
    ax.set_ylim(bottom=0)
    return ax

def plot_aspect_ratio(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phases=None, time_units='s', ax=None,
        *args, **kwargs):
    var, phases = _get_var_by_phases(state, record, model, state(record).ar_avg, phases, _total_average)
    ax = _plot_term(state(record).time, var, phases, r'Aspect Ratio', time_units, ax=ax, *args, **kwargs)
    ax.set_ylim(bottom=1)
    return ax

def plot_driving_force(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phases=None, time_units='s', ax=None,
        *args, **kwargs):
    var, phases = _get_var_by_phases(state, record, model, state(record).dg, phases, _total_average)
    ax = _plot_term(state(record).time, var, phases, r'Driving Force ($J/m^3$)', time_units, ax=ax, *args, **kwargs)
    return ax

def plot_nucleation_rate(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phases=None, time_units='s', ax=None,
        *args, **kwargs):
    var, phases = _get_var_by_phases(state, record, model, state(record).nuc_rate, phases, _total_average)
    ax = _plot_term(state(record).time, var, phases, r'Nucleation Rate (#$/m^3-s$)', time_units, ax=ax, *args, **kwargs)
    ax.set_ylim(bottom=0)
    return ax

def plot_precipitate_density(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phases=None, time_units='s', ax=None,
        *args, **kwargs):
    var, phases = _get_var_by_phases(state, record, model, state(record).prec_density, phases, _total_average)
    ax = _plot_term(state(record).time, var, phases, r'Precipitate Density (#$/m^3$)', time_units, ax=ax, *args, **kwargs)
    ax.set_ylim(bottom=0)
    return ax

def plot_composition(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        elements=None, time_units='s', ax=None,
        *args, **kwargs):
    var, elements = _get_var_by_elements(state, record, model, state(record).composition, elements)
    ax = _plot_term(state(record).time, var, elements, r'Composition (at.)', time_units, ax=ax, *args, **kwargs)
    return ax

def plot_eq_matrix_composition(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phase, elements=None, time_units='s', ax=None,
        *args, **kwargs):
    p = model.pidx(phase)
    var, elements = _get_var_by_elements(state, record, model, state(record).xeq_alpha[:,p,:], elements)
    ax = _plot_term(state(record).time, var, elements, r'Eq. Matrix Composition (at.)', time_units, ax=ax, *args, **kwargs)
    return ax

def plot_eq_precipitate_composition(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phase, elements=None, time_units='s', ax=None,
        *args, **kwargs):
    p = model.pidx(phase)
    var, elements = _get_var_by_elements(state, record, model, state(record).xeq_beta[:,p,:], elements)
    ax = _plot_term(state(record).time, var, elements, r'Eq. Precipitate Composition (at.)', time_units, ax=ax, *args, **kwargs)
    return ax

def plot_eq_volume_fraction(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phases=None, time_units='s', ax=None,
        *args, **kwargs):
    # Since phase fraction is calculated in respect to the tie-line, it is the same for each element
    # Thus only a single element is needed
    num = state(record).composition[0,0] - state(record).xeq_alpha[:,:,0]
    den = state(record).xeq_beta[:,:,0] - state(record).xeq_alpha[:,:,0]
    num[den == 0] = 0
    den[den == 0] = 1
    var = num / den
    var, phases = _get_var_by_phases(model, var, phases, None)
    ax = _plot_term(state(record).time, vars, phases, 'Eq. Volume Fraction', time_units, ax=ax, *args, **kwargs)
    return ax

def plot_supersaturation(
        state: PrecipitationState, record: Recorder, model: PrecipitationModel,
        phases=None, time_units='s', ax=None,
        *args, **kwargs):
    # Since supersaturation is calculated in respect to the tie-line, it is the same for each element
    # Thus only a single element is needed
    num = state(record).composition[:,0][:,np.newaxis] - state(record).xeq_alpha[:,:,0]
    den = state(record).xeq_beta[:,:,0] - state(record).xeq_alpha[:,:,0]
    num[den == 0] = 0
    den[den == 0] = 1
    var = num / den
    var, phases = _get_var_by_phases(model, var, phases, None)
    ax = _plot_term(state(record).time, vars, phases, 'Supersaturation', time_units, ax=ax, *args, **kwargs)
    return ax

def _plot_pbm(
        state: PrecipitationState, model: PrecipitationModel, var_func,
        phases=None, radius='spherical', ax=None, *args, **kwargs):
    ax = _get_axis(ax)
    phases = _get_plot_list(phases, model.phases)
    for p, phase in enumerate(phases):
        psd = state.psds[p]
        scale = _radius_scale(model.precipitates[p], radius, psd.sizes)
        ax.plot(scale*psd.sizes, var_func(psd), *args, **kwargs)
        ax.set_xlim([psd.sizes[0] if psd.sizes[0]<0.01*psd.sizes[-1] else None, psd.sizes[-1]])
        ax.set_xlabel('Radius (m)')
    return ax

def plot_size_distribution(
        state: PrecipitationState, model: PrecipitationModel,
        phases=None, radius='spherical', ax=None, *args, **kwargs):
    ax =_plot_pbm(state, model, lambda pbm: pbm.psd, phases, radius, ax, *args, **kwargs)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(r'Frequency (#$/m^3$)')
    return ax

def plot_distribution_density(
        state: PrecipitationState, model: PrecipitationModel,
        phases=None, radius='spherical', ax=None, *args, **kwargs):
    ax =_plot_pbm(state, model, lambda pbm: pbm.distribution_density, phases, radius, ax, *args, **kwargs)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(r'Distribution Density (#$/m^4$)')
    return ax

def plot_cumulative_distribution(
        state: PrecipitationState, model: PrecipitationModel,
        phases=None, radius='spherical', ax=None, *args, **kwargs):
    ax =_plot_pbm(state, model, lambda pbm: pbm.cdf(), phases, radius, ax, *args, **kwargs)
    ax.set_ylim([0, 1])
    ax.set_ylabel(r'Cumulative Frequency')
    return ax

# def plotVolumeFraction(model: PrecipitateBase, timeUnits='s', phases=None, ax = None, *args, **kwargs):
#     '''
#     Plots volume fraction vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#         If 'total' is in phase list, then sum of f_v will be used
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     ys, phases = _get_ys_phases(model, model.data.volFrac, phases, totalFunc=_total_sum)
#     return _plot_term(model, ys, phases, r'Volume Fraction', timeUnits, ax=ax, yBottom=0, *args, **kwargs)

# def plotCriticalRadius(model: PrecipitateBase, timeUnits='s', phases=None, ax = None, *args, **kwargs):
#     '''
#     Plots critical radius vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#         If 'total' is in phase list, then average of R_crit will be used
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     ys, phases = _get_ys_phases(model, model.data.Rcrit, phases, totalFunc=_total_average)
#     return _plot_term(model, ys, phases, r'Critical Radius ($m$)', timeUnits, ax=ax, yBottom=0, *args, **kwargs)

# def plotAverageRadius(model: PrecipitateBase, timeUnits='s', phases=None, radius='spherical', ax = None, *args, **kwargs):
#     '''
#     Plots average radius vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#         If 'total' is in phase list, then average of R_avg will be used
#     radius: str (optional)
#         For non-spherical precipitates, the average radius can be transformed to:
#             'spherical' - equivalent spherical radius (default)
#             'short' - short axis
#             'long' - long axis
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     # Convert average radius to equivalent spherical, short axis or long axis
#     plotVar = model.data.Ravg
#     for p in range(len(model.phases)):
#         plotVar[:,p] *= _radius_scale(model.precipitates[p], radius, plotVar[:,p])

#     ys, phases = _get_ys_phases(model, plotVar, phases, totalFunc=_total_average)
#     return _plot_term(model, ys, phases, r'Average Radius ($m$)', timeUnits, ax=ax, yBottom=0, *args, **kwargs)

# def plotVolumeAverageRadius(model: PrecipitateBase, timeUnits='s', phases=None, ax = None, *args, **kwargs):
#     '''
#     Plots volume averaged radius vs time on a semilog plot
#         R_v = cbrt(f_v / (4/3 pi N_v)

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#         If 'total' is in phase list, then average will be cbrt(sum(f_v) / sum(N_v) / (4/3 pi))
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     plotVariable = np.zeros(model.data.volFrac.shape)
#     indices = model.data.precipitateDensity > 0
#     plotVariable[indices] = np.cbrt(model.data.volFrac[indices] / model.data.precipitateDensity[indices] / (4/3*np.pi))
#     ys, phases = _get_ys_phases(model, plotVariable, phases, totalFunc=_total_vol_average)
#     return _plot_term(model, ys, phases, r'Volume Average Radius ($m$)', timeUnits, ax=ax, yBottom=0, *args, **kwargs)

# def plotAspectRatio(model: PrecipitateBase, timeUnits='s', phases=None, ax = None, *args, **kwargs):
#     '''
#     Plots precipitate aspect ratio vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#         If 'total' is in phase list, then average of AR will be used
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     ys, phases = _get_ys_phases(model, model.data.ARavg, phases, totalFunc=_total_average)
#     return _plot_term(model, ys, phases, r'Aspect Ratio', timeUnits, ax=ax, yBottom=1, *args, **kwargs)

# def plotDrivingForce(model: PrecipitateBase, timeUnits='s', phases=None, ax = None, *args, **kwargs):
#     '''
#     Plots driving force vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#         'total' is not supported for driving forces
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     ys, phases = _get_ys_phases(model, model.data.drivingForce, phases, totalFunc=_total_none)
#     return _plot_term(model, ys, phases, r'Driving Force ($J/m^3$)', timeUnits, ax=ax, yBottom=None)

# def plotNucleationRate(model: PrecipitateBase, timeUnits='s', phases=None, ax = None, *args, **kwargs):
#     '''
#     Plots nucleation rate vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#         If 'total' is in phase list, then sum of dN/dt will be used
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     ys, phases = _get_ys_phases(model, model.data.nucRate, phases, totalFunc=_total_sum)
#     return _plot_term(model, ys, phases, r'Nucleation Rate (#$/m^3-s$)', timeUnits, ax=ax, yBottom=0, *args, **kwargs)

# def plotPrecipitateDensity(model: PrecipitateBase, timeUnits='s', phases=None, ax = None, *args, **kwargs):
#     '''
#     Plots precipitate density vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#         If 'total' is in phase list, then sum of N will be used
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     ys, phases = _get_ys_phases(model, model.data.precipitateDensity, phases, totalFunc=_total_sum)
#     return _plot_term(model, ys, phases, r'Precipitate Density (#$/m^3$)', timeUnits, ax=ax, yBottom=0, *args, **kwargs)

# def plotTemperature(model: PrecipitateBase, timeUnits='s', ax = None, *args, **kwargs):
#     '''
#     Plots temperature vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     return _plot_term(model, [model.data.temperature], ['Temperature'], 'Temperature (K)', timeUnits, ax=ax, *args, **kwargs)

# def plotComposition(model: PrecipitateBase, timeUnits='s', elements=None, ax = None, *args, **kwargs):
#     '''
#     Plots composition vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     elements: str | list[str] (optional)
#         If None, then model elements will be used
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     ys, elements = _get_ys_elements(model, model.data.composition, elements)
#     return _plot_term(model, ys, elements, 'Composition (at.)', timeUnits, ax=ax, *args, **kwargs)

# def plotEqMatrixComposition(model: PrecipitateBase, timeUnits='s', elements=None, phase=None, ax = None, *args, **kwargs):
#     '''
#     Plots equilibrium matrix composition vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     elements: str | list[str] (optional)
#         If None, then model elements will be used
#     phase: str (optional)
#         Precipitate phase that matrix is in equilibrium with
#         If None, first phase will be used
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     index = model.phaseIndex(phase)
#     ys, elements = _get_ys_elements(model, model.data.xEqAlpha[:,index,:], elements)
#     return _plot_term(model, ys, elements, r'Eq. Composition $\alpha$ (at.)', timeUnits, ax=ax, *args, **kwargs)

# def plotEqPrecipitateComposition(model: PrecipitateBase, timeUnits='s', elements=None, phase=None, ax = None, *args, **kwargs):
#     '''
#     Plots equilibrium precipitate composition vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     elements: str | list[str] (optional)
#         If None, then model elements will be used
#     phase: str (optional)
#         Precipitate phase that matrix is in equilibrium with
#         If None, first phase will be used
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     index = model.phaseIndex(phase)
#     ys, elements = _get_ys_elements(model, model.data.xEqBeta[:,index,:], elements)
#     return _plot_term(model, ys, elements, r'Eq. Composition $\beta$ (at.)', timeUnits, ax=ax, *args, **kwargs)

# def plotEqVolumeFraction(model: PrecipitateBase, timeUnits='s', phases=None, ax = None, *args, **kwargs):
#     '''
#     Plots equilibrium volume fraction vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     #Since supersaturation is calculated in respect to the tie-line, it is the same for each element
#     #Thus only a single element is needed
#     num = model.data.composition[0,0] - model.data.xEqAlpha[:,:,0]
#     den = model.data.xEqBeta[:,:,0] - model.data.xEqAlpha[:,:,0]
#     num[den == 0] = 0
#     den[den == 0] = 1
#     plotVariable = num / den
#     ys, phases = _get_ys_phases(model, plotVariable, phases, totalFunc=_total_none)
#     return _plot_term(model, ys, phases, 'Eq. Volume Fraction', timeUnits, ax=ax, *args, **kwargs)

# def plotSupersaturation(model: PrecipitateBase, timeUnits='s', phases=None, ax = None, *args, **kwargs):
#     '''
#     Plots supersaturation vs time on a semilog plot

#     Parameters
#     ----------
#     model: PrecipitateBase
#     timeUnits: str
#         ['s', 'min', 'hr']
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     #Since supersaturation is calculated in respect to the tie-line, it is the same for each element
#     #Thus only a single element is needed
#     num = model.data.composition[:,0][:,np.newaxis] - model.data.xEqAlpha[:,:,0]
#     den = model.data.xEqBeta[:,:,0] - model.data.xEqAlpha[:,:,0]
#     num[den == 0] = 0
#     den[den == 0] = 1
#     plotVariable = num / den
#     ys, phases = _get_ys_phases(model, plotVariable, phases, totalFunc=_total_none)
#     return _plot_term(model, ys, phases, 'Eq. Volume Fraction', timeUnits, ax=ax, *args, **kwargs)

# def plotSizeDistribution(model: PrecipitateModel, phases=None, radius='spherical', fill=False, ax=None, *args, **kwargs):
#     '''
#     Plots final particle size distribution (N vs r)

#     Parameters
#     ----------
#     model: PrecipitateBase
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#         'total' not supported for equilibrium volume fraction
#     radius: str (optional)
#         For non-spherical precipitates, the average radius can be transformed to:
#             'spherical' - equivalent spherical radius (default)
#             'short' - short axis
#             'long' - long axis
#     fill: bool (optional)
#         If True, will fill between the PSD curve and y=0
#         Defaults to False
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     ax = _get_axis(ax)
#     phases = _get_plot_list(phases, model.phases)
#     for p in phases:
#         pbm = model.getPBM(p)
#         scale = _radius_scale(model.precipitates[model.phaseIndex(p)], radius, pbm.PSDsize)
#         plotPSD(pbm, scale=scale, fill=fill, ax=ax, *args, **kwargs)
#     return ax

# def plotDistributionDensity(model: PrecipitateModel, phases=None, radius='spherical', fill=False, ax=None, *args, **kwargs):
#     '''
#     Plots final particle size distribution density (N/R) vs R

#     Parameters
#     ----------
#     model: PrecipitateBase
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#         'total' not supported for equilibrium volume fraction
#     radius: str (optional)
#         For non-spherical precipitates, the average radius can be transformed to:
#             'spherical' - equivalent spherical radius (default)
#             'short' - short axis
#             'long' - long axis
#     fill: bool (optional)
#         If True, will fill between the PSD curve and y=0
#         Defaults to False
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     ax = _get_axis(ax)
#     phases = _get_plot_list(phases, model.phases)
#     for p in phases:
#         pbm = model.getPBM(p)
#         scale = _radius_scale(model.precipitates[model.phaseIndex(p)], radius, pbm.PSDsize)
#         plotPDF(pbm, scale=scale, fill=fill, ax=ax, *args, **kwargs)
#     return ax

# def plotCumulativeDistribution(model: PrecipitateModel, phases=None, radius='spherical', order=1, ax=None, *args, **kwargs):
#     '''
#     Plots cumulative density functio of particle size distribution

#     Parameters
#     ----------
#     model: PrecipitateBase
#     phases: str | list[str] (optional)
#         If None, then model phases will be used
#         'total' not supported for equilibrium volume fraction
#     radius: str (optional)
#         For non-spherical precipitates, the average radius can be transformed to:
#             'spherical' - equivalent spherical radius (default)
#             'short' - short axis
#             'long' - long axis
#     order: int (optional)
#         Moment of PSD to plot CDF in
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     Returns
#     -------
#     Matplotlib Axis
#     '''
#     ax = _get_axis(ax)
#     phases = _get_plot_list(phases, model.phases)
#     for p in phases:
#         pbm = model.getPBM(p)
#         scale = _radius_scale(model.precipitates[model.phaseIndex(p)], radius, pbm.PSDsize)
#         plotCDF(pbm, scale=scale, order=order, ax=ax, *args, **kwargs)
#     return ax

# def plotPrecipitateResults(model: PrecipitateModel, term, ax=None, *args, **kwargs):
#     '''
#     General function to plot precipitate results

#     Parameters
#     ----------
#     model: PrecipitateBase
#     term: str
#         Term to plot. Options are:
#             'volume fraction'
#             'critical radius'
#             'volume average radius' - average radius given volume fraction and precipitate density
#             'aspect ratio' - average aspect ratio vs time
#             'driving force'
#             'nucleation rate'
#             'precipitate density'
#             'temperature'
#             'composition'
#             'eq comp alpha' - equilibrium composition of matrix phase
#             'eq comp beta' - equilibrium composition of precipitate phase
#             'supersaturation'
#             'eq volume fraction' - equilibrium volume fraction of precipitate phase
#             'psd' - particle size distribution
#             'pdf' - particle size distribution density
#             'cdf' - particle cumulative size distribution
#     ax: matplotlib Axis (optional)
#         If None, then ax will be generated

#     '''
#     plotFunctions = {
#         'volume fraction': plotVolumeFraction,
#         'critical radius': plotCriticalRadius,
#         'average radius': plotAverageRadius,
#         'volume average radius': plotVolumeAverageRadius,
#         'aspect ratio': plotAspectRatio,
#         'driving force': plotDrivingForce,
#         'nucleation rate': plotNucleationRate,
#         'precipitate density': plotPrecipitateDensity,
#         'temperature': plotTemperature,
#         'composition': plotComposition,
#         'eq comp alpha': plotEqMatrixComposition,
#         'eq comp beta': plotEqPrecipitateComposition,
#         'supersaturation': plotSupersaturation,
#         'eq volume fraction': plotEqVolumeFraction,
#         'psd': plotSizeDistribution,
#         'pdf': plotDistributionDensity,
#         'cdf': plotCumulativeDistribution
#     }
#     if term.lower() not in plotFunctions:
#         functionList = ', '.join(list(plotFunctions.keys()))
#         raise ValueError(f'term must be one of the following: [{functionList}]')
#     return plotFunctions[term.lower()](model, ax=ax, *args, **kwargs)