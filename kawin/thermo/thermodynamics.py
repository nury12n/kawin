import copy
from typing import Protocol, NamedTuple
from functools import wraps

import numpy as np
from tinydb import where

from pycalphad import Workspace, Model, Database, calculate, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.minimizer import local_equilibrium as pycalphad_local_equilibrium
from pycalphad.core.utils import extract_parameters, get_state_variables
from pycalphad.core.solver import Solver, SolverResult

import kawin.thermo.mobility as mob_funcs

setattr(v, 'GE', v.IndependentPotential('GE'))

class ExtraFreeEnergyType(v.IndependentPotential):
    implementation_units = 'joules'
    display_units = 'joules'
    display_name = 'Extra Gibbs Free Energy'

    def __init__(self):
        super().__init__('GE')

    def __reduce__(self):
        return self.__class__, ()

class ExtraGibbsModel(Model):
    """
    Subclass of pycalphad Model with extra variable GE
        GE represents any extra contribution to the Gibbs free energy
        such as the Gibbs-Thomson contribution
    Model.ast is per mole-formula, GE is an extra energy per mole-atoms
    """
    energy = GM = property(lambda self: self.ast/self._site_ratio_normalization + v.GE)
    formulaenergy = G = property(lambda self: self.ast + v.GE * self._site_ratio_normalization)
    orderingContribution = OCM = property(lambda self: (self.ast - self.ast.xreplace(self.disordering_substitutions)) / self._site_ratio_normalization)

class EquilibriumCS(NamedTuple):
    chemical_potentials: list[float]
    cs_matrix: CompositionSet  # matrix composition set
    cs_prec: CompositionSet    # precipitate composition set

class TDependentFunction(Protocol):
    def __call__(self, T: float) -> float:
        ...

class Thermodynamics:
    g_offset: int = 1 #Small value to add to precipitate phase for when order/disorder models are used
    state_variables: list[v.StateVariable] = sorted(get_state_variables(conds=[v.GE, v.N, v.P, v.T]), key=str)

    def __init__(
            self,
            dbf: Database | str,
            elements: list[str],
            matrix: str | list[str],
            precipitates: str | list[str] = [],
            parameters: list[str] | dict[str, float] = {},
            **kwargs
            ):
        # database
        if isinstance(dbf, str):
            dbf = Database(dbf)
        self.dbf: Database = dbf

        # elements
        self.elements: list[str] = sorted(elements)
        self.nonvacant_elements: list[str] = sorted(set(self.elements) - {'VA'})
        self.num_elements: int = len(self.nonvacant_elements)
        self.sort_indices: list[int] = np.argsort(np.argsort(self.nonvacant_elements))

        # phases
        if isinstance(matrix, str):  # check if a single phase was passed as a string instead of a list of phases.
            matrix = [matrix]
        if isinstance(precipitates, str):
            precipitates = [precipitates]
        self.matrix: list[float] = matrix
        self.precipitates: list[float] = precipitates
        self.phases: list[float] = list(self.matrix) + list(self.precipitates)

        # parameters
        if isinstance(parameters, list):
            parameters = {p: 0 for p in parameters}
        self.parameters: dict[str, float] = parameters

        # models, callables and phase record factories
        # TODO: is there a better way to initialize these variables
        self.is_ordered_phase = {p: False for p in precipitates}
        outputs = _build_thermo_models(self.dbf, self.elements, self.matrix, self.precipitates, self.state_variables, self.is_ordered_phase, self.parameters)
        self.models: dict[str, Model] = outputs['models']
        self.phase_record_factory: PhaseRecordFactory = outputs['phase_record_factory']

        outputs = _build_mobility_models(self.dbf, self.elements, self.phases, self.state_variables, self.phase_record_factory, self.parameters)
        self.mobility_models: dict[str, mob_funcs.MobilityModel] = outputs['mobility_models']
        self.mobility_callables: dict[str, dict[str, callable]] = outputs['mobility_callables']
        self.diffusivity_callables: dict[str, dict[str, callable]] = outputs['diffusivity_callables']
        self.mobility_phase_record_factory: PhaseRecordFactory = outputs['mobility_phase_record_factory']

        # extra parameters for equilibrium
        self.sampling_pdens: int = kwargs.get('sampling_pdens', 2000)      # Sampling density for driving force sampling method
        self.pdens: int = kwargs.get('pdens', 500)                # Sampling density for equilibrium
        self.local_pdens: int = kwargs.get('local_pdens', 10)           # Sampling density for local equilibrium

        # modifiers to mobility models
        # TODO: mobility_correction should be per phase, not per element
        self.mobility_correction: dict[str, float] = kwargs.get('mobility_correction', {})   # scale to increase/decrease mobility (proxy for quenched-in vacancies)
        self.vacancy_poor_interstitial_sublattice: dict[str, bool] = kwargs.get('vacancy_poor_interstitial_sublattice', {}) # removes assumption that interstitial sublattice is mostly vacant

    def update_parameters(self, parameters: dict[str, float]):
        """
        Update parameter dictionary with new values

        Parameters
        ----------
        parameters : dict {str : float}
            Dictionary of parameters
            NOTE: this does not have to be the full list and can also have other parameters in it
                Only the parameters that are stored upon initialization will be changed
        """
        for pm in parameters:
            if pm in self.parameters:
                self.parameters[pm] = parameters[pm]

        param_keys, param_values = extract_parameters(self.parameters)
        for p in self.phases:
            self.phase_record_factory[p].parameters[:] = np.asarray(param_values, dtype=np.float64)
            if p in self.mobility_models:
                self.mobility_phase_record_factory[p].parameters[:] = np.asarray(param_values, dtype=np.float64)

    def _generate_T_dependent_function(self, func: TDependentFunction):
        index = self.state_variables.index(v.T)
        return lambda dof: func(dof[index])

    def set_mobility(self, func: TDependentFunction, phase: str, element: str = None):
        if element is None:
            self.mobility_callables[phase] = {e: self._generate_T_dependent_function(func) for e in self.nonvacant_elements}
        else:
            self.mobility_callables[phase][element] = self._generate_T_dependent_function(func)

    def set_diffusivity(self, func: TDependentFunction, phase: str, element: str = None):
        if element is None:
            self.diffusivity_callables[phase] = {e: self._generate_T_dependent_function(func) for e in self.nonvacant_elements}
        else:
            self.diffusivity_callables[phase][element] = self._generate_T_dependent_function(func)

class ThermodynamicFunction(Protocol):
    """
    Base protocol for a thermodynamic function, must always take in Thermodynamics and a set of conditions
    This is used to standardize calls through pycalphad so we can enumerate conditions
    """
    def __call__(
            self, therm: Thermodynamics, conditions: dict[v.StateVariable, float | list[float]],
            *args, **kwargs) -> any:
        ...

def enumerate_conditions(squeeze_function = lambda x: x):
    """
    Decorator to loop through pycalphad conditions and return outputs as list

    Parameters
    ----------
    squeeze_func: callable
        Takes in a list of inputs and converts them to a pretty list
    """
    def decorator(func: ThermodynamicFunction):
        @wraps(func)
        def wrapper(therm: Thermodynamics, conditions: dict[v.StateVariable, float | list[float]], *args, **kwargs):
            conds, num_conds = _process_conditions(conditions)
            results = [func(therm, {key: value[i] for key, value in conds.items()}, *args, **kwargs) for i in range(num_conds)]
            return squeeze_function(results)
        return wrapper
    return decorator

"""
Helper functions to squeeze an output
"""
def squeeze_np_array(x): return np.squeeze(x)

def squeeze_tuple(num_items):
    return lambda outputs: tuple(np.squeeze([o[i] for o in outputs]) for i in range(num_items))

def squeeze_named_tuple(obj: NamedTuple):
    return lambda outputs: obj(*[np.squeeze([getattr(o,f) for o in outputs]) for f in obj._fields])


def two_phase_cache_id(matrix_phase, prec_phase):
    return f'cs_eq_{matrix_phase}_{prec_phase}'

def _get_phase(phases: list[str], phase: str=None) -> str:
    """
    Fallback function to grab first phase from list if not supplied
    """
    return phases[0] if phase is None else phase

def _process_conditions(conditions: dict[v.StateVariable, float | list[float]]) -> tuple[dict[v.StateVariable, list[float]], int]:
    """
    Adjusts conditions to have all the same lengths
    Note: we do not support broadcasting
    """
    conds = {key: value for key, value in conditions.items()}
    conds.setdefault(v.GE, 0)
    conds.setdefault(v.N, 1)
    conds.setdefault(v.P, 101325)
    max_size = 1
    for key in conds:
        conds[key] = np.atleast_1d(conds[key])
        if len(conds[key].shape) > 1:
            raise ValueError("Conditions must be scalar to 1D array")
        if len(conds[key]) > 1:
            if max_size == 1 or max_size == len(conds[key]):
                max_size = len(conds[key])
            else:
                raise ValueError("Broadcasting conditions is not supported, all arrays must be the same length")
    for key in conds:
        if max_size > 1 and len(conds[key]) == 1:
            conds[key] = conds[key][0]*np.ones(max_size)
    return conds, max_size

def _full_comp_from_conditions(conditions: dict[v.StateVariable, float], elements: list[str]) -> np.array:
    """
    Creates composition vector from pycalphad conditions. Composition vector will be in the same order as elements
    """
    vals = np.array([conditions.get(v.X(e), 0) for e in sorted(elements)], dtype=np.float64)
    vals[vals == 0] = np.sum(vals)
    return vals

def local_equilibrium(
        dbf: Database, comps: list[str], phases: list[str], conds: dict[v.StateVariable, float],
        models: dict[str, Model], phase_record_factory: PhaseRecordFactory,
        composition_sets: list[CompositionSet]=None, pdens: int=10
        ) -> tuple[SolverResult, list[CompositionSet]]:
    '''
    Local equilibrium calculation

    Global eq samples all possible phase space to acheive a global minimization
    Local eq will minimize using the supplied composition sets as the starting points
      In addition, this function specifically forces 1 composition set per phase

    This method allows the user to get the free energy at the specified composition
    ignoring possible miscibility gaps

    Parameters
    ----------
    dbf: Database
    comps: list[str]
        List of elements to consider
    phases: list[str]
        List of phases to consider
    conds: dict[v.StateVariable, float]
        Dictionary of conditions (v.N needs to be included)
    models: dict[str, Model]
    phase_record_factory : PhaseRecordFactory
    composition_sets: list[CompositionSet] (optional)
        If None, then composition sets will be determined through sampling
    pdens: int (optional)
        Sampling density when composition sets are not supplied

    Returns
    -------
    pycalphad Equilibrium (convergence, chemical potentials and stable composition sets), and the list of composition
    sets, which keeps only the stable composition sets
    '''
    # Broadcasting conditions not supported
    #cur_conds = {str(k): float(v) for k, v in conds.items()}
    cur_conds = {k: np.squeeze(v) for k, v in conds.items()}

    # State variables are in alphabetical order
    state_variables = np.array([cur_conds.get(sv, 0) for sv in phase_record_factory.state_variables], dtype=np.float64)
    if composition_sets is None:
        # Note: filter_phases() not called, so all specified phases must be valid
        composition_sets = []

        # Special case for single phase where we can set a local phase condition for better sampling
        if len(phases) == 1:
            local_phase_conds = {v.X(phases[0], var.species): conds[var] for var in conds if isinstance(var, v.X)}
            calc_p = calculate(dbf, comps, phases[0], T=cur_conds[v.T], P=cur_conds[v.P], N=cur_conds[v.N], GE=cur_conds[v.GE],
                               pdens=pdens, model=models, phase_records=phase_record_factory, conditions=local_phase_conds)
            idx_p = np.argmin(calc_p.GM.values.squeeze())
            compset = CompositionSet(phase_record_factory[phases[0]])
            #For phases with a single site fraction (e.g. stoichiometric at a pure composition),
            #squeezing will result in a 0D array, so we make sure the site fractions are at least 1D
            site_fractions = np.array(calc_p.Y.isel(points=idx_p).values.squeeze())
            if len(site_fractions.shape) == 0:
                site_fractions = np.array([site_fractions])
            compset.update(site_fractions, 1.0, state_variables)
            composition_sets.append(compset)
        else:
            # Choose a naive starting point for each phase
            # only one composition set per phase is chosen
            # here, we just choose the point with the minimum Gibbs energy
            # mass balance does not have to be preserved at the starting point
            for phase in phases:
                # arbitrary guess
                phase_amt = 1./len(phases)
                calc_p = calculate(dbf, comps, phase, T=cur_conds[v.T], P=cur_conds[v.P], N=cur_conds[v.N], GE=cur_conds[v.GE],
                                pdens=pdens, model=models, phase_records=phase_record_factory)
                idx_p = np.argmin(calc_p.GM.values.squeeze())
                compset = CompositionSet(phase_record_factory[phase])
                site_fractions = np.array(calc_p.Y.isel(points=idx_p).values.squeeze())
                compset.update(site_fractions, phase_amt, state_variables)
                composition_sets.append(compset)
    else:
        #Update state variables in composition sets if supplied
        #pycalphad doesn't seem to update the temperature if it changes
        for cs in composition_sets:
            cs.dof[:state_variables.shape[0]] = state_variables


    # Calculate a local equilibrium for the specified phases
    result = pycalphad_local_equilibrium(composition_sets, equilibrium_problem(cur_conds, composition_sets[0].phase_record))
    composition_sets[:] = result.composition_sets
    # TODO: since comp sets are in result, we should just return result
    # and grab the comp sets in downstream functions
    return result, composition_sets

def _force_disorder(dbf: Database, phase: str):
    """
    For phases using an order/disorder model, pycalphad will neglect the disordered phase unless
    it is the only phase set active, so the order and disordered portion of the phase will use the same model

    For the Gibbs-Thomson effect to be applied, the ordered and disordered parts of the model will need to be kept separate
    As a fix, a new phase is added to the database that uses only the disordered part of the model
    We keep the original name of the disordered phase, but the disorder contribution will be the DIS_<phase name> phase
    """
    new_phase = 'DIS_' + phase
    dbf.phases[new_phase] = copy.deepcopy(dbf.phases[phase])
    dbf.phases[new_phase].name = new_phase

    # Remove order/disorder model hints on original name
    del dbf.phases[phase].model_hints['ordered_phase']
    del dbf.phases[phase].model_hints['disordered_phase']

    # Rename disordered phase contribution to new phase
    dbf.phases[new_phase].model_hints['disordered_phase'] = new_phase
    ordered_phase = dbf.phases[new_phase].model_hints['ordered_phase']
    dbf.phases[ordered_phase].model_hints['disordered_phase'] = new_phase

    #Copy database parameters with new name
    param_query = where('phase_name') == phase
    params = dbf.search(param_query)
    for p in params:
        #We have to create a new dictionary since p is a TinyDB.Document
        new_p = {}
        for entry in p:
            new_p[entry] = p[entry]
        new_p['phase_name'] = new_phase
        dbf._parameters.insert(new_p)

def _build_thermo_models(dbf: Database, elements: list[str], matrix: list[str], precipitates: list[str], state_variables: list[v.StateVariable], is_ordered_phase: dict[str, bool]={}, parameters: dict[str, float]={}) -> tuple[dict[str, Model], PhaseRecordFactory]:
    """
    Builds thermodynamic models for each phase
    """
    for p in precipitates:
        if dbf.phases[p].model_hints.get('disordered_phase') in matrix:
            is_ordered_phase[p] = True
            _force_disorder(dbf, dbf.phases[p].model_hints.get('disordered_phase'))

    # Build phase models assuming first phase is parent phase and rest of precipitate phases
    # If the same phase is used for matrix and precipitate phase, then force the matrix phase to remove the ordering contribution
    # This may be unnecessary as already disordered phase models will not be affected, but I guess just in case the matrix phase happens to be an ordered solution
    param_keys, _ = extract_parameters(parameters)
    models = {p: Model(dbf, elements, p, parameters=param_keys) for p in matrix}
    models.update({p: ExtraGibbsModel(dbf, elements, p, parameters=param_keys) for p in precipitates})
    for p in models:
        models[p].state_variables = state_variables

    phase_record_factory = PhaseRecordFactory(dbf, elements, state_variables, models, parameters=parameters)
    return {'models': models, 'phase_record_factory': phase_record_factory}

def _build_mobility_models(dbf: Database, elements: list[str], phases: list[str], state_variables: list[v.StateVariable], phase_record_factory: PhaseRecordFactory, parameters: dict[str, float]={}):
    """
    Builds mobility models for phases that have model parameters
    """
    mobility_models = {}
    mobility_callables = {}
    diffusivity_callables = {}
    param_keys, _ = extract_parameters(parameters)
    phase_mob_params = {}
    phase_diff_params = {}
    for p in phases:
        # Get mobility/diffusivity of phase p if exists
        param_search = dbf.search
        param_query_mob = (
            (where('phase_name') == p) & \
            ((where('parameter_type') == 'MQ') | (where('parameter_type') == 'MF'))
        )

        param_query_diff = (
            (where('phase_name') == p) & \
            ((where('parameter_type') == 'DQ') | (where('parameter_type') == 'DF'))
        )
        phase_mob_params[p] = param_search(param_query_mob)
        phase_diff_params[p] = param_search(param_query_diff)

        if len(phase_mob_params[p]) > 0 or len(phase_diff_params[p]) > 0:
            mobility_models[p] = mob_funcs.MobilityModel(dbf, elements, p, parameters=param_keys)
            mobility_models[p].state_variables = state_variables

    mob_phases = list(mobility_models.keys())
    if len(mob_phases) > 0:
        mobility_phase_record_factory = PhaseRecordFactory(dbf, elements, state_variables, mobility_models, parameters=parameters)

    for p in mobility_models:
        if len(phase_mob_params[p]) > 0:
            mobility_callables[p] = {
                c: mobility_phase_record_factory.get_phase_property(p, 'MOB_'+c, include_grad=False, include_hess=False).func
                for c in phase_record_factory[p].nonvacant_elements
                }
        if len(phase_diff_params[p]) > 0:
            diffusivity_callables[p] = {
                c: mobility_phase_record_factory.get_phase_property(p, 'DIFF_'+c, include_grad=False, include_hess=False).func
                for c in phase_record_factory[p].nonvacant_elements
                }

    return {
        'mobility_models': mobility_models,
        'mobility_callables': mobility_callables,
        'diffusivity_callables': diffusivity_callables,
        'mobility_phase_record_factory': mobility_phase_record_factory
    }

def generate_model_subset(therm: Thermodynamics, phases: str | list[str]=None) -> tuple[list[str], dict[str, Model]]:
    """
    Creates a subset of phases and models and updates the phase records accordingly

    Parameters
    ----------
    therm: Thermodynamics
    phases: list

    Returns
    -------
    phases as a list, dictionary of models for supplied phases
    """
    if isinstance(phases, str):
        phases = [phases]
    sub_models = {p: therm.models[p] for p in phases}
    # pycalphad seems to use the phase record model list to generate composition sets
    # so we need to make sure that the phase record models align with the subset of phases
    therm.phase_record_factory.models = sub_models
    return phases, sub_models

"""
Equilibrium functions
"""
def get_eq(
        therm: Thermodynamics, conditions: dict[v.StateVariable, float | list[float]],
        phases: str | list[str]=None) -> Workspace:
    """
    Parameters
    ----------
    therm: Thermodynamics
    conditions: dict
    phases: list

    Returns
    -------
    Workspace object
    """
    conds, num_conds = _process_conditions(conditions)
    if num_conds > 1:
        raise ValueError(f"Only one set of conditions is supported for global eq, got {conditions}")
    for key in conds:
        conds[key] = conds[key][0]
    phases, model_subset = generate_model_subset(therm, phases)
    wks = Workspace(
        therm.dbf, therm.elements, phases, conds,
        models=model_subset, phase_record_factory=therm.phase_record_factory,
        calc_opts={'pdens': therm.pdens}
        )
    return wks

def get_local_eq(
        therm: Thermodynamics, conditions: dict[v.StateVariable, float],
        phases: str|list[str] = None, composition_sets: list[CompositionSet] = None) -> tuple[SolverResult, list[CompositionSet]]:
    """
    Calculates local equilibrium at specified x, T, gExtra

    Local equilibrium is defined as all phases have a single composition set
        Miscibility gaps are ignored
        In the case of a single phase with a miscibility gap, this returns the composition
        set at x

    Parameters
    ----------
    therm: Thermodynamics
    conditions: dict
    phases: list
    composition_sets : list[CompositionSet] or None
        Composition sets to use in equilibrium, this will override
        the phase list and use only the supplied composition sets
        If None, then composition sets are generated for each phase

    Returns
    -------
    result - equilibrium convergence and chemical potentials
    composition_sets - list of CompositionSet for phases in "equilibrium"
        Note - "equilibrium" in terms of the matrix and singled out precipitate phase (or just matrix if precPhase is -1)
    """
    conds, num_conds = _process_conditions(conditions)
    if num_conds > 1:
        raise ValueError(f"Only one set of conditions is supported for local eq, got {conditions}")
    for key in conds:
        conds[key] = conds[key][0]
    phases, model_subset = generate_model_subset(therm, phases)
    return local_equilibrium(
        therm.dbf, therm.elements, phases, conds,
        model_subset, therm.phase_record_factory,
        composition_sets=composition_sets, pdens=therm.local_pdens
        )

def get_two_phase_eq(
        therm: Thermodynamics, conditions: dict[v.StateVariable, float|list[float]],
        matrix_phase: str, prec_phase: str, cache: dict[str, any] = None) -> EquilibriumCS:
    """
    Gets composition set from x and T by global equilibrium

    Steps
        1. Compute equilibrium at x and T
            If equilibrium did not converge or matrix phase is not stable, then return None
        2. Get composition sets and add to cache
            If precipitate is not stable, the return None
        3. Resolve possible issues with miscibility gaps
        4. Return values

    Parameters
    ----------
    therm: Thermodynamics
    conditions: dict
    matrix_phase: str
    prec_phase: str
    cache: dict|None
        If supplied, will cache composition sets for future equilibrium calculations

    Returns
    -------
    chemical_potentials
    cs_matrix - composition set of matrix phase
    cs_precip - composition set of precipitate phase
    """
    cache = {} if cache is None else cache

    # Takes list of composition sets and gets matrix composition, precipitate composition,
    # and whether there is a miscibility gap
    # If matrix or precipitate is unstable, then the composition set will be None
    def _process_composition_sets(composition_sets):
        cs_list_matrix = [cs for cs in composition_sets if cs.phase_record.phase_name == matrix_phase]
        cs_list_prec = [cs for cs in composition_sets if cs.phase_record.phase_name == prec_phase]
        cs_matrix = None if len(cs_list_matrix) == 0 else cs_list_matrix[0]
        cs_prec = None if len(cs_list_prec) == 0 else cs_list_prec[0]
        miscibility_gap = len(cs_list_matrix) > 1 or len(cs_list_prec) > 1
        return cs_matrix, cs_prec, miscibility_gap

    # Updates a list of composition sets with new conditions
    # Return chemical potential, matrix comp set, precipitate comp set, and whether there is a miscibility gap
    def _update_composition_sets(eq_cs: EquilibriumCS):
        phases, sub_models = generate_model_subset(therm, [matrix_phase, prec_phase])
        composition_sets = [eq_cs.cs_matrix, eq_cs.cs_prec]
        conds, num_conds = _process_conditions(conditions)
        if num_conds > 1:
            raise ValueError(f"Only one set of conditions is supported for two-phase eq, got {conditions}")
        result, composition_sets = local_equilibrium(
            therm.dbf, therm.elements, phases,
            conds, sub_models, therm.phase_record_factory, composition_sets,
            therm.local_pdens
            )
        cs_matrix, cs_prec, miscibility_gap = _process_composition_sets(composition_sets)
        return result.chemical_potentials, cs_matrix, cs_prec, miscibility_gap

    # If no cache exists, then compute global equilibrium, else, update cached composition sets
    cache_id = two_phase_cache_id(matrix_phase, prec_phase)
    if cache.get(cache_id, None) is None:
        wks = get_eq(therm, conditions, [matrix_phase, prec_phase])
        cs_matrix, cs_prec, miscibility_gap = _process_composition_sets(wks.get_composition_sets())
        chemical_potentials = np.squeeze(wks.eq.MU)
    else:
        chemical_potentials, cs_matrix, cs_prec, miscibility_gap = _update_composition_sets(cache[cache_id])

    # If invalid equilibrium, then return None to denote that we cannot use this calculation
    output = EquilibriumCS(
        chemical_potentials=chemical_potentials,
        cs_matrix=cs_matrix,
        cs_prec=cs_prec
    )
    if any(np.isnan(chemical_potentials)):
        output = None

    # # If the matrix or precipitate is unstable, then we return everything as usual
    # # This is in case we want to attempt to find a condition where the two phases are stable
    # if cs_matrix is None or cs_prec is None:
    #     output = EquilibriumCS(
    #         chemical_potentials=chemical_potentials,
    #         cs_matrix=cs_matrix,
    #         cs_prec=cs_prec
    #     )

    # Check for miscibility gaps, if so, then compute local equilibrium with a single comp set of matrix and precipitate
    if miscibility_gap:
        chemical_potentials, cs_matrix, cs_prec, miscibility_gap = _update_composition_sets([cs_matrix, cs_prec])
        output = EquilibriumCS(
            chemical_potentials=chemical_potentials,
            cs_matrix=cs_matrix,
            cs_prec=cs_prec
        )

    cache[cache_id] = output
    return output