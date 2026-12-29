from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from collections.abc import Sequence
from typing import Protocol, Self
from functools import wraps
import copy
import time
import numbers

import numpy as np

from kawin.iterators import Iterator

@dataclass
class ModelState:
    """
    Holds variables pertaining to a state. This should contain all the information needed
    to tell a model how to progress the state (i.e. the model itself should be stateless)
        Technically, a model is allowed to hold a state to help with calculations, but
        should be logically stateless in that the model acts as a statelss object

    So model states do not actually need to subclass this as long as it defines
    the "time" attribute.

    to_data, from_data, create_dataset, append_to_dataset,
    get_dataset_slice and interpolate is for the Recorder
      For use in the Recorder, the state and data representation does nto need
      to follow any structure as long as these functions are properly defined

      These functions do not need to be overridden in the following conditions
      - the Recorder is not used
      - or all attributes defined in the state can be
        - trivially converted to a numpy array
        - attributes that are Sequences are of fixed length
        - attributes can be interpolated by (1-alpha)*a + alpha*b
          - TODO: support attributes that implement their own interpolate function
    """
    time: float

    @staticmethod
    def to_data(state: Self) -> any:
        """
        Defines how a state should be represented as raw data
        Any format is okay for the data representation given that:
          - We can convert the data back to the state
          - We can define how a list of data will be represented
        """
        return {key: np.array(copy.deepcopy(val)) for key, val in state.__dict__.items()}

    @staticmethod
    def from_data(data: any) -> Self:
        """Converts data representation to a state"""
        state = ModelState(time=0)
        for key, val in data.items():
            setattr(state, key, np.array(copy.deepcopy(val)))
        return state

    @staticmethod
    def create_dataset() -> any:
        """Defines how a list of data should be defined"""
        return dict()

    @staticmethod
    def append_to_dataset(dataset: any, data: any):
        """Defines how a state's data representation should be appended to the dataset"""
        if len(dataset) == 0:
            for key, val in data.items():
                dataset[key] = np.array(copy.deepcopy(val))[np.newaxis,...]
        else:
            for key, val in data.items():
                dataset[key] = np.concatenate([dataset[key], np.array(copy.deepcopy(val))[np.newaxis,...]])

    @staticmethod
    def get_dataset_slice(dataset: any, idx: int) -> any:
        """
        Defines how a dataset is indexed to return a data representation
        This is not responsible for converting the data to a state, from_data should be called to do that instead
        """
        return {key: val[idx,...] for key, val in dataset.items()}

    @staticmethod
    def interpolate(a: Self, b: Self, time: float) -> Self:
        """Defines how to interpolation between two states"""
        alpha = (time-a.time)/(b.time-a.time)
        state = ModelState(time=time)
        for key in a.__dict__.keys():
            # If the attribute in the state (a or b) defines an interpolate function, use that
            # else, fall back to (1-alpha)*a + (alpha)*b
            if hasattr(getattr(a, key), 'interpolate'):
                setattr(state, key, getattr(a, key).interpolate(getattr(a, key), getattr(b, key), alpha))
            else:
                setattr(state, key, (1-alpha)*getattr(a, key) + alpha*getattr(b, key))
        return state

    def __call__(self, record: Recorder) -> Self:
        """
        Creates a StateRecord wrapper around the recorded states
        TODO: I would like the return type to be something like StateRecord[Self]
              and somehow pass the state attributes to StateRecord to be picked
              up during type annotations, but not sure how to go about it. Having
              the return type as Self is technically wrong, but gives the behavior
              I want in the type annotations
        """
        state_record = StateRecord(_state=self, _record=record)
        return state_record

@dataclass
class StateRecord:
    """
    Wrapper around a ModelState and Recorder to provide
    a ModelState-like object with the recorded history

    Attributes in the StateRecord will match the attributes of the supplied
    ModelState but the same of each attribute will be (N,...) where N is number
    of recorded states. Any attribute that is not recorded in the record will
    fallback to the value of the supplied state
    """
    _state: ModelState
    _record: Recorder

    def __getattribute__(self, name):
        if name == '_state' or name == '_record':
            return super().__getattribute__(name)
        if name in self._record.dataset:
            return self._record.dataset[name]
        else:
            return self._state.__getattribute__(name)

class ModelProcess[StateDefinition](ABC):
    state_definition: type[StateDefinition]

    def initialize_state(self, state: StateDefinition = None) -> StateDefinition:
        """
        Creates a new state if not already exists. Pre-existing states (ex. from a restart)
        will return since they should already be fully defined
        """
        if state is None:
            state = ModelState(time=0)
            state.__class__ = self.state_definition
            self.setup_initial_state_data(state)
        return state

    @abstractmethod
    def setup_initial_state_data(self, state: StateDefinition) -> StateDefinition:
        """
        Model specific state setup. An initial state should be able to be
        fully defined by the model
        """
        pass

    def begin_iteration(self, state: StateDefinition):
        """Any pre-processing needed before an iteration begins, default is no-op"""
        pass

    @abstractmethod
    def get_next_time(self, state: StateDefinition) -> float:
        """Polls for next time of simulation"""
        pass

    @abstractmethod
    def progress_state(self, state: StateDefinition, time: float):
        """Moves state to next time"""
        pass

    def finalize_iteration(self, state: StateDefinition):
        """Any post processing needed at the end of an iteration, default is no-op"""
        pass

    def print_header(self, state: StateDefinition):
        print('iter, sim_time, clock_time')

    def print_state(self, state: StateDefinition, iteration: int, clock_time: float):
        print(f'{iteration}, {state.time:.5e}, {clock_time:.5e}')

class Recorder:
    """
    Handles recording of states

    state_definition - ModelState subclass to use. This is defined by the model
    times - recorded times of each state (we get this directly from the ModelState base class)
    dataset - recorded raw data representation of each state (we get this from the state_definition)
    """
    def __init__(self, model: ModelProcess):
        self.state_definition = model.state_definition
        # we store our copy of times since we don't know how dataset is implemented at this point
        self.times = np.array([])
        self.dataset = self.state_definition.create_dataset()

    @property
    def n(self):
        """Number of entries"""
        return len(self.times)

    def record(self, state: ModelState):
        """Records a state into a dataset"""
        self.state_definition.append_to_dataset(self.dataset, self.state_definition.to_data(state))
        self.times = np.concatenate([self.times, [state.time]])

    def __getitem__(self, idx: int) -> ModelState:
        """Gets a state by idx"""
        # TODO: should we support slicing? Would that return an instance of Recorder
        #       or a slice of dataset. The single idx returns a State however, so I
        #       don't want to be returning different objects
        # TODO: should we silently clamp idx? Or should this raise an error, where we
        #       would have a second indexing function that does the clamping?
        if idx >= self.n:
            print('idx > n, setting idx to n')
            idx = self.n
        if idx < 0:
            print('idx < 0, setting idx to 0')
            idx = 0
        return self.state_definition.from_data(self.state_definition.get_dataset_slice(self.dataset, idx))

    def __setitem__(self, idx: int, value: any):
        """Modifying recorded states are not allowed"""
        raise ValueError(f"'{self.__class__.__name__}' is read-only")

    def __delitem__(self, idx: int):
        """Modifyed the record is not allowed"""
        raise ValueError(f"'{self.__class__.__name__}' is read-only")

    def get_state(self, time: float) -> ModelState:
        """Returns a state at time. This will require interpolation between two states"""
        if time < self.times[0]:
            t0 = self.times[0]
            print(f'Time < initial time, setting time to {t0}')
            return self.index(0)
        elif time > self.times[self.n-1]:
            tf = self.times[self.n-1]
            print(f'Time > last recorded time, setting time to {tf}')
            return self.index(self.n-1)

        idx = np.where(time >= self.times)[0][-1]
        return self.state_definition.interpolate(self[idx], self[idx+1], time)

class DifferentialEquationProcess[StateDefinition](ModelProcess[StateDefinition]):
    """
    TODO: does this implementation only make sense for explicit schemes? I think so
    This holds a state within an iteration to store dx/dt and dt. However, dx/dt and dt should
    be invalid between iterations
    """
    def __init__(self, iterator: Iterator = Iterator.explicit_euler):
        self.dxdt = None
        self.dt = None
        self.iterator = iterator

    @abstractmethod
    def compute_dxdt(self, state: StateDefinition) -> any:
        """
        Follows ComputeDerivativeFunction protocol
        Returns dx/dt needed to update a state. Note that dx/dt does not have
        to pertain to all state variables. For example, a state with
        variables A and B could may only need dx/dt for A if B can be derived
        from the new state of A

        dx/dt can be any data type since apply_dxdt defines how the state is updated
        """
        pass

    @abstractmethod
    def compute_max_dt(self, state: StateDefinition, dxdt: any) -> float:
        """Maximum time step given dx/dt"""
        pass

    @abstractmethod
    def apply_dxdt(self, state: StateDefinition, dxdt: any, dt: float):
        """
        Follows ApplyDerivativeFunction protocol
        Updates entire state from dx/dt
        """
        pass

    def get_next_time(self, state: StateDefinition):
        """
        Next time is determined by dt
        """
        self.dxdt = self.compute_dxdt(state)
        self.dt = self.compute_max_dt(state, self.dxdt)
        return state.time + self.dt

    def progress_state(self, state: StateDefinition, time: float):
        """
        Progressing a state to the next time is done through an iterator
        """
        self.iterator(state, self.compute_dxdt, self.apply_dxdt, self.dxdt, time-state.time)

class EventGenerator(ABC):
    @abstractmethod
    def query(self, state: ModelState) -> float:
        pass

    @abstractmethod
    def execute(self, state: ModelState):
        pass

    @abstractmethod
    def reset(self, state: ModelState):
        pass

class DiscreteEventProcess[StateDefinition](ModelProcess[StateDefinition]):
    def __init__(self, event_generators: list[EventGenerator], update_all_events: bool=False):
        self.event_generators = event_generators
        self.update_all_events = update_all_events
        self.next_event_id = None
        self.next_time = None

    def query_next_time(self, state: StateDefinition):
        times = [e.query(state) for e in self.event_generators]
        return np.amin(times), np.argmin(times)

    def execute_event(self, state: StateDefinition, event_id: int):
        self.event_generators[event_id].execute(state)

    def get_next_time(self, state: StateDefinition) -> float:
        self.next_time, self.next_event_id = self.query_next_time(state)
        return self.next_time

    def progress_state(self, state: StateDefinition, time: float):
        self.execute_event(state, self.next_event_id)

    def finalize_iteration(self, state: StateDefinition):
        if self.update_all_events:
            for e in self.event_generators:
                e.reset(state)
        else:
            self.event_generators[self.next_event_id].reset(state)

# class MixedProcess(ModelProcess):
#     def __init__(self, processes: list[ModelProcess]):
#         self.processes: list[float] = processes
#         self.p_next: int = -1

#     def get_next_time(self, state: ModelState) -> float:
#         times = [p.get_next_time(state) for p in self.processes]
#         t_next = np.amin(times)
#         self.p_next = self.processes[np.argmin(times)]
#         return t_next

#     def progress_state(self, state: ModelState):
#         self.p_next.progress_state(state, time)

#     def finalize(self, state: ModelState):
#         for p in self.processes:
#             p.finalize(state)

class OutputScheduler (ABC):
    def __init__(self, n=None, time=None):
        self.n = n
        if self.n is None:
            self._n_idx = None
        else:
            self._n_idx = -1 if isinstance(self.n, numbers.Integral) else 0

        self.time = time
        if self.time is None:
            self._time_idx = None
        else:
            self._time_idx = 0

    @abstractmethod
    def print_to_cli(self):
        pass

    @abstractmethod
    def output(self, state: ModelState, process: ModelProcess, iteration, clock_time):
        pass

    def can_output(self, state: ModelState, iteration):
        if self.n is not None:
            if self._n_idx == -1:
                if iteration % self.n == 0: return True
            else:
                if self._n_idx >= len(self.n): return False
                if iteration % self.n[self._n_idx] == 0:
                    self._n_idx += 1
                    return True

        if self.time is not None:
            if np.isscalar(self.time):
                if state.time >= self._time_idx:
                    self._time_idx += self.time
                    return True
            else:
                if self._time_idx >= len(self.time): return False
                if state.time >= self.time[self._time_idx]:
                    self._time_idx += 1
                    return True
        return False

    def adjust_next_time(self, state: ModelState, next_time: float):
        if self.time is None: return next_time
        if np.isscalar(self.time):
            if next_time >= self._time_idx:
                return self._time_idx
        else:
            if self._time_idx >= len(self.time): return next_time
            if next_time >= self.time[self._time_idx]:
                return self.time[self._time_idx]
        return next_time

class NullScheduler (OutputScheduler):
    def print_to_cli(self):
        return False

    def output(self, state: ModelState, process: ModelProcess, iteration, clock_time):
        pass

class PrintScheduler (OutputScheduler):
    def print_to_cli(self):
        return True

    def output(self, state: ModelState, process: ModelProcess, iteration, clock_time):
        if self.can_output(state, iteration): process.print_state(state, iteration, clock_time)

class RecordScheduler (OutputScheduler):
    def __init__(self, recorder: Recorder, n=None, time=None, print_state=True):
        super().__init__(n, time)
        self.recorder = recorder
        self.print_state = print_state

    def print_to_cli(self):
        return self.print_state

    def output(self, state: ModelState, process: ModelProcess, iteration, clock_time):
        if self.can_output(state, iteration):
            self.recorder.record(state)
            if self.print_state: process.print_state(state, iteration, clock_time)

class Solver:
    @staticmethod
    def iterate(state: ModelState, process: ModelProcess, t_final: float=None):
        """
        Iterates a state/process pair by 1 step. Since the process can define
        any time step, t_final can be used to limit the next time
        """
        process.begin_iteration(state)
        t_next = process.get_next_time(state)
        if t_final is not None:
            t_next = np.amin([t_next, t_final])
        process.progress_state(state, t_next)
        state.time = t_next
        process.finalize_iteration(state)

    @staticmethod
    def solve(
        state: ModelState, process: ModelProcess, delta_time: float,
        output_schedulers: list[OutputScheduler] = None
        ):
        """
        Progresses a state/process pair for a set length of time
        This really just calls iterate until delta_time is reached
        """
        if output_schedulers is None:
            output_schedulers = [NullScheduler()]
        if not isinstance(output_schedulers, list):
            output_schedulers = [output_schedulers]

        # print model headers if any schedulers will output to cli
        for s in output_schedulers:
            if s.print_to_cli():
                process.print_header(state)
                break

        t0 = time.time()
        t_final = state.time + delta_time
        i = 0
        while state.time < t_final:
            next_time = t_final
            for s in output_schedulers:
                s.output(state, process, i, time.time()-t0)
                next_time = s.adjust_next_time(state, next_time)
            Solver.iterate(state, process, next_time)
            i += 1

        for s in output_schedulers:
            s.output(state, process, i, time.time()-t0)