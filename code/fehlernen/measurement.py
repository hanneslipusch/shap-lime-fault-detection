# MIT License

# Copyright (c) 2025 Liliana Marie Prikler <liliana.prikler@tugraz.at>

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from contextlib import AbstractContextManager
from abc import abstractmethod
from time import process_time
from typing import Optional, Self


have_codecarbon = False
try:
    from codecarbon.emissions_tracker import BaseEmissionsTracker
    from codecarbon import OfflineEmissionsTracker as CodeCarbonProxy
    have_codecarbon = True
except ImportError:
    class BaseEmissionsTracker:
        pass

    class CodeCarbonProxy(BaseEmissionsTracker):
        def __init__(self, **kwargs):
            pass


class Measurement(AbstractContextManager):

    @abstractmethod
    def get_duration(self):
        return None

    @abstractmethod
    def get_energy(self, kind: str='all'):
        return None

    @abstractmethod
    def get_emissions(self, kind: str='all'):
        return None


class ProcessTime(Measurement):

    def __enter__(self) -> Self:
        self._start = process_time()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self._stop = process_time()
        return False

    def get_duration(self):
        return self._stop - self._start

    def get_energy(self, kind: str='all'):
        return None

    def get_emissions(self, kind: str='all'):
        return None

class CodeCarbonMeasurement(Measurement):

    def __init__(self, base_tracker: BaseEmissionsTracker, task_name: str):
        self._base_tracker = base_tracker
        self._task_name = task_name

    def __enter__(self) -> Self:
        self._base_tracker.start_task(self._task_name)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self._result = self._base_tracker.stop_task(self._task_name)
        return False

    def get_duration(self):
        return self._result.duration

    def get_energy(self, kind: str='all'):
        match kind:
            case 'all':
                return self._result.energy_consumed
            case 'cpu':
                return self._result.cpu_energy
            case 'ram':
                return self._result.ram_energy
            case 'gpu':
                return self._result.gpu_energy
            case other:
                raise KeyError(f'gathering energy for {other} is not supported')


    def get_emissions(self, kind: str='all'):
        match kind:
            case 'all':
                return self._result.emissions
            case other:
                self._get_emissions_deep(self, kind)

    def _get_emissions_deep(self, kind):
        cloud = self._base_tracker._get_cloud_metadata()
        if cloud.is_on_private_infra:
            return self._base_tracker._emissions.get_private_infra_emissions(
                self.get_energy(kind), self.base_tracker._geo
            )
        else:
            return self._base_tracker._emissions.get_cloud_emissions(
                self.get_energy(kind), cloud, self.base_tracker._geo
            )


def start_task(name: str, tracker: Optional[BaseEmissionsTracker]):
    if tracker and have_codecarbon:
        return CodeCarbonMeasurement(tracker, name)
    else:
        return ProcessTime()
