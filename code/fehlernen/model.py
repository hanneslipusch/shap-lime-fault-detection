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

from enum import Flag


class ModelType(Flag):
    is_detection = 0x01
    is_identification = 0x02
    needs_labels = 0x10
    is_configurable = 0x100


class Model:

    @property
    def is_detection(self):
        return ModelType.is_detection in self.model_type

    @property
    def is_identification(self):
        return ModelType.is_identification in self.model_type

    @property
    def needs_labels(self):
        return ModelType.needs_labels in self.model_type

    @property
    def is_outlier_detection(self):
        return self.is_detection and not self.needs_labels

    def __init__(self, name: str, model_type: ModelType,
                 cls, args, kwargs):
        self.name = name
        self.model_type = model_type

        self._model = None

        self._cls = cls
        if ModelType.is_configurable not in self.model_type:
            self._ctor = cls

        self._args = args
        self._kwargs = kwargs

    def instantiate(self):
        assert hasattr(self, '_ctor')
        if self._ctor is None:
            return None
        else:
            return self._ctor(*self._args, **self._kwargs)

    def configure(self, config):
        if ModelType.is_configurable in self.model_type:
            self._ctor = self._cls.from_config(config)

    def get_cache_signature(self):
        """Get a signature for this model configuration for caching."""
        return {
            'name': self.name,
            'class': str(self._cls),
            'args': self._args,
            'kwargs': self._kwargs,
            'model_type': self.model_type.value
        }
