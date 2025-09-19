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

from .model import Model, ModelType

from re import Pattern, fullmatch
from typing import Sequence

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


_models = [
     Model('lr1000', (ModelType.is_detection | ModelType.is_identification |
                      ModelType.needs_labels),
           LogisticRegression, (), dict(max_iter=1000)),
     Model('dt', (ModelType.is_detection | ModelType.is_identification |
                  ModelType.needs_labels),
           DecisionTreeClassifier, (), {}),
     Model('rf', (ModelType.is_detection | ModelType.is_identification |
                  ModelType.needs_labels),
           RandomForestClassifier, (), {}),
     Model('mlp', (ModelType.is_detection | ModelType.is_identification |
                   ModelType.needs_labels),
           MLPClassifier, (), {}),
]


def models(models: Sequence[Model] | None,
           include_regexps: Sequence[Pattern|str] | None = None,
           exclude_regexps: Sequence[Pattern|str] | None = None,
           model_flags: ModelType | None = None):
    def test(model):
        matches: bool = True
        if include_regexps is not None:
            matches &= any(map(lambda p: fullmatch(p, model.name),
                               include_regexps))
        if exclude_regexps is not None:
            matches &= all(map(lambda p: not fullmatch(p, model.name),
                               exclude_regexps))
        if model_flags is not None:
            matches &= model_flags in model.model_type
        return matches

    return list(filter(test, models if models else _models))
