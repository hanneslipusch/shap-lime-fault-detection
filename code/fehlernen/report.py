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

from collections.abc import Sized
from sklearn.metrics import precision_score, recall_score, f1_score
from pandas import DataFrame, json_normalize
from typing import Sequence, Any
from .utils import collect


class Report:

    def __init__(self, **metric_kwargs):
        self.__metric_kwargs = metric_kwargs

    def __call__(self, name, expect, pred,
                 **metadata):
        name = name.strip()
        assert not hasattr(self, name)
        setattr(self, name,
                dict(f1=f1_score(expect, pred, **self.__metric_kwargs),
                     precision=precision_score(expect, pred,
                                               **self.__metric_kwargs),
                     recall=recall_score(expect, pred, **self.__metric_kwargs),
                     **clean(metadata)))


def _aggregate(reports: Sequence[Any]) -> Any:
    if isinstance(reports[0], dict):
        return {k: aggregate([v[k] for v in reports]) for k in reports[0]}
    else:
        return reports


def aggregate(reports: Sequence[dict]) -> dict:
    return _aggregate(reports)


def clean(report: dict) -> dict:
    return {k: v for k, v in
            {
                k: clean(v) if isinstance(v, dict) else v
                for k, v in report.items()
            }.items()
            if v is not None and (not isinstance(v, Sized) or len(v) > 0)}


def normalize(report: dict, meta: Sequence[str] = ['model']) -> DataFrame:
    if meta:
        unsrt = collect(*[normalize(report[v], meta[1:]).assign(**{meta[0]: lambda _: v})
                          for v in report])
        return unsrt[[meta[0]] + [k for k in unsrt.columns if k is not meta[0]]]
    else:
        normalized = json_normalize(report, sep='_').to_dict(orient='records')
        normalized = [{'i': [i + 1 for i in range(len(list(n.values())[0]))]} | n
                      for n in normalized]
        return collect(*[DataFrame.from_dict(n) for n in normalized])
