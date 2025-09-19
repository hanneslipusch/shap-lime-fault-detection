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

from collections import Counter
from numpy import concatenate
from pandas import DataFrame


def collect(*values):
    """
    Stack values vertically, preserving DataFrames.

    Parameters
    ----------

    values
      A sequence of numpy arrays, DataFrames, etc.

    Returns
    -------

    res
      values[0] if len(values) == 1.
      Otherwise numpy.concatenate(values, axis=0),
      optionally wrapped in a pandas.DataFrame if values[0]
      is a DataFrame.

    Examples
    --------
    >>> from numpy import array
    >>> collect(array([[1, 2, 3]]))
    array([[1, 2, 3]])
    >>> collect(array([[1, 2, 3]]), array([[4, 5, 6]]))
    array([[1, 2, 3],
           [4, 5, 6]])

    >>> from pandas import DataFrame
    >>> collect(DataFrame([[1, 2, 3]], columns=['a', 'b', 'c']),
    ...         DataFrame([[4, 5, 6]]))
       a  b  c
    0  1  2  3
    1  4  5  6
    """
    if len(values) == 1:
        return values[0]
    else:
        if isinstance(values[0], DataFrame):
            return DataFrame(concatenate(values, axis=0),
                             columns=values[0].columns)
        else:
            return concatenate(values, axis=0)


def collect_tuples(*tuples):
    assert len(Counter(map(len, tuples))) == 1
    l = len(tuples[0])
    return tuple(collect(*[t[i] for t in tuples]) for i in range(l))


def public_vars(obj):
    """
    Return a copy of the __dict__ attribute of obj, with internal and private
    members removed.

    Parameters
    ----------

    obj
      Any object.

    Returns
    -------

    vs: dict
      Same as vars(obj), but without any keys that start with '_'.

    Raises
    ------
    TypeError, if obj does not have a __dict__ attribute (see vars).

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> public_vars(SimpleNamespace(a=1))
    {'a': 1}
    >>> public_vars(SimpleNamespace(a=1, _b=2))
    {'a': 1}
    """
    return {k: v for k,v in vars(obj).items() if not k.startswith('_')}
