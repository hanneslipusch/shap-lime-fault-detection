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

from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter


oversampler = None
def oversample(X, y):
    if len(Counter(y)) == 1:
        return (X, y)
    else:
        return oversampler.fit_resample(X, y)


undersampler = None
def undersample(X, y):
    if len(Counter(y)) == 1:
        return (X, y)
    else:
        return undersampler.fit_resample(X, y)


def sampling_method(cfg):
    global oversampler, undersampler
    if method := cfg.get('sampling', None):
        if method == 'oversample':
            if oversampler is None: oversampler = RandomOverSampler()
            return oversample
        elif method == 'undersample':
            if undersampler is None: undersampler = RandomUnderSampler()
            return undersample
        else:
            raise ValueError(f'invalid sampling method {method}')
    else:
        return lambda *args: args
