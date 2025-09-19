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

from numpy import full
import warnings
from pandas import option_context
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.exceptions import ConvergenceWarning
from fehlernen.imbalance import sampling_method
from fehlernen.models import models, ModelType
from fehlernen.measurement import CodeCarbonProxy
from fehlernen.tasks import Data, get_data, fault_detection
from fehlernen.report import Report, normalize, aggregate
from fehlernen.utils import collect, public_vars

from argparse import ArgumentParser
from itertools import chain
from json import load as load_json, dump
from logging import getLogger, basicConfig, INFO
import logging
from random import shuffle

from sys import stdout

# Suppress specific scikit-learn warnings
# - FutureWarning from sklearn.base regarding deprecated _check_* methods
warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.base")
# - ConvergenceWarning from MLP (and related) in sklearn.neural_network
warnings.filterwarnings("ignore", category=ConvergenceWarning, module=r"sklearn\.neural_network")
warnings.filterwarnings("ignore", category=ConvergenceWarning, module=r"sklearn\.linear_model")

# Suppress pandas deprecation warnings from LIME's internal modules
warnings.filterwarnings("ignore", category=FutureWarning, module="lime.discretize")
warnings.filterwarnings("ignore", category=FutureWarning, module="lime.lime_tabular")

# Set SHAP logging level to WARNING
logging.getLogger("shap").setLevel(logging.WARNING)

logger = getLogger(__name__)

RANDOM_STATE = 42

def main_common(args):
    with open(args.config) as fp:
        config = load_json(fp)
        config['__file__'] = args.config

    models_ = models(None,
                     include_regexps=args.include_regexp,
                     exclude_regexps=args.exclude_regexp)

    detection_models = models(models_,
                              model_flags=ModelType.is_detection)
    identification_models = models(models_,
                                   model_flags=ModelType.is_identification)

    for model in chain(detection_models, identification_models):
        model.configure(config)

    sample = sampling_method(config)
    ok, ab, ok_c, ab_c = get_data(config)

    tracker = CodeCarbonProxy(save_to_file=False,
                              allow_multiple_runs=False)

    return (config, detection_models, identification_models, sample, tracker,
            ok, ab, ok_c, ab_c)


def main_train_test(args):
    basicConfig(level=INFO, format='%(levelname)s - %(name)s - %(message)s')
    config, detect, _, sample, tracker, ok, ab, ok_c, ab_c = main_common(args)

    train_ok, test_ok, train_ok_c, test_ok_c = train_test_split(ok, ok_c, random_state=RANDOM_STATE)
    train_ab, test_ab, train_ab_c, test_ab_c = train_test_split(ab, ab_c, random_state=RANDOM_STATE)

    train_ok, train_ok_c = sample(train_ok, train_ok_c)
    test_ok, test_ok_c   = sample(test_ok, test_ok_c)
    train_ab, train_ab_c = sample(train_ab, train_ab_c)
    test_ab, test_ab_c   = sample(test_ab, test_ab_c)

    training_data = Data(train_ok, train_ab, train_ok_c, train_ab_c)
    test_data = Data(test_ok, test_ab, test_ok_c, test_ab_c)

    # Note: We use pos_label=-1 everywhere, because the "positive" case is
    # a detected fault (-1) and the "negative" case is a non-detection (1).
    detection = fault_detection(training_data, test_data, detect,
                                                   Report(pos_label=-1),
                                                   RANDOM_STATE,
                                                   sample=sample,
                                                   tracker=tracker,
                                                   config_path=args.config,
                                                   explain=args.explain)

    dump(dict(detection=public_vars(detection)),
         stdout, indent=2)

    if args.dump_test_data is not None:
        test = collect(test_ok, test_ab)
        test_f = collect(full(test_ok_c.shape[0], 0),
                         full(test_ok_c.shape[0], 1))
        test_c = collect(test_ok_c, test_ab_c)

        test = test.assign(**{args.dump_test_faulty_column: test_f,
                              args.dump_test_mode_column: test_c})
        test.to_csv(args.dump_test_data)

def main_cross_validate(args):
    config, detect, identify, sample, tracker, ok, ab, ok_c, ab_c = main_common(args)

    skf = StratifiedKFold(n_splits=args.splits)
    ok_splits = list(skf.split(ok, ok_c))
    ab_splits = list(skf.split(ab, ab_c))
    shuffle(ab_splits)

    reports = []

    for i, (ok_split, ab_split) in enumerate(zip(ok_splits, ab_splits)):
        print(f"Cross validation fold {i+1}/{args.splits}")
        
        train_ok, train_ok_c = sample(ok.iloc[ok_split[0]], ok_c[ok_split[0]])
        test_ok, test_ok_c   = sample(ok.iloc[ok_split[1]], ok_c[ok_split[1]])
        train_ab, train_ab_c = sample(ab.iloc[ab_split[0]], ab_c[ab_split[0]])
        test_ab, test_ab_c   = sample(ab.iloc[ab_split[1]], ab_c[ab_split[1]])

        training_data = Data(train_ok, train_ab, train_ok_c, train_ab_c)
        test_data = Data(test_ok, test_ab, test_ok_c, test_ab_c)

        logger.debug('Cross validating iteration %d/%d', i+1, args.splits)

        # Note: We use pos_label=-1 everywhere, because the "positive" case is
        # a detected fault (-1) and the "negative" case is a non-detection (1).
        detection = fault_detection(training_data, test_data, detect,
                                   Report(pos_label=-1),
                                   RANDOM_STATE,
                                   sample=sample,
                                   tracker=tracker,
                                   config_path=None)  # No caching for debugging

        reports.append(dict(detection=public_vars(detection)))

        # XXX: CodeCarbon aggregates per-task duration and emissions when
        # invoked multiple times with the same task name.  There is no method
        # to clear this data, so we use a little hack here.
        if hasattr(tracker, '_tasks'):
            tracker._tasks = {}

    dump(aggregate(reports), stdout, indent=2)

def main_report(args):
    report = None
    with open(args.file) as fp:
        report = load_json(fp)

    data = normalize(report, ['task', 'model'])
    with option_context('display.precision', args.float_precision,
                        'display.max_colwidth', None):
        if args.seperator:
            data.to_csv(stdout, index=False, sep=args.seperator)
        else:
            print(f'{data.to_string(index=False)}')


def main():
    parser = ArgumentParser('fehlernen')
    subparsers = parser.add_subparsers(metavar='subcommand')

    train_common = ArgumentParser(add_help=False)
    train_common.add_argument('--include-regexp', action='append', metavar='REGEXP',
                              help='only run models matching REGEXP')
    train_common.add_argument('--exclude-regexp', action='append', metavar='REGEXP',
                              help='do not run models matching REGEXP')

    train_common.add_argument('config', help='the configuration file to use')

    train_test = subparsers.add_parser('train-test', aliases=['train'],
                                       parents=[train_common],
                                       help='train once with a train/test split')
    train_test.add_argument('--explain', action='store_true',
                            help='generate explanations for trained models')
    train_test.add_argument('--dump-test-data', metavar='FILE', default=None,
                            help='dump test data to FILE.')
    train_test.add_argument('--dump-test-faulty-column', metavar='NAME',
                            default='is faulty',
                            help='use NAME for the column indicating faultyness')
    train_test.add_argument('--dump-test-mode-column', metavar='NAME',
                            default='mode',
                            help='use NAME for the column indicating (fault) modes')
    train_test.set_defaults(command=main_train_test)


    validate = subparsers.add_parser('cross-validate', aliases=['validate'],
                                     parents=[train_common],
                                     help='train with cross-validation')
    validate.add_argument('--splits', default=5, type=int, metavar='N',
                          help='split into N folds')
    validate.set_defaults(command=main_cross_validate)



    report = subparsers.add_parser('format-report', aliases=['report'],
                                   help='pretty-print training/cross-validation results')

    report.add_argument('file', help='the report JSON file to interpret')
    report.add_argument('--seperator', '-s', metavar='SEP', default=None,
                        help='use SEP to separate columns')
    report.add_argument('--float-precision', '-p',
                        metavar='N', type=int, default=6,
                        help='use up to N digits for floating point numbers')
    report.set_defaults(command=main_report)

    args = parser.parse_args()
    args.command(args)


if __name__ == '__main__':
    main()
