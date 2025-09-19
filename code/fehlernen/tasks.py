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

from collections import namedtuple
from collections.abc import Callable
from os.path import dirname, join
from typing import Optional, Sequence, Any, TypeVar, Dict, Tuple

from numpy import full
from pandas import read_csv
from pathlib import Path

from .measurement import start_task
from .cache import load_cached_model, save_cached_model
from .model import Model
from .utils import collect, collect_tuples
from .local_explanations import SHAPExplainer, LIMEExplainer, SampleSelector, ExplanationExporter


Data = namedtuple('Input', ['ok', 'ab', 'ok_c', 'ab_c'])
X = TypeVar('X')
y = TypeVar('y')


def get_data(config) -> Data:
    classes = {}
    rel = dirname(config['__file__'])

    for cls, files in config['data'].items():
        c = len(classes)
        data = collect(*[read_csv(join(rel, f), index_col=0) for f in files])
        
        classes[cls] = (data, full(data.shape[0], c))

    ok, ok_c = collect_tuples(*[classes[k] for k in classes if k.startswith('ok')])
    ab, ab_c = collect_tuples(*[classes[k] for k in classes if k.startswith('ab')])

    return Data(ok, ab, ok_c, ab_c)


def fault_detection(training_data: Data, test_data: Data,
                    models: Sequence[Model],
                    report: Callable[[str, y, y, dict], None],
                    random_state: int,
                    sample: Optional[Callable[[X, y], tuple[X, y]]]=None,
                    tracker: Any=None,
                    config_path: str | None = None,
                    explain: bool = False) -> Tuple[Callable[[str, y, y, dict], None], Dict[str, Any]]:
    if sample is None:
        sample = lambda *args: args

    train_ok, train_ab, train_ok_c, test_ok_c = training_data
    test_ok, test_ab, test_ok_c, test_ok_c = test_data

    train, labels = sample(collect(train_ok, train_ab),
                           collect(full(train_ok.shape[0], 1),
                                   full(train_ab.shape[0], -1)))
    test, expect = sample(collect(test_ok, test_ab),
                          collect(full(test_ok.shape[0], 1),
                                  full(test_ab.shape[0], -1)))

    trained_models = {}

    for model in models:
        if not model.is_detection:
            continue
        
        # Try to load from cache first
        mdl = None
        cached_model_loaded = False
        if config_path is not None:
            cached = load_cached_model(model, config_path, 'detection', random_state)
            if cached is not None:
                mdl = cached
                cached_model_loaded = True
        
        # If no cached model, instantiate and train a new one
        if mdl is None:
            print(f"  🔧 Training {model.name}")
            mdl = model.instantiate()
        if mdl is None:
            print(f"  ❌ Failed to instantiate {model.name} - skipping")
            continue
        elif cached_model_loaded:
            print(f"  💾 Loaded cached {model.name}")
            
        # Only train if we didn't load from cache
        training_duration = None
        training_energy = None
        training_emissions = None
        
        if not cached_model_loaded:
            train_ = (train_ok,) if model.is_outlier_detection else (train, labels)
            with start_task(f'{model}:detection:train', tracker) as training:
                mdl.fit(*train_)
            training_duration = training.get_duration()
            training_energy = training.get_energy()
            training_emissions = training.get_emissions()
        
        with start_task(f'{model}:detection:test', tracker) as testing:
            pred = mdl.predict(test)

        # Save to cache if we trained a new model
        if not cached_model_loaded and config_path is not None:
            save_cached_model(model, mdl, config_path, 'detection', random_state)
        trained_models[model.name] = mdl

        explainable_models= ['dt', 'rf', 'lr', 'mlp']
        if explain and any(model.name.startswith(p) for p in explainable_models):
            # Create a new sample selector for each model to ensure correct predictions
            model_sample_selector = SampleSelector(mdl, train, labels, test, expect)
            
            print(f"  📈 Generating XAI explanations for {model.name}")
            shap = SHAPExplainer(mdl, model.name, model_sample_selector, random_state)
            shap.explain(plots=True)
            
            lime = LIMEExplainer(mdl, model.name, model_sample_selector, random_state)
            lime.explain(plots=True)
            
            # Export explanations to JSON
            exporter = ExplanationExporter(
                model=mdl,
                model_name=model.name,
                sample_selector=model_sample_selector,
                shap_explainer=shap,
                lime_explainer=lime,
                random_state=random_state
            )
            
            # Create output path for JSON export
            export_dir = Path(__file__).parent / "local_explanations" / "results"
            output_path = export_dir / f"{model.name}_explanations_rs{random_state}.json"
            exporter.export_to_json(output_path)
            
            print(f"  ✅ XAI explanations completed for {model.name}")

        report(model.name, expect, pred,
               timing=dict(training=training_duration,
                           testing=testing.get_duration()),
               energy=dict(training=training_energy,
                           testing=testing.get_energy()),
               emissions=dict(training=training_emissions,
                              testing=testing.get_emissions()))



    return report


