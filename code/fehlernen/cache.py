# MIT License

# Copyright (c) 2025 Hannes Lipusch <lipusch@student.tugraz.at>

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

from hashlib import sha1
from json import dumps
from os.path import exists
from pathlib import Path
import joblib



def _hash_bytes(data: bytes) -> str:
	return sha1(data).hexdigest()


def _hash_dict(d: dict) -> str:
	return _hash_bytes(dumps(d, sort_keys=True, default=str).encode())


def _config_bytes(path: str) -> bytes:
	with open(path, 'rb') as fp:
		return fp.read()


def model_cache_dir():
	root = Path(__file__).parent.parent.parent / 'cache' / 'models'
	root.mkdir(parents=True, exist_ok=True)
	return str(root)


def model_cache_key(model, config_path: str, task: str, random_state: int) -> str:
	if config_path is None:
		return None
	
	cache_data = {
		"model_signature": model.get_cache_signature(),
		"random_state": random_state
	}
	
	config_bytes = _config_bytes(config_path)
	cache_dict_bytes = _hash_dict(cache_data).encode()
	
	return _hash_bytes(cache_dict_bytes + config_bytes)


def model_cache_path(model, config_path: str, task: str, random_state: int) -> str:
	key = model_cache_key(model, config_path, task, random_state)
	if key is None:
		return None
	
	cache_dir = Path(model_cache_dir())
	
	return str(cache_dir / f'{model.name}-{task}-{key}.joblib')


def load_cached_model(model, config_path: str, task: str, random_state: int):
	if config_path is None:
		return None
	
	path = model_cache_path(model, config_path, task, random_state)
	if not exists(path):
		return None
	
	try:
		payload = joblib.load(path)
		return payload.get('model')
	except Exception:
		return None


def save_cached_model(model, fitted, config_path: str, task: str, random_state: int):
	if config_path is None:
		return
	
	path = model_cache_path(model, config_path, task, random_state)
	try:
		joblib.dump({'model': fitted}, path)
	except Exception:
		pass

