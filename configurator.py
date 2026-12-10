"""
nanoGPT-style configurator (missing from the authors' release; reconstructed).

Usage:
    python path_finding_llm_train.py path/to/config.py --batch_size=32 --compile=False

Exec'd inside the training script's globals: a positional arg is a python file
to exec; --key=value overrides an existing global (literal_eval'd).
"""
import sys
from ast import literal_eval

for arg in sys.argv[1:]:
    if '=' not in arg:
        assert not arg.startswith('--'), f"bad arg {arg}"
        config_file = arg
        print(f"Overriding config with {config_file}:")
        with open(config_file) as f:
            print(f.read())
        exec(open(config_file).read())
    else:
        assert arg.startswith('--'), f"bad arg {arg}"
        key, val = arg.split('=', 1)
        key = key[2:]
        if key in globals():
            try:
                attempt = literal_eval(val)
            except (SyntaxError, ValueError):
                attempt = val
            if globals()[key] is not None and attempt is not None:
                assert type(attempt) == type(globals()[key]) or (
                    isinstance(globals()[key], (int, float)) and isinstance(attempt, (int, float))
                ), f"type mismatch for {key}: {type(attempt)} vs {type(globals()[key])}"
            print(f"Overriding: {key} = {attempt}")
            globals()[key] = attempt
        else:
            raise ValueError(f"Unknown config key: {key}")
