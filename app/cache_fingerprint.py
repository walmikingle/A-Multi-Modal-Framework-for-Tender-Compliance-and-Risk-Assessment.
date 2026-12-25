import hashlib
import json


def create_config_fingerprint(config_dict):
    """
    Produce a stable MD5 fingerprint for a configuration dictionary.
    Keys are sorted to ensure deterministic output.
    """
    serialized = json.dumps(config_dict, sort_keys=True)
    return hashlib.md5(serialized.encode("utf-8")).hexdigest()
