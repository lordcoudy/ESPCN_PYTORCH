from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml


def write_settings(path, settings):
    """Publish a complete settings file in one replacement."""
    target = Path(path).resolve()
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', dir=target.parent, encoding='utf-8', delete=False) as stream:
            temporary = Path(stream.name)
            yaml.safe_dump(settings, stream, default_flow_style=False, sort_keys=False)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
