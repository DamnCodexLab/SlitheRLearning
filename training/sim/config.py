from pathlib import Path

REPO = Path(__file__).resolve().parents[2]   # model paths in sim configs are relative to the repo root


def load_sim_config(path):
    """Environment keyword arguments from a calibrated sim config (sysid identify export).

    Returns {'model': <absolute .xml path>, 'randomize': <randomization ranges>}."""
    import yaml
    with open(path, encoding='utf-8') as f:
        data = yaml.safe_load(f)
    model = Path(data['model'])
    if not model.is_absolute():
        model = REPO / model
    if not model.exists():
        raise FileNotFoundError(model)
    return {'model': str(model), 'randomize': data.get('randomize') or True}
