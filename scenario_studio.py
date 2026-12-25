#!/usr/bin/env python3
"""
scenario_studio.py -- design new simulated fields from real places, in the browser.

  python scenario_studio.py                     # http://127.0.0.1:8765
  python scenario_studio.py studio.port=9000 studio.open_browser=false

1. Region: find the place on the satellite map and draw the area to simulate.
2. Terrain: elevation + imagery (Kartverket / Norge i bilder in Norway, AWS
   Terrain Tiles + Esri elsewhere, or your own GeoTIFFs), previewed in 3D.
3. Fields & zones: draw crop fields (row direction, spacing, crop mix) and
   scatter zones (weeds, stones); paint density guides where it matters.
4. Generate: preview the random layout, then build farm/fields/<id>/ and
   farm/worlds/<id>.sdf, usable everywhere with farm.field=<id>.

Every scenario is a plain scenarios/<id>/scenario.yaml; the same build runs
without the UI:  python -m farmsim_farm.scenegen build scenarios/<id>/scenario.yaml
"""

import threading
import webbrowser

from farmsim_utils.config import parse
from farmsim_utils.paths import REPO


def main(argv=None):
    cfg, _ = parse(__doc__, 'scenario_studio.yaml', argv=argv)
    st = cfg['studio']
    try:
        import uvicorn
        from farmsim_farm.studio.server import create_app
    except ImportError as e:
        raise SystemExit(f'{e}\nInstall the studio extras: pip install -e ".[studio]"') from e
    from farmsim_farm.scenegen.assets import ASSETS_DIR
    from farmsim_farm.scenegen.placeholders import write_all
    if not any(ASSETS_DIR.glob('*/asset.yaml')):
        write_all(ASSETS_DIR)

    scenarios = REPO / st['scenarios_dir']
    scenarios.mkdir(parents=True, exist_ok=True)
    app = create_app(scenarios)
    url = f'http://{st["host"]}:{st["port"]}/'
    print(f'Scenario Studio on {url}  (scenarios in {scenarios}; Ctrl+C to stop)')
    if st.get('open_browser', True):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=st['host'], port=int(st['port']), log_level='warning')


if __name__ == '__main__':
    main()
