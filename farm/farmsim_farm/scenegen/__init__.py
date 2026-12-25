"""
scenegen -- generate a simulated field from a real-world region.

A scenario (scenarios/<id>/scenario.yaml) names a lon/lat bounding box, where
its elevation and imagery come from, and how to fill it from the asset
library (crop rows, weeds, props, ground textures). `build` turns it into a
field folder (farm/fields/<id>/) and a world (farm/worlds/<id>.sdf) that the
rest of farmsim uses exactly like a surveyed field:

    python -m farmsim_farm.scenegen build scenarios/<id>/scenario.yaml

The modules are layered, each usable on its own:

    geo      lon/lat <-> local metric frame (x east, y north, origin at bbox centre)
    spec     load / validate / save scenario.yaml
    sources  elevation + imagery fetchers (Kartverket, AWS Terrarium, Esri,
             Sentinel-2, your own GeoTIFF), resampled onto the local grid
    terrain  DEM grid -> textured mesh, heightmap npz, gz model
    assets   the asset library in farm/assets/ (+ placeholders.py)
    layout   seeded rows / plants / scatter placement
    meshio   small OBJ writer and instance baking
    export   writes the field folder and the world SDF
"""
