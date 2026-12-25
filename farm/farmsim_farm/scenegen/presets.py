"""
presets.py -- one-click starting points for a field (crop + rows + soil profile).

Picking a preset in the studio fills these keys of the field; everything stays
editable afterwards. Values are typical agronomic numbers, kept a little
coarse where the real crop is so dense that a full-density field would be
millions of plants (noted in `note`).
"""

PRESETS = {
    'potato_ridges': {
        'label': 'Potato — ridges, 0.75 m',
        'crop': {'potato': 1.0},
        'rows': {'spacing_m': 0.75, 'plant_spacing_m': [0.28, 0.38], 'headland_m': 4, 'jitter_m': 0.02},
        'profile': {'type': 'ridges', 'height_m': 0.18, 'top_width_m': 0.2, 'base_width_m': 0.75, 'noise_m': 0.02},
        'ground': 'soil_dry',
    },
    'maize': {
        'label': 'Maize / corn — 0.75 m rows',
        'crop': {'maize': 1.0},
        'rows': {'spacing_m': 0.75, 'plant_spacing_m': [0.16, 0.24], 'headland_m': 4, 'jitter_m': 0.02},
        'profile': {'type': 'flat'},
        'ground': 'soil_dry',
    },
    'soybean': {
        'label': 'Soybean — 0.5 m rows',
        'crop': {'soybean': 1.0},
        'rows': {'spacing_m': 0.5, 'plant_spacing_m': [0.07, 0.12], 'headland_m': 4, 'jitter_m': 0.015},
        'profile': {'type': 'flat'},
        'ground': 'soil_dry',
    },
    'sugarcane_furrows': {
        'label': 'Sugarcane — furrows, 1.5 m',
        'crop': {'sugarcane': 1.0},
        'rows': {'spacing_m': 1.5, 'plant_spacing_m': [0.4, 0.6], 'headland_m': 6, 'jitter_m': 0.04},
        'profile': {'type': 'furrows', 'height_m': 0.2, 'top_width_m': 0.25, 'base_width_m': 0.9, 'noise_m': 0.03},
        'ground': 'soil_dry',
    },
    'wheat': {
        'label': 'Wheat / cereals — 0.25 m drills',
        'crop': {'wheat': 1.0},
        'rows': {'spacing_m': 0.25, 'plant_spacing_m': [0.08, 0.14], 'headland_m': 3, 'jitter_m': 0.01},
        'profile': {'type': 'flat'},
        'ground': 'soil_dry',
        'note': 'real drills are ~0.125 m with plants every 2-3 cm; this is thinned to stay simulable',
    },
    'lettuce_beds': {
        'label': 'Lettuce / vegetables — raised beds',
        'crop': {'lettuce': 1.0},
        'rows': {'spacing_m': 0.4, 'plant_spacing_m': [0.28, 0.34], 'headland_m': 3, 'jitter_m': 0.015},
        'profile': {'type': 'flat'},
        'ground': 'soil_wet',
        'note': 'for beds of several rows, set rows.spacing to the bed pitch and trace or generate the bed rows',
    },
    'strawberry_beds': {
        'label': 'Raised beds, 1.5 m (one row per bed)',
        'crop': {'lettuce': 1.0},
        'rows': {'spacing_m': 1.5, 'plant_spacing_m': [0.25, 0.35], 'headland_m': 3, 'jitter_m': 0.03},
        'profile': {'type': 'beds', 'height_m': 0.2, 'top_width_m': 0.8, 'base_width_m': 1.2, 'noise_m': 0.02},
        'ground': 'soil_wet',
    },
}
