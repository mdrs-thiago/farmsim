"""Weed scattering (world_gen.add_weeds) and the shared models in farm/models.
No simulator: only the generated SDF and the files it points to."""

import random
import xml.etree.ElementTree as ET

import pytest
import yaml

from farmsim_farm import world_gen
from farmsim_farm.fields import SHARED_MODELS_DIR

MODELS = sorted(p for p in SHARED_MODELS_DIR.iterdir() if p.name.startswith(('weed_', 'insect_')))


@pytest.fixture
def rows_file(tmp_path):
    rows = {'rows': [{'id': i, 'points': [[0.0, -1.5 * i], [60.0, -1.5 * i]]} for i in range(6)]}
    path = tmp_path / 'rows.yaml'
    path.write_text(yaml.safe_dump(rows))
    return path


def scatter(rows_file, species, seed=3):
    world = ET.Element('world')
    n = world_gen.add_weeds(world, rows_file, random.Random(seed), n_weeds_range=(40, 40),
                            heightmap=lambda x, y: 0.0,
                            catalogue=world_gen.weed_catalogue(species))
    assert n == len(world.findall('model')) == 40
    return world


def resolve(uri):
    assert uri.startswith('model://')
    return SHARED_MODELS_DIR / uri[len('model://'):]


def test_default_is_still_the_acanthus(rows_file):
    uris = {e.text for e in scatter(rows_file, '').iter('uri')}
    assert uris == {world_gen.WEED_MESH_URI}


def test_species_only_change_the_look(rows_file):
    world = scatter(rows_file, 'all')
    files = [e.text for tag in ('uri', 'albedo_map') for e in world.iter(tag)]
    assert len(files) == 80 and all(resolve(u).is_file() for u in files)
    assert len({resolve(e.text).parts[-3] for e in world.iter('uri')}) > 1
    assert all(m.find('static').text == 'true' for m in world.findall('model'))


def test_species_can_be_picked(rows_file):
    name = next(p.name for p in MODELS if p.name.startswith('weed_'))
    assert all(name in e.text for e in scatter(rows_file, name).iter('uri'))
    with pytest.raises(ValueError, match='unknown weed species'):
        world_gen.weed_catalogue('weed_nope')


@pytest.mark.parametrize('model', MODELS, ids=lambda p: p.name)
def test_model_files(model):
    sdf = ET.parse(model / 'model.sdf').getroot()
    assert sdf.find('model').get('name') == model.name
    for tag in ('uri', 'albedo_map'):
        assert resolve(sdf.find(f'.//{tag}').text).is_file()
    assert 'License:' in ET.parse(model / 'model.config').getroot().find('description').text
