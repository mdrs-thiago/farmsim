# Shared models

Props for every field. All are visual-only, in metres, with the origin on the ground, and
resolve as `model://<name>` once `farm/models` is on `GZ_SIM_RESOURCE_PATH` (the scripts and
the launch file already do that).

`plants_disorganized` is the original weed mesh used by `world_gen` and stays the default.

## Weeds

Each folder has three variants (`meshes/0.obj` to `2.obj`) that share one texture. In `weed_rumex_crispus`
and `weed_rumex_japonicus`, variants 0 and 1 are leaf rosettes, and 2 also has the seed stalk.

To scatter them in recorded sessions:

```bash
python record_dataset.py record.weed_species=all
python record_dataset.py record.weed_species=weed_rumex_crispus,weed_stellaria_media
```

| Model | Species | Size | Triangles | License | Source |
| --- | --- | --- | --- | --- | --- |
| `weed_rumex_japonicus` | Japanese dock (Rumex japonicus) | 66 cm tall | 1,434 to 5,651 | CC0-1.0 | ffish.asia / floraZia.com, <https://sketchfab.com/3d-models/253f91f26ea84266a8b88a8c9cbc606a> |
| `weed_rumex_crispus` | Curly dock (Rumex crispus) | 63 cm tall | 1,434 to 5,651 | CC0-1.0 | ffish.asia / floraZia.com, <https://sketchfab.com/3d-models/aab0a196e68749c780eec9098ef9beca> |
| `weed_rumex_acetosa` | Common sorrel (Rumex acetosa) | 55 cm tall | 6,000 to 12,000 | CC0-1.0 | ffish.asia / floraZia.com, <https://sketchfab.com/3d-models/0b454a662a7a4a2890d3aec830ea2c75> |
| `weed_cirsium_japonicum` | Japanese thistle (Cirsium japonicum) | 57 cm tall | 5,000 | CC0-1.0 | ffish.asia / floraZia.com, <https://sketchfab.com/3d-models/c08288875ebe4d339421f02f70f0c58f> |
| `weed_plantago_asiatica` | Chinese plantain (Plantago asiatica) | 18 cm tall | 3,500 | CC0-1.0 | ffish.asia / floraZia.com, <https://sketchfab.com/3d-models/47413d9fb11b48b49ca93b9e526d9be8> |
| `weed_taraxacum_flowering` | Dandelion in flower (Taraxacum sp.) | 15 cm tall | 4,999 | CC0-1.0 | ffish.asia / floraZia.com, <https://sketchfab.com/3d-models/1cbd818a50c4404fb971fee0bcb45679> |
| `weed_commelina_communis` | Asiatic dayflower (Commelina communis) | 31 cm tall | 6,600 to 11,000 | CC0-1.0 | ffish.asia / floraZia.com, <https://sketchfab.com/3d-models/8df5aac71e624d9aa7e3cb0060557f8d> |
| `weed_stellaria_media` | Common chickweed (Stellaria media) | 16 cm tall | 5,500 to 8,800 | CC0-1.0 | ffish.asia / floraZia.com, <https://sketchfab.com/3d-models/aa77ead4494c444f9fa6a0b0c2b31ecb> |
| `weed_trifolium_repens` | White clover (Trifolium repens) | 15 cm tall | 12,456 to 14,454 | CC0-1.0 | ffish.asia / floraZia.com, <https://sketchfab.com/3d-models/98158fb9250c4a85a55925e69a220363> |
| `weed_beckmannia_syzigachne` | Slough grass (Beckmannia syzigachne) | 70 cm tall | 888 to 4,848 | CC0-1.0 (ears), BSD (leaves) | Ears: ffish.asia / floraZia.com, <https://sketchfab.com/3d-models/6c8e7a19e72f4ebaa6863785b90605ad>. Leaves: Welbert Filho (modelled for this project) |
| `weed_eleusine_indica` | Goosegrass (Eleusine indica) | 35 cm tall | 1,344 to 2,352 | BSD, same as farmsim | Welbert Filho (modelled for this project) |
| `weed_taraxacum` | Dandelion, leaves only (Taraxacum sp.) | 10 cm tall | 336 to 624 | Apache-2.0 | CropCraft, Romea, <https://github.com/Romea/cropcraft> |
| `weed_polygonum` | Knotgrass (Polygonum aviculare) | 11 cm tall | 618 to 1,212 | Apache-2.0 | CropCraft, Romea, <https://github.com/Romea/cropcraft> |
| `weed_portulaca` | Common purslane (Portulaca oleracea) | 4 cm tall | 762 to 2,046 | Apache-2.0 | CropCraft, Romea, <https://github.com/Romea/cropcraft> |

## Insects

Two poses each (`meshes/0.obj` and `1.obj`). `world_gen` does not place them: the fields are
one photogrammetry mesh, so there are no separate leaves to put them on. Include them by hand:

```xml
<include><uri>model://insect_spodoptera_frugiperda</uri><pose>2 0.4 0.1 0 0 0</pose></include>
```

| Model | Species | Size | Triangles | License | Source |
| --- | --- | --- | --- | --- | --- |
| `insect_spodoptera_frugiperda` | Fall armyworm larva (Spodoptera frugiperda) | 35 mm | 5,856 | BSD, same as farmsim | Welbert Filho (modelled for this project) |
| `insect_helicoverpa_armigera` | Cotton bollworm larva (Helicoverpa armigera) | 36 mm | 5,856 | BSD, same as farmsim | Welbert Filho (modelled for this project) |
| `insect_anticarsia_gemmatalis` | Velvetbean caterpillar (Anticarsia gemmatalis) | 36 mm | 5,856 | BSD, same as farmsim | Welbert Filho (modelled for this project) |
| `insect_agrotis_ipsilon` | Black cutworm larva (Agrotis ipsilon) | 42 mm | 2,724 | BSD, same as farmsim | Welbert Filho (modelled for this project) |
| `insect_aphid_colony` | Aphid colony, 5 to 11 individuals of about 2 mm | 14 mm | 1,440 to 3,168 | BSD, same as farmsim | Welbert Filho (modelled for this project) |
| `insect_coccinella_septempunctata` | Seven-spot ladybird (Coccinella septempunctata) | 9 mm | 2,022 | BSD, same as farmsim | Welbert Filho (modelled for this project) |
| `insect_euschistus_heros` | Neotropical brown stink bug (Euschistus heros) | 14 mm | 4,760 | CC-BY-4.0 | Shape: Welbert Filho (modelled for this project). Skin: photo "Euschistus heros 51414197" by Diogo Luiz, Wikimedia Commons, CC BY 4.0 |
| `insect_nezara_viridula` | Southern green stink bug (Nezara viridula) | 17 mm | 4,184 | CC-BY-SA-3.0 | Shape: Welbert Filho (modelled for this project). Skin: photo "Nezara viridula2" by Sandy Rae, Wikimedia Commons, CC BY-SA 3.0 |
| `insect_anthonomus_grandis` | Boll weevil (Anthonomus grandis), adapted from an acorn weevil | 8 mm | 6,000 | CC-BY-4.0 | "Acorn Weevil (Curculio)" by Peter_TR, <https://sketchfab.com/3d-models/1c488868adfe42fd85f1721c2f340749>. Snout shortened, recoloured |
| `insect_leptinotarsa_decemlineata` | Colorado potato beetle (Leptinotarsa decemlineata) | 12 mm | 6,000 | CC-BY-4.0 | "Leptinotarsa decemlineata" by DiNArDa (disc3d), <https://sketchfab.com/3d-models/4c23e2622a8749979f49ad1632cab94d> |
| `insect_chorthippus_biguttulus` | Bow-winged grasshopper (Chorthippus biguttulus) | 27 mm | 6,000 | CC0-1.0 | DiNArDa (disc3d), <https://sketchfab.com/3d-models/c6477f41cdea42e89acd2b9352562c42> |
| `insect_gryllotalpa_orientalis` | Oriental mole cricket (Gryllotalpa orientalis) | 38 mm | 6,000 | CC0-1.0 | ffish.asia / floraZia.com, <https://sketchfab.com/3d-models/acaa7ae41665434bb5abf76335c295db> |
| `insect_arion_rufus` | Red slug (Arion rufus) | 60 mm | 3,000 | CC-BY-4.0 | "Arion rufus" by BrandonHolt, <https://sketchfab.com/3d-models/1777b0ce4ecb420193fe12f2cd597ebe>. Recoloured |

## Changes to the originals

The scanned models were cleaned (colour card and roots removed), scaled to a usual real size,
decimated and brightened. Sizes are typical values we chose, not measurements of the scanned plant.
Each license above covers only its own folder.
