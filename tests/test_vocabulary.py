"""The manifest-closure test (review 2026-10-14, msa#28): a regenerated reference manifest that
brings vocabulary this agent does not handle fails here, instead of the agent silently ignoring
it (the five regular polytopes went six days without facts). Adding a name below is the
decision that the agent handles it, or deliberately ignores it."""

from __future__ import annotations

import json
import re

from core import vocabulary

# Every top-level section the agent reads or has decided it does not need.
KNOWN_SECTIONS = {
    "schemaVersion", "contentRevision", "scalaVersion", "optixJniVersion", "minDriverVersion",
    "conventions", "objects", "enums", "sceneComposition", "materials", "lights", "placement",
    "colorPresets", "plane", "planeAxes", "cameraPath", "cameraPathHelpers", "renderSettings",
    "renderSettingsPresets", "proceduralPresets", "productCaps", "compileSurface",
}
KNOWN_TRAITS = {"holed", "positioned"}
KNOWN_PRESET_EFFECTS = {"modulates", "replaces"}


def test_no_manifest_section_is_unknown_to_the_agent():
    assert set(vocabulary.MANIFEST) <= KNOWN_SECTIONS


def test_no_type_trait_is_unknown_to_the_agent():
    traits = {
        trait for t in vocabulary.MANIFEST["objects"] + vocabulary.MANIFEST["lights"]
        for trait in t.get("traits", [])
    }
    assert traits <= KNOWN_TRAITS


def test_no_preset_effect_is_unknown_to_the_agent():
    effects = {p["effect"] for p in vocabulary.MANIFEST["proceduralPresets"]}
    assert effects <= KNOWN_PRESET_EFFECTS


def test_the_vocabulary_is_read_from_the_manifest():
    assert "Icositetrachoron" in vocabulary.OBJECT_TYPES  # the polytopes that went missing
    assert set(vocabulary.POSITIONED_LIGHT_TYPES) == {"Point", "AreaLight"}
    assert {"Glass", "Film"} <= vocabulary.TRANSPARENT_MATERIALS
    assert vocabulary.REPLACING_PRESETS[11] == "xyz_rgb_local"
    assert "menger.dsl" in vocabulary.IMPORT_ROOTS
    assert "menger.spec" in vocabulary.IMPORT_ROOTS
    assert not hasattr(vocabulary, "IMPORT_EXACT")
    assert len(vocabulary.DSL_REVISION) == 64


# --- the dimension ladder's vocabulary in the generation rules (msa#67, grid cell G11) --------

_LADDER_TYPES = ("Cylinder", "Hypercube", "HypercubeSponge")
_LEVEL_CAPS = re.compile(r"N=(\d): (\d)")


def _rules() -> str:
    from core.generation import _RULES

    return _RULES


def _type_fields(section: str, name: str) -> set:
    entry = next(t for t in vocabulary.MANIFEST[section] if t["name"] == name)
    return {f["name"] for f in entry["fields"]}


def _convention(starts_with: str) -> str:
    return next(c for c in vocabulary.MANIFEST["conventions"] if c.startswith(starts_with))


def test_every_ladder_type_the_rules_teach_is_in_the_manifest():
    rules = _rules()
    for name in _LADDER_TYPES:
        assert f"`{name}" in rules, name
        assert name in vocabulary.OBJECT_TYPES, name
    composition = {t["name"] for t in vocabulary.MANIFEST["sceneComposition"]}
    assert {"PlaneRotation", "ProjectionSpec"} <= composition
    assert 'PlaneRotation("xw"' in rules
    assert "menger.spec" in vocabulary.IMPORT_ROOTS


def test_every_ladder_field_the_rules_name_is_in_the_manifest():
    rules = _rules()
    named = {
        "Cylinder": ("p0", "p1", "radius", "size", "rotation", "pos"),
        "HypercubeSponge": ("dimension", "level", "maxCentreCoordinates", "scale", "projection"),
        "Hypercube": ("dimension", "scale", "projection"),
        "Tesseract": ("scale",),
    }
    for type_name, fields in named.items():
        manifest_fields = _type_fields("objects", type_name)
        for field in fields:
            assert field in manifest_fields, (type_name, field)
            assert field in rules, field
    assert {"plane", "angle"} <= _type_fields("sceneComposition", "PlaneRotation")
    assert {"dimension", "planes"} <= _type_fields("sceneComposition", "ProjectionSpec")


def test_the_rules_level_caps_equal_the_manifests():
    manifest_caps = _LEVEL_CAPS.findall(_convention("HypercubeSponge:"))
    assert len(manifest_caps) == 5
    for dimension, cap in manifest_caps:
        assert f"N={dimension}: {cap}" in _rules(), (dimension, cap)


def test_the_rules_axes_and_dimension_range_equal_the_manifests():
    assert "x y z w v u t s" in _convention("nD view:")
    assert "x y z w v u t s" in _rules()
    hypercube_dimension = next(f for f in vocabulary.MANIFEST["objects"]
                               if f["name"] == "Hypercube")["fields"][0]
    assert (hypercube_dimension["min"], hypercube_dimension["max"]) == (4, 8)
    assert "N = 4 to 8" in _rules()


def test_the_rules_name_corpus_examples_that_exist():
    corpus = json.loads((vocabulary.MANIFEST_PATH.parent / "dsl-corpus.json").read_text("utf-8"))
    examples = {scene["name"] for scene in corpus["scenes"]}
    assert "CubeToTesseract" in examples and "`CubeToTesseract`" in _rules()
