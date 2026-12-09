"""Numbers of menger's reference artifacts (`reference/`) that several tests assert."""

# The scenes of `reference/dsl-corpus.json`, among them CubeToTesseract
# (usability review 2026-10, F124), Plinth (menger#156), TesseractToPenteract (menger#162),
# HexeractTurning (menger#163), SunKeyLight (menger#158), PenteractFold (menger#164),
# PenteractSpongeBreath (menger#166). DimensionLadder (menger#160) left the corpus when it moved
# to its own package, examples.dsl.ladder (menger#184). NarrowFieldOfView came with Camera.fov
# (menger#201). ColouredTesseract and ColouredPenteractSponge came with the vertex colouring
# (menger#192).
EXPECTED_CORPUS_SCENES = 43
