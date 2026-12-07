"""Pinned inputs of Phase 6: the two ontology files (verification 1.5) and the OWL toolchain (6.1).

Single source of truth for the values the setup script and the survey check. The setup script
(scripts/p6/setup_container.sh) repeats the toolchain values in shell; tests/test_p6_setup.py
checks that both files agree, so the container can be rebuilt from one commit.
"""
from dataclasses import dataclass
from pathlib import Path

# Toolchain (6.1, approved 2026-11-16).
JDK_APT_PACKAGE = "openjdk-17-jre-headless"  # Ubuntu 24.04 (noble) archive, aarch64
ROBOT_VERSION = "v1.9.11"
ROBOT_URL = "https://github.com/ontodev/robot/releases/download/v1.9.11/robot.jar"
ROBOT_SHA256 = "53cd275c8e4c0dad1fc2c1c34174876795cd7d6b6926e1444adcbb0cb3c7ab26"
ROBOT_SIZE = 82708624
ROBOT_JAR = "/opt/robot/robot.jar"  # inside the container loco-p6onto
# Bundled libraries, read from the pom.xml files at tag v1.9.11 (robot-core/pom.xml, pom.xml).
ROBOT_BUNDLED = {
    "owlapi": "4.5.29",
    "elk-owlapi": "0.6.0",
    "hermit": "1.4.5.456",
    "jfact": "4.0.4",
    "whelk-owlapi": "1.2.1",
    "jena-arq": "3.17.0",
    "obographs-owlapi": "0.3.2",
}

CONTAINER = "loco-p6onto"
IMAGE = "loco-belief:dev"


@dataclass(frozen=True)
class OntologySource:
    key: str
    filename: str
    size: int
    sha256: str
    ontology_iri: str
    version_iri: str
    own_prefix: str  # IRI prefix of the ontology's own classes (chains use these only)

    def path(self, repo_root: Path) -> Path:
        return Path(repo_root) / "data" / "raw" / "ontologies" / self.filename


OBO = "http://purl.obolibrary.org/obo/"

ONTOLOGIES = {
    "doid": OntologySource(
        key="doid",
        filename="doid.owl",
        size=28804846,
        sha256="7b80ccc70f5d84e7bf3dd93fd2a2f3883506076e35f592bd750490708bb5ab1f",
        ontology_iri=OBO + "doid.owl",
        version_iri=OBO + "doid/releases/2026-09-30/doid.owl",
        own_prefix=OBO + "DOID_",
    ),
    # Added 2026-11-17 (option b): doid.owl imports ext.owl, which imports 14 term
    # modules; doid-merged.owl is the same release with that import closure merged (verification
    # 1.5 addendum). Same tag path as doid.owl.
    "doid-merged": OntologySource(
        key="doid-merged",
        filename="doid-merged.owl",
        size=31149648,
        sha256="292972e4e1b9610d4b7243327176d442a27cc802a640e8da2540eba969b0310a",
        ontology_iri=OBO + "doid/doid-merged.owl",
        version_iri=OBO + "doid/releases/2026-09-30/doid-merged.owl",
        own_prefix=OBO + "DOID_",
    ),
    "mondo": OntologySource(
        key="mondo",
        filename="mondo.owl",
        size=254759953,
        sha256="cbf3e02cc0aefed4fa6925162a5b1d1a48fbf0418586341967d5fd68fd7185d1",
        ontology_iri=OBO + "mondo.owl",
        version_iri=OBO + "mondo/releases/2026-10-06/mondo.owl",
        own_prefix=OBO + "MONDO_",
    ),
}
