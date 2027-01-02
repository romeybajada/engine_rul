"""rul-kg: the knowledge layer as a release (Sessions 07-08, tasks 3, 4 and 6; ADR 0004).

    rul-kg build     write the store kg/build/cmapss.nt from the notebook's tables and the data files
    rul-kg count     triples, instances per class, the release and the store's SHA-256
    rul-kg check     what make ci runs: build from nothing, build again, require the same SHA-256, then answer every
                     competency question in kg/questions.yaml from the store as written
    rul-kg validate  check the store against the shapes in kg/shapes.ttl

build_kb is notebook Section 7's, unchanged (ADR 0001). Around it: the engine counts come from the data files, not
the readme; the graph states its release (kg/schema.yaml), each fault mode's symptoms (release 1.1) and, for every
resource, the sources it came from (kg/sources.yaml). The store is N-Triples in sorted order, so the same knowledge always gives the same SHA-256.
"""
import argparse
import hashlib
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml
from rdflib import OWL, RDF, RDFS, XSD, Graph, Literal, Namespace
from rdflib.namespace import DCTERMS, SH

from engine_rul.data import REGIMES, SENSOR_TABLE, SUBSETS, assign_regime, load_cmapss

logger = logging.getLogger(__name__)

SCHEMA_PATH = Path("kg/schema.yaml")
QUESTIONS_PATH = Path("kg/questions.yaml")
SHAPES_PATH = Path("kg/shapes.ttl")
SOURCES_PATH = Path("kg/sources.yaml")
STORE_PATH = Path("kg/build/cmapss.nt")

# ---- notebook Section 7, unchanged ----
CM = Namespace("http://example.org/cmapss#")
README_ENGINES = {"FD001": (100, 100), "FD002": (260, 259), "FD003": (100, 100), "FD004": (248, 249)}   # (train, test) as the readme states
FAULT_MODES = {"HPCDegradation": ("HPC degradation", "HPC"), "FanDegradation": ("Fan degradation", "Fan")}
SUBSET_FAULTS = {"FD001": ["HPCDegradation"], "FD002": ["HPCDegradation"], "FD003": ["HPCDegradation", "FanDegradation"],
                 "FD004": ["HPCDegradation", "FanDegradation"]}
ROLE_CLASS = {"health": CM.HealthSensor, "condition": CM.RegimeSensor, "control": CM.ControlSensor}


def build_kb(engine_counts) -> Graph:
    g = Graph(); g.bind("cm", CM)
    for cls in ["HealthSensor", "RegimeSensor", "ControlSensor"]:
        g.add((CM[cls], RDFS.subClassOf, CM.Sensor))
    for comp in ["Fan", "LPC", "HPC", "Burner", "HPT", "LPT"]:
        g.add((CM[comp], RDF.type, CM.Component)); g.add((CM[comp], RDFS.label, Literal(comp)))
    for col, r in SENSOR_TABLE.iterrows():
        s = CM[col]
        g.add((s, RDF.type, ROLE_CLASS[r.role])); g.add((s, CM.column, Literal(col))); g.add((s, CM.symbol, Literal(r.symbol)))
        g.add((s, RDFS.comment, Literal(r.description))); g.add((s, CM.unit, Literal(r.unit)))
        for comp in filter(None, r.observes.split(";")):
            g.add((s, CM.observes, CM[comp]))
    for i, r in REGIMES.iterrows():
        n = CM[f"regime{i}"]
        g.add((n, RDF.type, CM.FlightRegime))
        for p, v in [("altitudeKft", r.altitude_kft), ("mach", r.mach), ("tra", r.tra)]:
            g.add((n, CM[p], Literal(f"{float(v):g}", datatype=XSD.decimal)))
    for k, (label, comp) in FAULT_MODES.items():
        g.add((CM[k], RDF.type, CM.FaultMode)); g.add((CM[k], RDFS.label, Literal(label))); g.add((CM[k], CM.affects, CM[comp]))
    for fd, (n_tr, n_te) in engine_counts.items():
        n = CM[fd]
        g.add((n, RDF.type, CM.SubDataset))
        g.add((n, CM.trainEngines, Literal(n_tr, datatype=XSD.integer))); g.add((n, CM.testEngines, Literal(n_te, datatype=XSD.integer)))
        for i in (range(6) if fd in ("FD002", "FD004") else [0]):
            g.add((n, CM.hasRegime, CM[f"regime{i}"]))
        for f in SUBSET_FAULTS[fd]:
            g.add((n, CM.hasFaultMode, CM[f]))
    return g
# ---- end of notebook code ----

RELEASE = CM.knowledge
PREFIXES = {"cm": CM, "rdfs": RDFS}

# ---- knowledge 1.1: each fault mode's symptom directions (task E1's first step; D-21, D-22) ----
# A symptom is a health sensor that observes the component its fault mode affects, and the way it moves as that
# component wears: in at least SYMPTOM_SHARE of the fault mode's training engines, the mean of the last TREND_CYCLES
# cycles is above (up) or below (down) the mean of the first. HPC from every FD001 training engine (HPC only). Fan from
# the FD003 training engines whose P30 rises: the others behave as FD001 does, so these are taken to be the fan
# faults. That is an inference; FD003 does not label its engines. Each symptom names its own source.
SYMPTOM_SHARE = 0.9
TREND_CYCLES = 15
# T50 rises in every HPC engine too, but it observes the LPT, so it is not an HPC symptom under this rule (ADR 0005).
SYMPTOMS = [   # (fault mode, sensor, direction, source in kg/sources.yaml)
    ("HPCDegradation", "s3", "up", "fd001-trends"),      # T30
    ("HPCDegradation", "s7", "down", "fd001-trends"),    # P30
    ("HPCDegradation", "s11", "up", "fd001-trends"),     # Ps30
    ("HPCDegradation", "s12", "down", "fd001-trends"),   # phi
    ("HPCDegradation", "s17", "up", "fd001-trends"),     # htBleed
    ("FanDegradation", "s8", "up", "fd003-fan-split"),   # Nf
    ("FanDegradation", "s13", "up", "fd003-fan-split"),  # NRf
    ("FanDegradation", "s15", "down", "fd003-fan-split"),  # BPR
]


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def engine_counts(d) -> dict:
    """(train, test) engines per sub-dataset, counted in the data files: the readme's FD004 counts are swapped."""
    n = d.groupby(["subset", "part"]).engine.nunique()
    return {fd: (int(n[fd, "train"]), int(n[fd, "test"])) for fd in SUBSETS}


def regimes_flown(d) -> dict:
    """The regimes each sub-dataset's flights fall in, by the notebook's assign_regime."""
    d = d.assign(regime=assign_regime(d))
    return {fd: sorted(int(r) for r in rs) for fd, rs in d.groupby("subset").regime.unique().items()}


def add_sources(g, sources):
    """Each source as a resource, and every resource of a class a source gives facts about pointing to it."""
    for src in sources:
        node = CM[f"source/{src['id']}"]
        g.add((node, RDF.type, CM.Source))
        g.add((node, RDFS.label, Literal(src["title"])))
        g.add((node, CM.retrieved, Literal(str(src["retrieved"]), datatype=XSD.date)))
        for cls in src["gives"]:
            for s in set(g.subjects(RDF.type, CM[cls])) | {s for sub in g.subjects(RDFS.subClassOf, CM[cls])
                                                           for s in g.subjects(RDF.type, sub)}:
                g.add((s, DCTERMS.source, node))
    return g


def add_symptoms(g, symptoms=SYMPTOMS):
    """Each symptom as its own resource, so that it can carry its own source."""
    for fault, col, direction, source in symptoms:
        node = CM[f"symptom/{fault}-{col}"]
        g.add((node, RDF.type, CM.Symptom))
        g.add((node, CM.faultMode, CM[fault]))
        g.add((node, CM.sensor, CM[col]))
        g.add((node, CM.direction, Literal(direction)))
        g.add((node, DCTERMS.source, CM[f"source/{source}"]))
    return g


def trends(d, engines=None) -> pd.DataFrame:
    """Per training engine, the health sensors' mean over the last TREND_CYCLES cycles minus the first."""
    cols = list(SENSOR_TABLE.index[SENSOR_TABLE.role == "health"])
    d = d[d.part == "train"].sort_values(["engine", "cycle"])
    if engines is not None:
        d = d[d.engine.isin(engines)]
    by_engine = d.groupby("engine")[cols]
    return by_engine.tail(TREND_CYCLES).groupby(d.engine).mean() - by_engine.head(TREND_CYCLES).groupby(d.engine).mean()


def fault_mode_trends(d) -> dict:
    """The training engines of each fault mode, as trends: HPC from FD001; fan from FD003's engines whose P30 rises."""
    fd003 = trends(d[d.subset == "FD003"])
    return {"HPCDegradation": trends(d[d.subset == "FD001"]), "FanDegradation": fd003[fd003.s7 > 0]}


def direction_share(d, direction) -> pd.DataFrame:
    """The share of each fault mode's training engines in which each health sensor moves that way (rows: fault
    modes). Up and down are counted separately: a sensor that does not move (epr and farB in FD001) is neither."""
    sign = 1 if direction == "up" else -1
    return pd.DataFrame({f: (sign * t > 0).mean() for f, t in fault_mode_trends(d).items()}).T


def build(d=None, counts=None) -> Graph:
    """The release: build_kb from the notebook's tables and the engine counts, with its version, symptoms and sources."""
    counts = counts or engine_counts(load_cmapss() if d is None else d)
    g = build_kb(counts)
    g.bind("dct", DCTERMS)
    g.add((RELEASE, RDF.type, CM.KnowledgeRelease))
    g.add((RELEASE, OWL.versionInfo, Literal(load_yaml(SCHEMA_PATH)["version"])))
    add_symptoms(g)
    return add_sources(g, load_yaml(SOURCES_PATH)["sources"])


def store_text(g) -> str:
    """The graph as sorted N-Triples, so that the same graph always gives the same file and SHA-256."""
    return "\n".join(sorted(line for line in g.serialize(format="nt").splitlines() if line.strip())) + "\n"


def save_store(g, path=STORE_PATH) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(store_text(g))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(d=None) -> dict:
    """The release and the store's SHA-256, as the store would be written from the working tree (no file needed)."""
    return {"kg_version": load_yaml(SCHEMA_PATH)["version"],
            "kg_sha256": hashlib.sha256(store_text(build(d)).encode()).hexdigest()}


def open_store(path=STORE_PATH) -> Graph:
    g = Graph(); g.bind("cm", CM)
    return g.parse(path, format="nt")


def answer(g, question) -> dict:
    """A competency question's answer from the graph, as {answer: sorted items}."""
    found = {}
    for row in g.query(question["sparql"], initNs=PREFIXES):
        found.setdefault(str(row["answer"]), set()).add(str(row["item"]))
    return {k: sorted(v) for k, v in found.items()}


def expected(question) -> dict:
    return {str(k): sorted(str(i) for i in v) for k, v in question["expected"].items()}


def ask(g) -> int:
    failures = 0
    print(f"{'question':<9} {'answers':>7} {'items':>5} {'expected':>8}  result")
    for q in load_yaml(QUESTIONS_PATH)["questions"]:
        found, want = answer(g, q), expected(q)
        failures += found != want
        print(f"{q['id']:<9} {len(found):>7} {sum(map(len, found.values())):>5} {sum(map(len, want.values())):>8}  "
              f"{'as expected' if found == want else f'DIFFERENT: {found}'}")
    return 1 if failures else 0


def check() -> int:
    """Build the store from nothing, build it again, require the same SHA-256, then answer from the store on disk."""
    d = load_cmapss()
    STORE_PATH.unlink(missing_ok=True)
    first = save_store(g := build(d))
    second = save_store(build(d))
    version = load_yaml(SCHEMA_PATH)["version"]
    print(f"release {version}: {len(g)} triples; sha256 {first[:16]}, then {second[:16]}")
    if first != second:
        print("A second build changed the store.", file=sys.stderr)
        return 1
    return ask(open_store())


def validate(g=None) -> int:
    """Check the graph against the shapes. Returns 0 when it conforms, 1 when it does not."""
    from pyshacl import validate as shacl_validate

    g = g if g is not None else (open_store() if STORE_PATH.exists() else build())
    shapes = Graph().parse(SHAPES_PATH, format="turtle")
    conforms, report, _ = shacl_validate(g, shacl_graph=shapes, inference="none")
    results = sorted((str(report.value(r, SH.focusNode)).removeprefix(str(CM)),
                      str(report.value(r, SH.resultPath) or "").removeprefix(str(CM)),
                      str(report.value(r, SH.resultMessage)))
                     for r in report.subjects(RDF.type, SH.ValidationResult))
    print(f"{len(g)} triples checked against {SHAPES_PATH}")
    print(f"conforms: {'yes' if conforms else 'no'}; {len(results)} violations")
    for focus, path, message in results:
        print(f"  {focus:<16} {path:<14} {message}")
    return 0 if conforms else 1


def count(g) -> None:
    print(f"{'triples':<20} {len(g):>5}")
    for cls in ["Component", "HealthSensor", "RegimeSensor", "ControlSensor", "FaultMode", "Symptom", "FlightRegime",
                "SubDataset", "Source"]:
        print(f"{cls:<20} {len(set(g.subjects(RDF.type, CM[cls]))):>5}")
    print(f"{'release':<20} {g.value(RELEASE, OWL.versionInfo):>5}")
    print(f"{'sha256':<20} {hashlib.sha256(STORE_PATH.read_bytes()).hexdigest()[:16]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="The knowledge layer as a release.")
    parser.add_argument("command", choices=["build", "count", "check", "validate"])
    args = parser.parse_args(argv)
    logging.basicConfig(level="WARNING")
    if args.command == "build":
        sha = save_store(build())
        print(f"wrote {STORE_PATH}; sha256 {sha[:16]}")
        return 0
    if args.command == "check":
        return check()
    if args.command == "validate":
        return validate()
    if not STORE_PATH.exists():
        print(f"No store yet at {STORE_PATH}: run make kg-build first.", file=sys.stderr)
        return 1
    count(open_store())
    return 0


if __name__ == "__main__":
    sys.exit(main())
