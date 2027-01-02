"""The knowledge layer (Sessions 07-08, tasks 3, 4 and 6; ADR 0004): the competency questions in SPARQL, the shapes,
and the checks a shape cannot make because they compare the graph with the data files."""
import hashlib

import pytest
from rdflib import RDF, RDFS, XSD, Graph, Literal
from rdflib.namespace import DCTERMS

from engine_rul.config import load_config
from engine_rul.data import SENSOR_TABLE, assign_regime, get_raw, holdout_sha256, load_cmapss
from engine_rul.kb import (CM, FAULT_MODES, QUESTIONS_PATH, README_ENGINES, SOURCES_PATH, SYMPTOM_SHARE, SYMPTOMS,
                           answer, build, direction_share, engine_counts, expected, fault_mode_trends, fingerprint, load_yaml,
                           regimes_flown, save_store, validate)


@pytest.fixture(scope="module")
def data():
    return load_cmapss()


@pytest.fixture(scope="module")
def kb(data):
    return build(data)


def broken(kb, remove=(), add=()):
    g = Graph()
    for t in kb:
        g.add(t)
    for t in remove:
        g.remove(t)
    for t in add:
        g.add(t)
    return g


@pytest.mark.parametrize("question", load_yaml(QUESTIONS_PATH)["questions"], ids=lambda q: q["id"])
def test_the_competency_question_gives_its_expected_answer(kb, question):
    assert answer(kb, question) == expected(question)


def test_a_second_build_gives_the_same_store(data, tmp_path):
    assert save_store(build(data), tmp_path / "a.nt") == save_store(build(data), tmp_path / "b.nt")


# The fingerprint each MLflow run is tagged with (task 16) is the one a release tag records.
def test_the_fingerprint_a_run_is_tagged_with_is_the_stores(data, tmp_path):
    assert fingerprint(data)["kg_sha256"] == save_store(build(data), tmp_path / "store.nt")


def test_the_release_conforms_to_the_shapes(kb):
    assert validate(kb) == 0


# Each shape must be able to fail: one fault per test, and exactly the violations it should cause.
@pytest.mark.parametrize("fault, remove, add, n, message", [
    # Since 1.1 T30 is also an HPC symptom, so the symptom shape reports it too: two violations.
    ("T30 observes nothing (the notebook's own example)",
     [(CM.s3, CM.observes, None)], [], 2, "A health sensor observes at least one component."),
    ("T2, a regime sensor, said to observe the fan",
     [], [(CM.s1, CM.observes, CM.Fan)], 1, "A regime or control sensor observes no component"),
    # Both kinds at once also breaks one of the two observes shapes, whichever way it is read: two violations.
    ("T2 both a regime and a health sensor",
     [], [(CM.s1, RDF.type, CM.HealthSensor), (CM.s1, CM.observes, CM.Fan)], 2, "exactly one of a health, regime or control"),
    ("a fault mode on a component no sensor observes",
     [], [(CM.Gearbox, RDF.type, CM.Component), (CM.Gearbox, RDFS.label, Literal("Gearbox")),
          (CM.Gearbox, DCTERMS.source, CM["source/notebook-22"]),
          (CM.GearboxWear, RDF.type, CM.FaultMode), (CM.GearboxWear, RDFS.label, Literal("Gearbox wear")),
          (CM.GearboxWear, CM.affects, CM.Gearbox), (CM.GearboxWear, DCTERMS.source, CM["source/notebook-22"])],
     1, "at least one health sensor observes"),
    ("a throttle angle the data never has",
     [(CM.regime3, CM.tra, None)], [(CM.regime3, CM.tra, Literal("80", datatype=XSD.decimal))], 1, "60 or 100"),
    ("FD004 with no source",
     [(CM.FD004, DCTERMS.source, None)], [], 1, "at least one source"),
    # 1.1: T50 rises in every FD001 engine, but it observes the LPT, not the HPC.
    ("T50 listed as an HPC symptom",
     [], [(CM["symptom/HPCDegradation-s4"], RDF.type, CM.Symptom),
          (CM["symptom/HPCDegradation-s4"], CM.faultMode, CM.HPCDegradation),
          (CM["symptom/HPCDegradation-s4"], CM.sensor, CM.s4),
          (CM["symptom/HPCDegradation-s4"], CM.direction, Literal("up")),
          (CM["symptom/HPCDegradation-s4"], DCTERMS.source, CM["source/fd001-trends"])],
     1, "observes the component its fault mode affects"),
    # Both symptoms of the contradiction are reported.
    ("HPC wear said to lower T30 as well as raise it",
     [], [(CM["symptom/HPCDegradation-s3-down"], RDF.type, CM.Symptom),
          (CM["symptom/HPCDegradation-s3-down"], CM.faultMode, CM.HPCDegradation),
          (CM["symptom/HPCDegradation-s3-down"], CM.sensor, CM.s3),
          (CM["symptom/HPCDegradation-s3-down"], CM.direction, Literal("down")),
          (CM["symptom/HPCDegradation-s3-down"], DCTERMS.source, CM["source/fd001-trends"])],
     2, "both raises and lowers"),
    ("a fan symptom with no source",
     [(CM["symptom/FanDegradation-s15"], DCTERMS.source, None)], [], 1, "at least one source"),
])
def test_a_faulty_graph_fails_its_shape(kb, capsys, fault, remove, add, n, message):
    assert validate(broken(kb, remove, add)) == 1, fault
    out = capsys.readouterr().out
    assert f"{n} violations" in out and message in out, out


# Checks against the data files: an equivalent of a shape, in make test.
def test_the_regimes_of_each_fleet_are_those_its_flights_fall_in(kb, data):
    stated = {fd: sorted(int(str(r).removeprefix(str(CM) + "regime")) for r in kb.objects(CM[fd], CM.hasRegime))
              for fd in regimes_flown(data)}
    assert stated == regimes_flown(data)


def test_regime_and_control_sensors_are_constant_within_a_regime_and_health_sensors_are_not(data):
    std = data.assign(regime=assign_regime(data)).groupby(["subset", "regime"])[list(SENSOR_TABLE.index)].std().max()
    set_by_flight = SENSOR_TABLE.role != "health"
    assert (std[set_by_flight] == 0).all()
    assert (std[~set_by_flight] > 0).all()


def test_the_engine_counts_are_the_files_and_the_readme_swaps_fd004(kb, data):
    counts = engine_counts(data)
    assert {fd: (int(kb.value(CM[fd], CM.trainEngines)), int(kb.value(CM[fd], CM.testEngines))) for fd in counts} == counts
    wrong = {fd for fd in counts if README_ENGINES[fd] != counts[fd]}
    assert wrong == {"FD004"} and README_ENGINES["FD004"] == counts["FD004"][::-1]


# 1.1 (D-22): the symptom directions against the training engines. The shape checks which component a symptom is
# read on; these check which way it moves. T50 would pass here (it rises in every FD001 engine) and fail the shape.
def test_every_symptom_moves_its_way_in_most_of_its_fault_modes_engines(data):
    share = {direction: direction_share(data, direction) for direction in ("up", "down")}
    for fault, col, direction, _ in SYMPTOMS:
        assert share[direction].loc[fault, col] >= SYMPTOM_SHARE, (fault, col, direction)


def test_no_sensor_on_the_affected_component_that_moves_one_way_is_left_out(data):
    share = {direction: direction_share(data, direction) for direction in ("up", "down")}
    listed = {(fault, col, direction) for fault, col, direction, _ in SYMPTOMS}
    for fault, (_, component) in FAULT_MODES.items():
        on_component = [c for c in SENSOR_TABLE.index if component in SENSOR_TABLE.observes[c].split(";")]
        found = {(fault, c, direction) for direction in share for c in on_component
                 if share[direction].loc[fault, c] >= SYMPTOM_SHARE}
        assert found <= listed, found - listed   # extra symptoms are the shape's to judge, not this test's


def test_the_fan_engines_are_the_fd003_engines_that_do_not_move_as_fd001s_do(data):
    trends = fault_mode_trends(data)
    assert len(trends["FanDegradation"]) == 44
    assert (trends["HPCDegradation"].s7 < 0).all()   # in FD001, P30 falls in every engine


def test_every_source_file_is_the_one_recorded():
    for source in load_yaml(SOURCES_PATH)["sources"]:
        for path, sha in source["sha256"].items():
            local = get_raw(path) if path.startswith("CMaps/") else path
            with open(local, "rb") as f:
                assert hashlib.sha256(f.read()).hexdigest() == sha, path


# Task 15 (D-23): the ablation's test files are frozen like FD001's; scripts/kb_ablation.py also refuses if they change.
def test_the_ablations_fd004_test_files_are_the_frozen_ones():
    config = load_config()
    assert holdout_sha256(config["kb_holdout_files"]) == config["kb_holdout_sha256"]
