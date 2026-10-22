"""Adapter tests run without downloaded weights; real-weight smoke test is opt-in."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
import torch
from aquatic_vision.config import load_config
from aquatic_vision.detection import Detection, EnsembleDetector, build_detector
from aquatic_vision.classification import build_classifier
from aquatic_vision.fishial import FishialClassifier
from aquatic_vision.analysis import analyze_clip, save_report
from aquatic_vision.recording import EventRecorder, VideoSink


@pytest.fixture
def fake_fishial(tmp_path, monkeypatch):
    folder = tmp_path / 'Fishial With Spaces'
    folder.mkdir()
    (folder / 'info.json').write_text(json.dumps({'image_size': [154, 434], 'num_of_class': 2}))
    mapping = {0: {'label': 'Species alpha', 'species_id': 'a'},
               1: {'label': 'Species beta', 'species_id': 'b'}}
    class Model:
        natural_centroids = torch.tensor([[1., 0.], [.8, .6], [0., 1.]])
        natural_labels = torch.tensor([0, 0, 1])
        class_mapping_json_bytes = torch.tensor(list(json.dumps(mapping).encode()), dtype=torch.uint8)
        calls = 0
        def eval(self):
            return self
        def __call__(self, tensor):
            self.calls += 1
            self.last_input = tensor
            return torch.tensor([[1., 0.]]), torch.tensor([[0., 3.]])
    model = Model()
    monkeypatch.setattr(torch.jit, 'load', lambda path, map_location: model)
    classifier = FishialClassifier(str(folder / 'model.pt'), .7, ['fish'])
    return classifier, model


def test_fishial_rgb_resize_normalization(fake_fishial):
    classifier, model = fake_fishial
    crop = np.full((10, 20, 3), [0, 127, 255], dtype=np.uint8)
    prediction = classifier.classify(crop, Detection((0, 0, 20, 10), 'fish', .9))
    assert tuple(model.last_input.shape) == (1, 3, 154, 434)
    expected = (np.array([1., 127/255, 0.]) - [.485, .456, .406]) / [.229, .224, .225]
    np.testing.assert_allclose(model.last_input[0, :, 0, 0].numpy(), expected, atol=1e-6)
    assert prediction.species == 'Species alpha'
    assert prediction.confidence == pytest.approx(1.)
    assert prediction.score_type == 'cosine_similarity'


def test_fishial_low_score_and_missing_species_are_unknown(fake_fishial):
    classifier, model = fake_fishial
    frame = np.zeros((10, 20, 3), dtype=np.uint8)
    detection = Detection((0, 0, 20, 10), 'fish', .9)
    classifier.centroids *= .1
    prediction = classifier.classify(frame, detection)
    assert prediction.category == 'unknown' and prediction.species is None
    assert prediction.confidence == pytest.approx(.1)
    classifier.centroids *= 10
    classifier.class_mapping[0] = {}
    assert classifier.classify(frame, detection).species_status == 'unknown'


def test_nonfish_never_runs_fishial(fake_fishial):
    classifier, model = fake_fishial
    prediction = classifier.classify(np.zeros((10, 20, 3), dtype=np.uint8),
                                    Detection((0, 0, 20, 10), 'turtle', .85))
    assert model.calls == 0
    assert prediction.category == 'turtle' and prediction.species is None
    assert prediction.species_status == 'unsupported'
    assert prediction.score_type == 'detector_score'


def test_arcface_softmax(fake_fishial):
    classifier, model = fake_fishial
    classifier.method, classifier.score_type = 'arcface_logits', 'softmax_probability'
    prediction = classifier.classify(np.zeros((10, 20, 3), dtype=np.uint8), Detection((0, 0, 20, 10), 'fish', .9))
    assert prediction.species == 'Species beta'
    assert prediction.confidence == pytest.approx(torch.softmax(torch.tensor([0., 3.]), 0)[1].item())


def test_missing_fishial_files(tmp_path):
    with pytest.raises(RuntimeError, match='Cannot load Fishial bundle'):
        FishialClassifier(str(tmp_path / 'missing model.pt'), .7, ['fish'])


def test_ensemble_runs_both_and_merges_duplicates():
    fish = Detection((0, 0, 10, 10), 'fish', .9)
    duplicate = Detection((1, 0, 10, 10), 'fish', .8)
    turtle = Detection((0, 0, 10, 10), 'turtle', .85)
    a = SimpleNamespace(class_ids=[0], detect=Mock(return_value=[fish]))
    b = SimpleNamespace(class_ids=[0, 1], detect=Mock(return_value=[duplicate, turtle]))
    ensemble = EnsembleDetector([a, b])
    assert ensemble.detect(np.zeros((10, 10, 3))) == [fish, turtle]
    a.detect.assert_called_once()
    b.detect.assert_called_once()


def test_either_detector_triggers_original_recording_timing(tmp_path):
    class Sink:
        def __init__(self, directory, fps, shape):
            self.path = directory / 'test.mp4'
            self.frames = []
        def write(self, frame, timestamp):
            self.frames.append(timestamp)
        def close(self):
            pass
    for source in range(2):
        models = [SimpleNamespace(class_ids=[0], detect=Mock(return_value=[])) for _ in range(2)]
        ensemble = EnsembleDetector(models)
        recorder = EventRecorder(str(tmp_path), 10, sink_factory=Sink)
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        for i in range(31):
            if i >= 28:
                models[source].detect.return_value = [Detection((0, 0, 5, 5), 'fish', .9)]
            recorder.process(frame, i/10, bool(ensemble.detect(frame)))
            if i < 30:
                assert recorder.sink is None
        sink = recorder.sink
        assert sink.frames[0] == 0 and sink.frames[-1] == 3
        recorder.process(frame, 7.9, False)
        assert recorder.sink is sink
        recorder.process(frame, 8, False)
        assert recorder.sink is None


def test_config_resolves_spaces_and_preserves_timing():
    cfg = load_config(Path(__file__).parents[1] / 'config.yaml')
    assert len(cfg['detection']['models']) == 2
    assert all(Path(m['model']).is_absolute() for m in cfg['detection']['models'])
    assert 'Marine Detect Fish Inventory.pt' in cfg['detection']['models'][0]['model']
    assert cfg['classification']['backend'] == 'fishial'
    assert [cfg['recording'][k] for k in ['consecutive_frames', 'pre_seconds', 'post_seconds']] == [3, 3, 5]


def test_fishial_reports_multiframe_species_and_score_type(tmp_path, fake_fishial):
    classifier, model = fake_fishial
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    sink = VideoSink(tmp_path, 10, frame.shape)
    for i in range(21):
        sink.write(frame, i/10)
    sink.close()
    detector = SimpleNamespace(detect=lambda _: [Detection((0, 0, 32, 32), 'fish', .9)])
    report = analyze_clip(sink.path, detector, classifier)
    prediction = report['predictions'][0]
    assert prediction['possible_species'] == 'Species alpha'
    assert prediction['support_frames'] == 3
    assert prediction['score_type'] == 'cosine_similarity'
    assert prediction['species_status'] == 'predicted'
    paths = save_report(sink.path, report)
    assert all(path.is_file() for path in paths)


@pytest.mark.skipif(os.environ.get('RUN_MODEL_TESTS') != '1', reason='Set RUN_MODEL_TESTS=1 for downloaded-weight smoke test')
def test_downloaded_weights(tmp_path):
    cfg = load_config(Path(__file__).parents[1] / 'config.yaml')
    detector = build_detector(cfg['detection'])
    assert [len(d.names) for d in detector.detectors] == [15, 3]
    assert len(detector.class_ids) == 18
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert detector.detect(frame) == []
    classifier = build_classifier(cfg['classification'])
    assert len(classifier.class_mapping) == 866
    prediction = classifier.classify(frame, Detection((0, 0, 640, 480), 'fish', .9))
    assert prediction.category == 'unknown'
    assert prediction.species is None
    # Independently exercise the bundle's other head and class mapping alignment.
    with torch.inference_mode():
        embedding, logits = classifier.model(classifier.preprocess(frame))
    assert tuple(embedding.shape) == (1, 768)
    assert tuple(logits.shape) == (1, 866)
