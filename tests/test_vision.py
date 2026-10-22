import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import cv2
import numpy as np
import pytest
from aquatic_vision.camera import OpenCVCamera, CameraError
from aquatic_vision.recording import EventRecorder, State, VideoSink
from aquatic_vision.detection import Detection, YOLODetector
from aquatic_vision.classification import DetectorBaseline
from aquatic_vision.analysis import analyze_clip, save_report
from aquatic_vision.config import load_config


class Sink:
    def __init__(self, directory, fps, shape):
        self.path = directory / 'test.mp4'
        self.frames = []
        self.closed = False
    def write(self, image, timestamp):
        self.frames.append((timestamp, image.copy()))
    def close(self):
        self.closed = True


@pytest.fixture
def frame():
    return np.zeros((48, 64, 3), dtype=np.uint8)


@pytest.fixture
def recorder(tmp_path):
    return EventRecorder(str(tmp_path), 10, sink_factory=Sink)


def test_isolated_detection_ignored(recorder, frame):
    for t, detected in enumerate([False, True, False, True, False]):
        recorder.process(frame, t, detected)
    assert recorder.state == State.IDLE
    assert recorder.sink is None


def test_trigger_buffer_gap_resume_timeout(recorder, frame):
    for t, detected in enumerate([False, False, True, True, True]):
        frame[:] = t
        recorder.process(frame, t, detected)
    sink = recorder.sink
    assert recorder.state == State.RECORDING
    assert [t for t, _ in sink.frames] == [1, 2, 3, 4]
    assert [int(f[0, 0, 0]) for _, f in sink.frames] == [1, 2, 3, 4]
    recorder.process(frame, 6, False)
    assert recorder.state == State.COOLDOWN
    recorder.process(frame, 8, True)
    assert recorder.state == State.RECORDING
    recorder.process(frame, 12.9, False)
    assert recorder.sink is sink
    recorder.process(frame, 13, False)
    assert recorder.state == State.IDLE
    assert sink.closed and len(recorder.saved_paths) == 1


def test_manual_and_cleanup(recorder, frame):
    recorder.process(frame, 0, False, True)
    sink = recorder.sink
    recorder.process(frame, 20, False)
    assert recorder.sink is sink
    recorder.process(frame, 21, False, True)
    assert sink.closed and recorder.sink is None
    recorder.process(frame, 22, False, True)
    recorder.close()
    recorder.close()
    assert len(recorder.saved_paths) == 2


def test_bounded_buffer(tmp_path, frame):
    rec = EventRecorder(str(tmp_path), 10, max_buffer_frames=2, sink_factory=Sink)
    for t in range(10):
        rec.process(frame, t / 10, False)
    assert len(rec.buffer) == 2


def test_camera_disconnect(monkeypatch):
    cap = Mock()
    cap.isOpened.return_value = True
    cap.get.return_value = 20
    cap.read.return_value = (False, None)
    monkeypatch.setattr(cv2, 'VideoCapture', lambda _: cap)
    with pytest.raises(CameraError, match='disconnected'):
        with OpenCVCamera(0) as camera:
            camera.read()
    cap.release.assert_called_once()


def test_camera_connection_failure(monkeypatch):
    cap = Mock()
    cap.isOpened.return_value = False
    monkeypatch.setattr(cv2, 'VideoCapture', lambda _: cap)
    with pytest.raises(CameraError, match='Cannot open'):
        OpenCVCamera(0)
    cap.release.assert_called_once()


def test_missing_model(tmp_path):
    with pytest.raises(RuntimeError, match='Cannot load detect model'):
        YOLODetector(str(tmp_path / 'missing.pt'), .5, ['fish'])


def test_no_matching_class_never_predicts(monkeypatch, frame):
    model = SimpleNamespace(names={0: 'person', 1: 'dog'}, predict=Mock())
    monkeypatch.setattr('aquatic_vision.detection.load_yolo', lambda *a: model)
    detector = YOLODetector('mock', .5, ['fish'])
    assert detector.detect(frame) == []
    model.predict.assert_not_called()


def test_video_and_reports(tmp_path, frame):
    sink = VideoSink(tmp_path, 10, frame.shape)
    for i in range(21):
        sink.write(frame, i / 10)
    sink.close()
    with OpenCVCamera(str(sink.path)) as camera:
        times = []
        while (item := camera.read()) is not None:
            times.append(item.timestamp)
    assert len(times) == 21
    assert times[-1] == pytest.approx(2)
    detector = SimpleNamespace(detect=lambda f: [Detection((0, 0, 32, 32), 'fish', .8)])
    report = analyze_clip(sink.path, detector, DetectorBaseline(), 1, 2)
    jp, cp = save_report(sink.path, report)
    result = json.loads(jp.read_text())
    assert result['predictions'][0]['category'] == 'fish'
    assert result['predictions'][0]['confidence'] == pytest.approx(.8)
    assert result['predictions'][0]['timestamps_seconds'] == [0, 1, 2]
    assert result['predictions'][0]['possible_species'] is None
    assert result['species_supported'] is False
    with cp.open() as stream:
        assert list(csv.DictReader(stream))[0]['category'] == 'fish'
    unknown = analyze_clip(sink.path, SimpleNamespace(detect=lambda f: []), DetectorBaseline())
    assert unknown['predictions'][0]['confidence'] is None


def test_one_frame_multiple_boxes_is_not_consensus(tmp_path, frame):
    sink = VideoSink(tmp_path, 10, frame.shape)
    sink.write(frame, 0)
    sink.close()
    detector = SimpleNamespace(detect=lambda f: [Detection((0, 0, 32, 32), 'fish', .8)] * 3)
    result = analyze_clip(sink.path, detector, DetectorBaseline())
    assert result['predictions'][0]['category'] == 'unknown'
    assert result['predictions'][0]['support_frames'] == 1


def test_config():
    cfg = load_config(Path(__file__).parents[1] / 'config.yaml')
    assert cfg['recording']['pre_seconds'] == 3
    assert Path(cfg['recording']['output_dir']).is_absolute()


def test_codec_fallback(monkeypatch, tmp_path, frame):
    failed, success = Mock(), Mock()
    failed.isOpened.return_value = False
    success.isOpened.return_value = True
    writers = iter([failed, success])
    monkeypatch.setattr(cv2, 'VideoWriter', lambda *a: next(writers))
    sink = VideoSink(tmp_path, 10, frame.shape)
    assert sink.path.suffix == '.avi'
    failed.release.assert_called_once()
    sink.close()
    success.release.assert_called_once()


def test_resampling_preserves_elapsed_time(tmp_path, frame):
    sink = VideoSink(tmp_path, 10, frame.shape)
    sink.write(frame, 0)
    sink.write(frame, 1)
    sink.close()
    with OpenCVCamera(str(sink.path)) as camera:
        count = 0
        while camera.read() is not None:
            count += 1
    assert count == 11


def test_detector_filters_and_returns_boxes(monkeypatch, frame):
    def box(label, score):
        return SimpleNamespace(cls=np.array(label), conf=np.array(score),
                               xyxy=np.array([[1, 2, 30, 40]]))
    model = SimpleNamespace(names={0: 'fish', 1: 'person'}, predict=Mock(
        return_value=[SimpleNamespace(boxes=[box(0, .9), box(1, .9), box(0, .1)])]))
    monkeypatch.setattr('aquatic_vision.detection.load_yolo', lambda *a: model)
    detector = YOLODetector('mock', .5, ['fish'])
    assert detector.detect(frame) == [Detection((1, 2, 30, 40), 'fish', .9)]
    assert model.predict.call_args.kwargs['classes'] == [0]


def test_custom_classifier_unknown_and_species_mapping(monkeypatch, frame):
    from aquatic_vision.classification import YOLOClassifier
    result = SimpleNamespace(names={0: 'validated_label'},
                             probs=SimpleNamespace(top1=0, top1conf=np.array(.9)))
    model = SimpleNamespace(predict=lambda *a, **kw: [result])
    monkeypatch.setattr('aquatic_vision.classification.load_yolo', lambda *a: model)
    detection = Detection((0, 0, 32, 32), 'fish', .8)
    classifier = YOLOClassifier('mock', .6, {})
    assert classifier.classify(frame, detection).category == 'unknown'
    assert not classifier.species_supported
    classifier = YOLOClassifier('mock', .6, {'validated_label': {
        'category': 'fish', 'species': 'test species label'}})
    assert classifier.classify(frame, detection).species == 'test species label'
    result.probs.top1conf = np.array(.2)
    assert classifier.classify(frame, detection).species is None
