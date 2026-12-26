"""Conversations with described voices: what is checked, who gets which card, going on after an interruption."""

import base64
import json

import pytest

import talk_voices

ORDER = {
    "speakers": {"Ann": {"how": "a warm woman"}, "Ben": {"how": "a calm man", "seed": 3}},
    "lines": [{"speaker": "Ann", "text": "Good morning."}, {"speaker": "Ben", "text": "(laugh) Hello.", "how": "amused"},
              {"speaker": "Ann", "text": "Sit down."}],
}


class PretendVoices:
    def __init__(self, stop_after=None):
        self.cards = ["Big", "Small"]
        self.said, self.stop_after = [], stop_after

    def say(self, text, out, **named):
        if self.stop_after is not None and len(self.said) >= self.stop_after:
            raise KeyboardInterrupt
        self.said.append((text, named))
        out.write_bytes(text.encode())
        return 1.0


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"speakers": {}}, "speakers"),
        ({"lines": []}, "lines"),
        ({"lines": [{"speaker": "Eve", "text": "x"}]}, "no speaker 'Eve'"),
        ({"lines": [{"speaker": "Ann", "text": "  "}]}, "nothing to say"),
        ({"lines": [{"speaker": "Ann", "text": "x" * 901}]}, "901 characters"),
        ({"speakers": {"Ann": {}}}, "describe the voice"),
        ({"speakers": {"Ann": {"ref": "a.wav"}}}, "exact words"),
    ],
)
def test_a_wrong_order_says_what_is_wrong(change, says):
    with pytest.raises(ValueError, match=says):
        talk_voices.check({**ORDER, **change})


def test_each_voice_is_made_once_and_copied_for_all_its_lines(tmp_path):
    voices = PretendVoices()
    details = talk_voices.speak(talk_voices.check(ORDER), tmp_path, voices)
    assert [text for text, _ in voices.said[:2]] == [talk_voices.SAMPLE_TEXT] * 2
    lines = voices.said[2:]
    assert [text for text, _ in lines] == ["Good morning.", "(laugh) Hello.", "Sit down."]
    assert lines[0][1]["ref"] == lines[2][1]["ref"] != lines[1][1]["ref"]
    assert lines[1][1]["how"] == "amused"
    assert details["cards"] == ["Big", "Small"] and details["spoken_now"] == 3


def test_an_interrupted_order_goes_on_where_it_stopped(tmp_path):
    order = talk_voices.check(ORDER)
    with pytest.raises(KeyboardInterrupt):
        talk_voices.speak(order, tmp_path, PretendVoices(stop_after=3))
    again = PretendVoices()
    talk_voices.speak(order, tmp_path, again)
    assert [text for text, _ in again.said] == ["(laugh) Hello.", "Sit down."]
    assert talk_voices.speak(order, tmp_path, None)["spoken_now"] == 0


def test_the_same_order_has_the_same_folder_and_a_change_another():
    first, other = talk_voices.check(ORDER), talk_voices.check({**ORDER, "lines": ORDER["lines"][:2]})
    assert talk_voices.folder_name(first) == talk_voices.folder_name(talk_voices.check(json.loads(json.dumps(ORDER))))
    assert talk_voices.folder_name(first) != talk_voices.folder_name(other)


def test_both_cards_have_a_part_whatever_their_order():
    assert talk_voices.places([8, 16]) == (1, 0)
    assert talk_voices.places([16, 8]) == (0, 1)
    assert talk_voices.places([16]) == (0, 0)


def test_a_line_leans_on_its_direction_without_leaving_the_person(tmp_path):
    lines = [{"speaker": "Ann", "text": "One."}, {"speaker": "Ann", "text": "Two.", "follow": 2}, {"speaker": "Ann", "text": "Three.", "follow": 50}]
    voices = PretendVoices()
    talk_voices.speak(talk_voices.check({**ORDER, "lines": lines}), tmp_path, voices)
    assert [named["follow"] for _, named in voices.said[2:]] == [talk_voices.LEAN, 2, talk_voices.FOLLOW]
    assert all("follow" not in named for _, named in voices.said[:2]), "the person is made exactly as described"


class PretendTable:
    """As much of a table of the model as own_copies uses."""

    def __init__(self, data, requires_grad=True):
        self.data, self.requires_grad = data, requires_grad


class PretendPart:
    def __init__(self, **tables):
        self.__dict__.update(tables)

    def modules(self):
        return [self]

    def named_parameters(self, recurse):
        return self.__dict__.items()

    def parameters(self):
        return self.__dict__.values()


def test_a_part_that_leaves_for_the_other_card_leaves_the_shared_table_behind():
    shared, own = PretendTable(type("Data", (), {"clone": lambda self: "a copy"})()), PretendTable(None)
    staying, leaving = PretendPart(sound=shared), PretendPart(sound=shared, depth=own)
    assert talk_voices.own_copies([leaving], [staying]) == 1
    assert staying.sound is shared and leaving.sound is not shared and leaving.sound.data == "a copy"
    assert leaving.depth is own


def test_a_conversation_is_joined_equally_loud_without_dead_air():
    import numpy as np

    rate = 8000
    tone = np.sin(np.arange(rate) / 3).astype(np.float32)
    quiet = np.zeros(rate, dtype=np.float32)
    whole, times = talk_voices.joined([("Ann", np.concatenate([quiet, tone * .02, quiet])), ("Ben", tone * .9), ("Ben", tone * .5)], rate)
    assert [one["speaker"] for one in times] == ["Ann", "Ben", "Ben"]
    assert times[1]["start_s"] - times[0]["end_s"] == pytest.approx(talk_voices.TURN_S, abs=.02)
    assert times[2]["start_s"] - times[1]["end_s"] == pytest.approx(talk_voices.BREATH_S, abs=.02)
    assert times[2]["end_s"] == pytest.approx(3.54, abs=.2), "the silent seconds around the first line are gone"
    level = [float(np.sqrt(np.mean(whole[int((one["start_s"] + .2) * rate):int((one["end_s"] - .2) * rate)] ** 2))) for one in times]
    assert max(level) / min(level) < 1.1
    left, right = np.abs(whole).max(0)
    assert left > 0 and right > 0 and np.abs(whole).max() < .9
    with pytest.raises(RuntimeError, match="Eve stayed silent"):
        talk_voices.joined([("Eve", quiet)], rate)


@pytest.fixture
def server(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import audio_server

    program = tmp_path / "pretend.py"
    program.write_text(
        "import json,sys,pathlib\n"
        "order=json.load(open(sys.argv[1])); f=pathlib.Path(sys.argv[2]); f.mkdir(exist_ok=True)\n"
        "if order['lines'][0]['text']=='break': sys.exit('no room')\n"
        "[(f/f'{i:03d}.wav').write_bytes(b'wav%d'%i) for i in range(len(order['lines']))]\n"
        "refs=[v['ref'] for v in order['speakers'].values() if v.get('ref')]\n"
        "print(json.dumps({'engine':'pretend','refs':[(f/r).read_bytes().decode() for r in refs]}))\n")
    monkeypatch.setattr(audio_server, "TALK_PROGRAM", str(program))
    monkeypatch.setattr(audio_server, "TALK_FOLDER", tmp_path / "talk")
    return TestClient(audio_server.app)


def test_the_server_answers_with_every_line(server, tmp_path):
    answer = server.post("/talk", json=ORDER)
    assert answer.status_code == 200, answer.text
    found = answer.json()
    assert [base64.b64decode(line["audio_b64"]) for line in found["lines"]] == [b"wav0", b"wav1", b"wav2"]
    assert found["details"]["engine"] == "pretend"
    assert not list((tmp_path / "talk").iterdir()), "a finished conversation is not kept on the server"


def test_the_server_says_what_is_wrong_and_what_failed(server):
    assert server.post("/talk", json={**ORDER, "lines": []}).status_code == 400
    failed = server.post("/talk", json={**ORDER, "lines": [{"speaker": "Ann", "text": "break"}]})
    assert failed.status_code == 503 and "no room" in failed.text


def test_a_recording_travels_with_the_order(server):
    order = {"speakers": {"Ann": {"ref_b64": base64.b64encode(b"her voice").decode(), "ref_text": "hello"}},
             "lines": [{"speaker": "Ann", "text": "Hi."}]}
    assert server.post("/talk", json=order).json()["details"]["refs"] == ["her voice"]
    assert server.post("/talk", json={**order, "speakers": {"Ann": {"ref_b64": "%%", "ref_text": "x"}}}).status_code == 400
