"""Wave-4 audio proof: strips + ducking + loudnorm, really applied.

Synthetic voice (1000 Hz, present 2-4s) + music (150 Hz constant) through
ashen_easy.audio_render: unducked vs ducked mixes (music level under voice
measured by band-pass), then the full Timeline path with two-pass loudnorm
to YouTube -14 LUFS. Asserts measured numbers, writes WAVs + JSON:

    python3 proof_audio.py
    -> proof/audio_mix_unducked.wav, proof/audio_mix_ducked.wav
    -> proof/audio_final_youtube.wav, proof/audio_proof.json
"""
import json
import math
import sys
import tempfile
import wave
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ashen_easy import audio_render as ar  # noqa: E402
from ashen_easy.timeline import Timeline  # noqa: E402

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"
MUSIC_BP = "bandpass=f=150:width_type=o:w=0.5"


def tone(path, freq, peak_db, secs=6.0, sr=48000, gate=None):
    amp = 10 ** (peak_db / 20)
    samples = array("h")
    for i in range(int(secs * sr)):
        t = i / sr
        on = gate is None or gate[0] <= t < gate[1]
        v = int(32767 * amp * math.sin(2 * math.pi * freq * t)) if on else 0
        samples.extend([v, v])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())
    return str(path)


def music_levels(path):
    off = ar.measure_level(path, 0.5, 1, extra_filter=MUSIC_BP)["mean_db"]
    on = ar.measure_level(path, 2.5, 1, extra_filter=MUSIC_BP)["mean_db"]
    return {"voice_off_db": off, "voice_on_db": on, "dip_db": round(off - on, 2)}


def main():
    PROOF.mkdir(exist_ok=True)
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        print(("PASS " if ok else "FAIL ") + name, detail)

    with tempfile.TemporaryDirectory() as d:
        voice = tone(Path(d) / "voice.wav", 1000, -6, gate=(2, 4))
        music = tone(Path(d) / "music.wav", 150, -12)

        unducked = ar.mix_audio(PROOF / "audio_mix_unducked.wav", voice=voice,
                                music=music, music_db=0, duck_db=None,
                                loudnorm=None)
        ducked = ar.mix_audio(PROOF / "audio_mix_ducked.wav", voice=voice,
                              music=music, music_db=0, duck_db=-12,
                              loudnorm=None)
        ducked6 = ar.mix_audio(Path(d) / "duck6.wav", voice=voice,
                               music=music, music_db=0, duck_db=-6,
                               loudnorm=None)
        levels = {"unducked": music_levels(unducked["out"]),
                  "duck_-6db": music_levels(ducked6["out"]),
                  "duck_-12db": music_levels(ducked["out"])}
        check("unducked music does not dip",
              abs(levels["unducked"]["dip_db"]) < 2, levels["unducked"])
        check("duck -6 dB measured dip 3.5..9.5",
              3.5 < levels["duck_-6db"]["dip_db"] < 9.5, levels["duck_-6db"])
        check("duck -12 dB measured dip 9..16",
              9 < levels["duck_-12db"]["dip_db"] < 16, levels["duck_-12db"])
        check("calibrated ratio reported",
              ducked["ducking"][0]["effective_ratio"] == 5.0,
              ducked["ducking"][0])

        tl = (Timeline(fps=30, name="audio_proof")
              .voice(voice, seconds=6)
              .music(music, seconds=6, volume_db=-18,
                     fade_in_seconds=0.5, fade_out_seconds=0.5)
              .duck_music_under_voice(reduction_db=-12)
              .loudnorm("youtube"))
        final = tl.render_audio(PROOF / "audio_final_youtube.wav")
        ln = final["loudnorm"]
        check("loudnorm output -14 LUFS +-0.6",
              abs(ln["output_lufs"] + 14) <= 0.6, ln["output_lufs"])
        check("loudnorm true peak <= -0.7 dBTP",
              ln["output_true_peak_dbtp"] <= -0.7, ln["output_true_peak_dbtp"])
        check("loudnorm two-pass linear",
              ln["two_pass"] and ln["normalization_type"] == "linear",
              ln["ffmpeg_filter"])
        check("final duration 6s", abs(final["duration_s"] - 6) < 0.15,
              final["duration_s"])
        check("final peak not clipping", final["peak_db"] <= -0.5,
              final["peak_db"])

    report = {"checks": checks, "music_levels": levels,
              "ducking": ducked["ducking"], "loudnorm": ln,
              "final": {k: final[k] for k in
                        ("out", "duration_s", "mean_db", "peak_db", "strips")},
              "summary": {"checks_passed": sum(c["ok"] for c in checks),
                          "checks_total": len(checks)}}
    (PROOF / "audio_proof.json").write_text(json.dumps(report, indent=2))
    print(f"{report['summary']['checks_passed']}/{len(checks)} checks -> "
          f"{PROOF / 'audio_proof.json'}")
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
