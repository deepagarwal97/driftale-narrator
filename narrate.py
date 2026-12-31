"""
Narrates Driftale episodes with free, open voices and sends the sound to Driftale. It holds no stories: it asks Driftale
what still needs narrating, with NARRATOR_KEY, which can do nothing else. Its logs are public, so it prints only hidden episode ids
and times: never a story's name, title or words.

    DRIFTALE_URL=https://... NARRATOR_KEY=... python narrate.py <language> <woman|man> [accent] [--hours 5.3] [--most 1]

Voices, all free to use commercially (say that the voice is made by AI):
  parler      AI4Bharat Indic Parler-TTS (Apache 2.0): Indian English and the Indian languages. Needs HF_TOKEN, after
              accepting its terms on huggingface.co/ai4bharat/indic-parler-tts.
  chatterbox  Resemble AI Chatterbox Multilingual (MIT): British and American English and the other languages. It copies the
              accent of a short sample, which is made first with Kokoro (Apache 2.0) or Supertonic (OpenRAIL-M).
  supertonic  Supertonic 3 (OpenRAIL-M), for Indonesian and Vietnamese, which Chatterbox does not speak.
Both expressive voices read one sentence at a time, which keeps them steady.
"""
import json, os, re, subprocess, sys, tempfile, time, urllib.request, uuid

URL, KEY = os.environ.get("DRIFTALE_URL", "https://driftale.driftale.workers.dev").rstrip("/"), os.environ.get("NARRATOR_KEY", "")
LIMIT, PAUSE = 177, 0.7  # seconds an episode may last (the app allows 180), and the pause the app puts between paragraphs

PARLER = {  # language: (woman, man); a name the model knows, or a plain description
    "en": ("Mary", "Thoma"), "hi": ("Divya", "Rohit"), "bn": ("Aditi", "Arjun"), "ta": ("Jaya", "A man"),
    "te": ("Lalitha", "Prakash"), "mr": ("Sunita", "Sanjay"), "or": ("Debjani", "Manas"), "ur": ("A woman", "A man"),
}
CHATTERBOX = "ar de es fr it ja ko nl pt ru tr zh".split()
SUPERTONIC = "id vi".split()

def engine(lang, accent):
    if lang == "en": return "parler" if accent == "in" else "chatterbox"
    if lang in PARLER: return "parler"
    if lang in CHATTERBOX: return "chatterbox"
    if lang in SUPERTONIC: return "supertonic"
    raise SystemExit(f"no voice for {lang}")

def call(path, body=None, kind="application/json"):
    head = {"authorization": f"Bearer {KEY}", "origin": URL, "content-type": kind, "user-agent": "driftale-narrator"}
    with urllib.request.urlopen(urllib.request.Request(URL + "/api/narrator" + path, data=body, headers=head), timeout=180) as r:
        return json.load(r)

# ---- the voices; each returns speak(text, wav_path)

def parler(lang, voice):
    import torch, soundfile
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))  # leave one CPU for the runner, or GitHub loses it
    name = "ai4bharat/indic-parler-tts"
    model = ParlerTTSForConditionalGeneration.from_pretrained(name).eval()
    tok, dtok = AutoTokenizer.from_pretrained(name), AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
    who = PARLER[lang][voice == "man"]
    desc = dtok(f"{who} speaks in a warm, expressive storytelling voice with a slightly slow pace and gentle emotion. "
                "The recording is very clear and close, with no background noise.", return_tensors="pt")
    def say(text):
        torch.manual_seed(7)  # the same voice every time
        with torch.no_grad():
            p = tok(text, return_tensors="pt")
            return model.generate(input_ids=desc.input_ids, attention_mask=desc.attention_mask, prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask).cpu().numpy().squeeze()
    return by_sentence(say, model.config.sampling_rate)

def sentences(text):
    """Sentences, with very short ones joined to the next."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?।؟。！？])\s+|(?<=[。！？])", text) if p.strip()]
    out = []
    for p in parts:
        if out and len(out[-1]) < 25: out[-1] += ("" if re.search(r"[。！？]$", out[-1]) else " ") + p
        else: out.append(p)
    # A piece of less than two words (a closing » set apart, as French writes it, or a lone "Oui.") goes with the
    # sentence before it: Chatterbox breaks on text that short.
    kept = []
    for p in out:
        if kept and len(re.findall(r"\w+", p)) < 2: kept[-1] += " " + p
        else: kept.append(p)
    return [p for p in kept if re.search(r"\w", p)]

def by_sentence(say, rate):
    import numpy, soundfile
    gap = numpy.zeros(int(rate * 0.28), dtype="float32")
    def speak(text, file):
        sound = []
        for s in sentences(text): sound += [numpy.asarray(say(s), dtype="float32").reshape(-1), gap]
        soundfile.write(file, numpy.concatenate(sound[:-1]), rate)
    return speak

def sample(lang, voice, accent, file):
    """A plain sample in the right accent, for Chatterbox to copy."""
    line = {"en": "The tide came in slowly, silver and quiet, and the lamp went round above the sea.",
            "ar": "جاء المد ببطء، فضياً وهادئاً، ودار المصباح فوق البحر.", "de": "Die Flut kam langsam, silbern und still, und über dem Meer drehte sich die Lampe.",
            "es": "La marea subió despacio, plateada y tranquila, y la lámpara giraba sobre el mar.", "fr": "La marée montait lentement, argentée et calme, et la lampe tournait au-dessus de la mer.",
            "it": "La marea saliva piano, argentata e quieta, e la lampada girava sopra il mare.", "ja": "潮はゆっくりと満ちてきた。銀色で静かで、灯りは海の上を回っていた。",
            "ko": "밀물이 천천히, 은빛으로 고요하게 들어왔고, 등불은 바다 위를 돌았다.", "nl": "Het tij kwam langzaam op, zilver en stil, en de lamp draaide boven de zee.",
            "pt": "A maré subia devagar, prateada e calma, e a lâmpada girava sobre o mar.", "ru": "Прилив приходил медленно, серебристый и тихий, и над морем вращался фонарь.",
            "tr": "Dalgalar yavaşça geldi, gümüş rengi ve sessiz, ve fener denizin üzerinde döndü.", "zh": "潮水慢慢涨了上来，银白而安静，灯光在海面上旋转。"}[lang]
    if lang == "en":
        import soundfile
        from kokoro_onnx import Kokoro
        k = Kokoro(f"{VOICES}/kokoro/model.onnx", f"{VOICES}/kokoro/voices.bin")
        name = {("gb", "woman"): "bf_emma", ("gb", "man"): "bm_george", ("us", "woman"): "af_heart", ("us", "man"): "am_michael"}[(accent, voice)]
        sound, rate = k.create(line, voice=name, speed=0.95, lang="en-gb" if accent == "gb" else "en-us")
        soundfile.write(file, sound, rate)
    elif lang == "zh":  # Supertonic has no Chinese; Kokoro's Chinese voices do
        import soundfile
        from kokoro_onnx import Kokoro
        from misaki import zh
        k, sounds = Kokoro(f"{VOICES}/kokoro/model.onnx", f"{VOICES}/kokoro/voices.bin"), zh.ZHG2P()(line)
        sound, rate = k.create(sounds[0] if isinstance(sounds, tuple) else sounds, voice="zm_yunxi" if voice == "man" else "zf_xiaoxiao", speed=0.95, is_phonemes=True)
        soundfile.write(file, sound, rate)
    else:
        from supertonic import TTS
        tts = TTS(); style = tts.get_voice_style(voice_name="M1" if voice == "man" else "F1")
        sound, _ = tts.synthesize(line, voice_style=style, lang=lang, total_steps=16, speed=0.92); tts.save_audio(sound, file)

def chatterbox(lang, voice, accent):
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))  # leave one CPU for the runner, or GitHub loses it
    ref = os.path.join(tempfile.gettempdir(), f"sample-{lang}-{voice}.wav"); sample(lang, voice, accent, ref)
    model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
    def say(text):
        torch.manual_seed(7)
        return model.generate(text, language_id=lang, audio_prompt_path=ref, exaggeration=0.6, cfg_weight=0.4).cpu().numpy()
    return by_sentence(say, model.sr)

def supertonic(lang, voice):
    from supertonic import TTS
    tts = TTS(); style = tts.get_voice_style(voice_name="M1" if voice == "man" else "F1")
    def speak(text, file):
        sound, _ = tts.synthesize(text, voice_style=style, lang=lang, total_steps=12, speed=0.92); tts.save_audio(sound, file)
    return speak

VOICES = os.environ.get("VOICE_DIR", os.path.expanduser("~/.cache/driftale-voices"))

# ---- one episode

def length(f):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]))

def narrate(job, speak, voice, accent, lang, at):
    raw = []
    # "spoken": the same words with names respelled so this voice says them right. Driftale keeps that list, not this repository.
    for i, text in enumerate(job.get("spoken") or job["segments"]):
        speak(text, f"{at}/{i:02}.wav"); raw.append(f"{at}/{i:02}.wav")
    total = sum(length(f) for f in raw) + PAUSE * (len(raw) - 1)
    # Too long for an episode: everything a little faster, never more than a quarter.
    tempo = max(1.0, (total - PAUSE * (len(raw) - 1)) / (LIMIT - PAUSE * (len(raw) - 1)))
    if tempo > 1.25: raise RuntimeError(f"{total:.0f} s is too long even when faster")
    pieces = []
    for f in raw:
        out = f[:-4] + ".mp3"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f, "-af", f"silenceremove=start_periods=1:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse,atempo={tempo:.4f},loudnorm=I=-19:TP=-2:LRA=9",
                        "-ar", "24000", "-ac", "1", "-b:a", "48k", out], check=True)
        pieces.append(out)
    edge = uuid.uuid4().hex
    body = b"".join(f'--{edge}\r\ncontent-disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in (("voice", voice), ("accent", accent)))
    for f in pieces:
        body += f'--{edge}\r\ncontent-disposition: form-data; name="file"; filename="{os.path.basename(f)}"\r\ncontent-type: audio/mpeg\r\n\r\n'.encode() + open(f, "rb").read() + b"\r\n"
    return call(f"/episodes/{job['episode']}/audio/{lang}", body + f"--{edge}--\r\n".encode(), f"multipart/form-data; boundary={edge}")["seconds"]

def main():
    args = sys.argv[1:]
    def option(name, default):
        if name in args: i = args.index(name); value = args[i + 1]; del args[i:i + 2]; return value
        return default
    hours, most = float(option("--hours", "5.3")), int(option("--most", "1000"))
    count = "--count" in args; args = [a for a in args if not a.startswith("--")]
    lang, voice, accent = (args + ["", "", ""])[:3]
    if lang == "en" and not accent: accent = "in"
    jobs = call(f"/jobs?lang={lang}&voice={voice}&accent={accent}")["jobs"][:most]
    print(f"{lang} {voice} {accent or '-'}: {len(jobs)} to narrate", flush=True)
    if count or not jobs: return
    started, kind = time.time(), os.environ.get("ENGINE") or engine(lang, accent)  # ENGINE: only to test with a quicker voice
    speak = {"parler": lambda: parler(lang, voice), "chatterbox": lambda: chatterbox(lang, voice, accent), "supertonic": lambda: supertonic(lang, voice)}[kind]()
    done = 0
    for job in jobs:
        if time.time() - started > hours * 3600: print("out of time; the next run carries on", flush=True); break
        t0 = time.time()
        try:
            with tempfile.TemporaryDirectory() as at:
                seconds = narrate(job, speak, voice, accent, lang, at)
            done += 1; print(f"episode {job['episode']}: {seconds:.0f} s of sound, made in {time.time() - t0:.0f} s", flush=True)
        except Exception as error:  # the type only: a message could quote the story
            print(f"episode {job['episode']}: failed ({type(error).__name__})", flush=True)
    print(f"done {done} of {len(jobs)}", flush=True)

if __name__ == "__main__":
    main()
