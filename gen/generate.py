#!/usr/bin/env python3
"""
Pré-génère l'audio (Supertonic 3, via sherpa-onnx) pour Ghost Learning.

  generate.py dialogues <deck_id> <model_dir> <out_dir>
  generate.py words     <deck_id> <model_dir> <out_dir>

Sortie : <out_dir>/<deck_id>.<mode>.pack (fichiers Ogg/Opus mis bout à bout)
         <out_dir>/<deck_id>.<mode>.idx  (une ligne par audio : clé, début, longueur)
Clé = 16 premiers caractères hexa de sha1("<voix>|<texte tel que l'appli le prononce>").
L'appli calcule la même clé (VoicePack.kt) ; si l'audio manque, elle prend la voix du téléphone.
"""
import hashlib, os, re, subprocess, sys, tempfile, wave
import numpy as np

LANG = {"english": "en", "english_uk": "en", "spanish": "es", "spanish_mx": "es", "italian": "it", "japanese": "ja", "korean": "ko"}
# Supertonic 3 : sid 0-4 = femmes, 5-9 = hommes.
SID = {"F1": 0, "F2": 1, "N": 2, "M1": 5, "M2": 6, "W": 0, **{f"B{i}": i for i in range(10)}}  # B0-B9 : voix du livre au choix
# Débit selon le niveau : lent pour les débutants, naturel en C1-C2 (demande de Kevin).
SPEED = {"A1": 0.78, "A2": 0.84, "B1": 0.9, "B2": 0.95, "C1": 1.0, "C2": 1.0}
DECKS = os.path.join(os.path.dirname(__file__), "../../app/src/main/assets/decks")


def key(voice, text):
    return hashlib.sha1(f"{voice}|{text.strip()}".encode("utf-8")).hexdigest()[:16]


def split_reading(s):
    i = s.find("［")
    if i < 0 or not s.endswith("］"):
        return s.strip(), ""
    return s[:i].strip(), s[i + 1:-1].strip()


def clean_word(t):
    """Même règle que Speech.cleanWord."""
    return re.sub(r"\s*\([^)]{1,12}\)", "", t).split("/")[0].strip()


def dialogue_items(deck):
    """(voix, texte-clé, texte à dire) pour chaque réplique des histoires."""
    out = []
    a_f = b_f = True
    lv = "A1"
    for raw in open(os.path.join(DECKS, f"{deck}.dialogues.txt"), encoding="utf-8"):
        raw = raw.rstrip("\n")
        if raw.startswith("#"):
            parts = [p.strip() for p in raw[1:].split("|")]
            lv = parts[0]
            a_f = parts[2].split(":")[1].strip() == "F"
            b_f = parts[3].split(":")[1].strip() == "F"
            continue
        f = raw.split("\t")
        if len(f) < 2 or f[0] not in ("N", "A", "B"):
            continue
        m, r = split_reading(f[1])
        spoken = r or m
        if f[0] == "N":
            v = "N"
        else:
            me, other = (a_f, b_f) if f[0] == "A" else (b_f, a_f)
            v = ("F" if me else "M") + ("2" if f[0] == "B" and me == other else "1")
        out.append((v, spoken, m, SPEED.get(lv, 0.9)))
    return out


def word_items(deck):
    """Mots et phrases d'exemple, tels que l'appli les envoie à say()."""
    out = []
    lv = "A1"
    for raw in open(os.path.join(DECKS, f"{deck}.txt"), encoding="utf-8"):
        if raw.startswith("#"):
            lv = raw[1:].split("|")[0].strip()
            continue
        if raw.startswith("@") or not raw.strip():
            continue
        sp = SPEED.get(lv, 0.9)
        f = raw.rstrip("\n").split("\t")
        if len(f) < 2:
            continue
        en = f[0]
        reading = f[7] if len(f) > 7 else ""
        main = clean_word(en.split("/")[0])
        spoken = clean_word(reading) if reading else main
        if spoken:
            out.append(("W", spoken, main or spoken, min(sp, 0.85)))
        ex = f[2] if len(f) > 2 else ""
        if ex:
            m, r = split_reading(ex)
            exr = f[8] if len(f) > 8 else ""
            out.append(("W", clean_word(m), m, sp))
            if r or exr:
                out.append(("W", clean_word(r or exr), m, sp))
    return out


def path_items(deck):
    """Phrases des leçons du chemin (phrases, victoires, fiches), lues avec la voix des mots."""
    p = os.path.join(DECKS, f"{deck}.path.txt")
    out = []
    if not os.path.exists(p):
        return out
    for raw in open(p, encoding="utf-8"):
        f = raw.rstrip("\n").split("\t")
        if f[0] in ("phrase", "victoire") and len(f) > 1:
            out.append(("W", f[1].strip(), f[1].strip(), SPEED.get("A1", 0.9)))
        elif f[0] == "fiche" and len(f) > 2:
            for row in f[2].split("|"):
                en = row.split(" = ")[0].strip()
                if en:
                    out.append(("W", en, en, SPEED.get("A1", 0.9)))
    return out


def todo_of(mode, deck):
    items = dialogue_items(deck) if mode == "dialogues" else word_items(deck) + path_items(deck)
    seen, todo = set(), []
    for v, k_text, say, sp in items:
        k = key(v, k_text)
        if k in seen or not say.strip():
            continue
        seen.add(k)
        todo.append((k, v, say.replace("\t", " ").replace("\n", " "), sp))
    return todo


def main():
    if sys.argv[1] == "export":
        # export <deck> <out_dir> : liste des textes à lire (clé, voix, débit, texte), sans le reste du deck.
        deck, out_dir = sys.argv[2:4]
        os.makedirs(out_dir, exist_ok=True)
        for mode in ("dialogues", "words"):
            with open(os.path.join(out_dir, f"{deck}.{mode}.tsv"), "w", encoding="utf-8") as f:
                for k, v, say, sp in todo_of(mode, deck):
                    f.write(f"{k}\t{v}\t{sp}\t{say}\n")
        return
    import sherpa_onnx
    mode, deck, model_dir, out_dir = sys.argv[1:5]
    if os.environ.get("ITEMS"):  # liste exportée (génération hors du dépôt de l'appli)
        todo = []
        for line in open(os.environ["ITEMS"], encoding="utf-8"):
            k, v, sp, say = line.rstrip("\n").split("\t", 3)
            todo.append((k, v, say, float(sp)))
    else:
        todo = todo_of(mode, deck)
    if os.environ.get("MAX"): todo = todo[:int(os.environ["MAX"])]
    # Découpage en morceaux (PART sur PARTS) pour rester sous la limite de durée d'un job GitHub.
    parts, part = int(os.environ.get("PARTS", "1")), int(os.environ.get("PART", "0"))
    suffix = os.environ.get("SUFFIX") or (f".p{part}" if parts > 1 else "")
    todo = todo[part::parts]
    print(f"{deck} {mode}: {len(todo)} audios", flush=True)

    j = lambda n: os.path.join(model_dir, n)
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            supertonic=sherpa_onnx.OfflineTtsSupertonicModelConfig(
                duration_predictor=j("duration_predictor.int8.onnx"), text_encoder=j("text_encoder.int8.onnx"),
                vector_estimator=j("vector_estimator.int8.onnx"), vocoder=j("vocoder.int8.onnx"),
                tts_json=j("tts.json"), unicode_indexer=j("unicode_indexer.bin"), voice_style=j("voice.bin"),
            ),
            num_threads=int(os.environ.get("TTS_THREADS", "4")),
        ),
    )
    tts = sherpa_onnx.OfflineTts(cfg)
    lang = LANG[deck]
    os.makedirs(out_dir, exist_ok=True)
    pack_path = os.path.join(out_dir, f"{deck}.{mode}{suffix}.pack")
    idx_lines, off = [], 0
    with open(pack_path, "wb") as pack, tempfile.TemporaryDirectory() as tmp:
        for n, (k, v, say, sp) in enumerate(todo):
            try:
                gc = sherpa_onnx.GenerationConfig()
                gc.sid = SID[v]
                gc.speed = sp
                gc.num_steps = int(os.environ.get("TTS_STEPS", "8"))  # plus de passes = voix plus propre
                gc.extra = {"lang": lang}
                audio = tts.generate(say, gc)
                samples = np.asarray(audio.samples, dtype=np.float32)
                if samples.size == 0:
                    continue
                wav = os.path.join(tmp, "a.wav")
                with wave.open(wav, "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(audio.sample_rate)
                    w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
                ogg = os.path.join(tmp, "a.ogg")
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", wav,
                                "-af", "silenceremove=start_periods=1:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse,apad=pad_dur=0.08",
                                "-c:a", "libopus", "-b:a", "20k" if mode == "dialogues" else "16k", "-ar", "24000", "-ac", "1", "-application", "voip",
                                "-map_metadata", "-1", ogg], check=True)
                data = open(ogg, "rb").read()
                pack.write(data)
                idx_lines.append(f"{k}\t{off}\t{len(data)}")
                off += len(data)
            except Exception as e:  # une phrase ratée ne bloque pas les autres : l'appli prendra la voix du téléphone
                print("ERREUR", v, say[:60], e, flush=True)
            if n % 200 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    open(os.path.join(out_dir, f"{deck}.{mode}{suffix}.idx"), "w", encoding="utf-8").write("\n".join(idx_lines) + "\n")
    print(f"OK {pack_path} {off // 1024} Ko, {len(idx_lines)} audios", flush=True)


if __name__ == "__main__":
    main()
