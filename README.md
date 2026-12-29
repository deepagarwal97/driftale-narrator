# driftale-narrator

Narrates Driftale's episodes with free, open voices on GitHub's computers. It holds no stories: each run asks Driftale which
episodes still need a voice, narrates them and sends the sound back. The public logs show only hidden episode ids and times: no story names, titles or text.

Voices: AI4Bharat Indic Parler-TTS for Indian English and the Indian languages, Resemble AI Chatterbox Multilingual for British
and American English and the other languages, Supertonic for Indonesian and Vietnamese.

Runs every 6 hours, or by hand: Actions → Narrate → Run workflow.

Secrets (Settings → Secrets and variables → Actions):
- `NARRATOR_KEY`: Driftale's narrator key. It can only list what needs narrating and send sound.
- `HF_TOKEN`: a Hugging Face read token whose account accepted the terms of `ai4bharat/indic-parler-tts`.
