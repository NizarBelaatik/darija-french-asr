# Revisions used for the article

All systems were downloaded from the Hugging Face Hub. The scripts load the current `main` revision, except where
`config.py` gives one. To reproduce the article exactly, download the revisions below.

| System | Repository | Revision |
|---|---|---|
| Whisper-large-v3-turbo (base of A to E) | `openai/whisper-large-v3-turbo` | `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` |
| Qwen3-ASR-1.7B (base of Q) | `Qwen/Qwen3-ASR-1.7B` | `7278e1e70fe206f11671096ffdd38061171dd6e5` |
| MoulSot-v0.3 | `atlasia/moulsot.v0.3` | `8ae8d752ab4218c84e59a7b2ce69becb30cc6393` |
| boumehdi wav2vec 2.0 | `boumehdi/wav2vec2-large-xlsr-moroccan-darija` | `24e3b1e6f163fd2675c2d4099621c33f53ef4006` (`refs/pr/3`, safetensors copy of the released weights) |
| anaszil (LoRA adapter on Whisper-large-v3-turbo) | `anaszil/whisper-large-v3-turbo-darija` | `924059161e5093f33410b2c6daf7113f40185c8d` |
| TaloCreations | `TaloCreations/whisper-darija-finetuned` | `09697f0bec3930ecb3f0fcb880724ec49391068f` |
| ychafiqui small | `ychafiqui/whisper-small-darija` | `427dad2dcf36bc84e89f08d23bb0f22137c69676` |
| ychafiqui medium | `ychafiqui/whisper-medium-darija` | `29f82825c47f06ba99e534198160364dd863568d` |
| Whisper-large-v3 | `openai/whisper-large-v3` | `06f233fe06e710322aca913c1bc4249a0d71fce1` |
| DODa audio dataset | `atlasia/DODa-audio-dataset` | `588aec51a3f007fa23082766ce801c483b5cc0bb` (fixed in `config.py`) |
